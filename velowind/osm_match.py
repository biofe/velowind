"""
Cycling comfort map: GPS + accelerometer rides -> OSM edges -> roughness per 25 m chunk.

Per ride:
  1. thin the 1 Hz GPS track and map-match it onto the OSM bike network (HMM),
     producing the ride's ride_checkpoints (see match_ride, persisted via db.save_ride)
  2. project the raw accelerometer onto the matched route (db.project_sensor) and
     resample it to 1 m along that route (resample_acc_dist)
Then: aggregate all rides per chunk and save/plot.

Needs: osmnx>=2, geopandas, shapely, numpy, pandas, matplotlib,
       leuvenmapmatching (+ rtree for the spatial index)
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from leuvenmapmatching.map.inmem import InMemMap
from leuvenmapmatching.matcher.distance import DistanceMatcher
from shapely.geometry import LineString, Point
from shapely.ops import substring

import subprocess
import networkx as nx
from sklearn.cluster import DBSCAN

# ---------------------------------------------------------------- settings
CHUNK_M = 25            # length of the map chunks (20-50 m)
THIN_M = 10             # keep one GPS fix per 10 m for the HMM
MAX_GPS_ACC_M = 30      # drop GPS fixes worse than this
MIN_KMH = 5             # ignore accelerometer metres while (almost) standing
SNAP_MAX_M = 25         # a metre further than this from the matched route is dropped
HMM_MAX_EDGE_M = 30     # cut longer OSM edges into pieces so the HMM has stepping stones
BBOX_BUFFER_DEG = 0.003  # ~300 m extra around all rides when downloading OSM
TAGS = ["highway", "name", "surface", "smoothness", "cycleway"]  # kept if available
PBF = Path("osm/area.osm.pbf")
SKIP_ROADS = {"motorway", "motorway_link", "trunk", "trunk_link"}

# also download these OSM tags (osmnx only keeps a short default list)
ox.settings.useful_tags_way = sorted(
    set(ox.settings.useful_tags_way) | {"surface", "smoothness", "cycleway", "oneway:bicycle"}
)


# ------------------------------------------------------------ your resampling
def resample_acc_dist(df, sampling_distance=1):
    """Aggregate accelerometer data (already projected via db.project_sensor, so it
    carries edge_id/offset_m/mapped_dist_m/velocity_mps) to one row per
    `sampling_distance` metres along the ride's matched route."""
    bins = (df.mapped_dist_m / sampling_distance).astype(int)
    out = df.groupby(bins).agg(
        t_utc_ms=("t_utc_ms", "min"),
        ax=("ax", "mean"),
        ay=("ay", "mean"),
        az=("az", "mean"),
        dt_ms=("dt_ms", lambda x: max(x) - min(x)),
        mag=("mag", lambda x: np.sqrt(np.mean(x**2))),  # RMS per metre = roughness
        mapped_dist_m=("mapped_dist_m", "min"),
        edge_id=("edge_id", "first"),
        offset_m=("offset_m", "first"),
        velocity_mps=("velocity_mps", "mean"),
    ).reset_index(drop=True)
    out = out[out.velocity_mps >= MIN_KMH / 3.6]  # ignore metres while (almost) standing
    out["chunk"] = (out.offset_m // CHUNK_M).astype(int)
    out["chunk_id"] = out.edge_id + "_" + out.chunk.astype(str)
    return out.reset_index(drop=True)
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ OSM data
def cluster_rides(rides, radius_km=30):
    """Group rides that start/ride in the same region -> {cluster_id: {ride_id: (gps, acc)}}"""
    centers = np.array([[gps.lat.mean(), gps.lon.mean()] for gps, _ in rides.values()])
    labels = DBSCAN(eps=radius_km / 6371, min_samples=1, metric="haversine").fit_predict(np.radians(centers))
    clusters = {}
    for ride_id, label in zip(rides, labels):
        clusters.setdefault(int(label), {})[ride_id] = rides[ride_id]
    return clusters


def extract_area(bbox, out_file):
    """Cut a bbox out of the big PBF and keep only roads (streams the file, low memory)."""
    left, bottom, right, top = bbox
    out_file = Path(out_file)
    tmp = out_file.with_suffix(".tmp.osm.pbf")
    subprocess.run(["osmium", "extract", "-b", f"{left},{bottom},{right},{top}",
                    str(PBF), "-o", str(tmp), "--overwrite"], check=True)
    subprocess.run(["osmium", "tags-filter", str(tmp), "w/highway",
                    "-o", str(out_file), "--overwrite"], check=True)
    tmp.unlink()


def load_graph(rides, name):
    """OSM road graph for one cluster of rides, projected to metres."""
    lat = pd.concat([gps.lat for gps, _ in rides.values()])
    lon = pd.concat([gps.lon for gps, _ in rides.values()])
    b = BBOX_BUFFER_DEG
    bbox = (lon.min() - b, lat.min() - b, lon.max() + b, lat.max() + b)

    xml = Path(f"osm/{name}.osm")
    if not xml.exists():                      # reuse extracts from earlier runs
        extract_area(bbox, xml)
    G = ox.graph_from_xml(xml, bidirectional=True)

    # graph_from_xml does not know "bike": drop roads cyclists cannot use
    def not_for_bikes(h):
        hs = h if isinstance(h, list) else [h]
        return all(x in SKIP_ROADS for x in hs)

    G.remove_edges_from([(u, v, k) for u, v, k, h in G.edges(keys=True, data="highway") if not_for_bikes(h)])
    G.remove_nodes_from(list(nx.isolates(G)))
    return ox.projection.project_graph(G)


def make_edges(Gp):
    """One row per street piece (both directions merged), oriented from the lower to the
    higher node id, so that 'offset along the edge' means the same for every ride."""
    edges = ox.graph_to_gdfs(Gp, nodes=False).reset_index()  # u, v, key, geometry, tags...
    edges["a"] = edges[["u", "v"]].min(axis=1)
    edges["b"] = edges[["u", "v"]].max(axis=1)

    flip = edges.u > edges.v
    edges.loc[flip, "geometry"] = edges.loc[flip, "geometry"].apply(
        lambda g: LineString(list(g.coords)[::-1])
    )
    edges = edges.drop_duplicates(["a", "b", "key"]).reset_index(drop=True)
    edges["edge_id"] = edges.a.astype(str) + "_" + edges.b.astype(str) + "_" + edges.key.astype(str)
    edges["length"] = edges.geometry.length

    for tag in TAGS:  # tags can be lists after simplification -> make them text
        if tag in edges.columns:
            edges[tag] = edges[tag].apply(
                lambda v: ";".join(map(str, v)) if isinstance(v, list) else v
            )
    return edges


def make_hmm_map(Gp, max_edge_m=HMM_MAX_EDGE_M):
    """Road network in the format of leuvenmapmatching (coordinates are (y, x) in metres).

    The HMM can only "check in" at a node, so a long edge (an unbroken OSM way with
    no intersections, e.g. a bridge or a straight rural road) leaves it without any
    place to check in while crossing it -> it loses track partway through. Cut edges
    longer than max_edge_m into pieces with synthetic in-between nodes (negative ids,
    never collide with OSM's positive node ids) to give it stepping stones.

    Returns (hmm_map, synth_parent), where synth_parent maps every synthetic node id
    to the (a, b) pair of the real nodes of the original edge it was cut from.
    """
    m = InMemMap("osm", use_latlon=False, use_rtree=True, index_edges=True)
    for node, d in Gp.nodes(data=True):
        m.add_node(node, (d["y"], d["x"]))

    synth_parent = {}
    next_synth_id = -1
    for u, v, d in Gp.edges(data=True):
        length = d["length"]
        if length <= max_edge_m:
            m.add_edge(u, v)
            continue
        geom = d.get("geometry") or LineString(
            [(Gp.nodes[u]["x"], Gp.nodes[u]["y"]), (Gp.nodes[v]["x"], Gp.nodes[v]["y"])]
        )
        a, b = min(u, v), max(u, v)
        n_parts = int(np.ceil(length / max_edge_m))
        prev = u
        for i in range(1, n_parts):
            pt = geom.interpolate(length * i / n_parts)
            node_id = next_synth_id
            next_synth_id -= 1
            m.add_node(node_id, (pt.y, pt.x))
            synth_parent[node_id] = (a, b)
            m.add_edge(prev, node_id)
            prev = node_id
        m.add_edge(prev, v)
    return m, synth_parent


# ------------------------------------------------------------- map matching
def match_ride(gps, edges, hmm_map, synth_parent, crs):
    """Map-match the GPS track onto `edges` (one cluster's OSM edges, a→b oriented,
    same projected `crs` as the HMM map).

    Returns:
      pairs: the set of (a, b) node pairs (original, pre-subdivision OSM edges) the
        ride travelled.
      checkpoint_rows: list of dicts, one per true (emitting) GPS fix, in ride order,
        ready for db.save_ride's `checkpoints` argument -- t_utc_ms, raw_dist_m, lat,
        lon, edge_id, forward, offset_m, mapped_dist_m.
    """
    g = gps[gps.accuracy_m <= MAX_GPS_ACC_M]
    g = g.loc[(g.dist_m // THIN_M).drop_duplicates().index].reset_index(drop=True)  # one fix per THIN_M metres

    xy = gpd.GeoSeries(gpd.points_from_xy(g.lon, g.lat), crs=4326).to_crs(crs)
    path = list(zip(xy.y, xy.x))

    matcher = DistanceMatcher(
        hmm_map,
        max_dist=50,          # max distance GPS fix <-> road
        obs_noise=10,         # typical GPS error in metres
        obs_noise_ne=15,
        max_lattice_width=5,  # candidates kept per step (speed vs. robustness)
        non_emitting_states=True,
    )
    #matcher.match(path)
    states, last_idx = matcher.match(path)
    if last_idx < len(path) - 1:
        print(f"  warning: only matched {last_idx + 1} of {len(path)} GPS fixes")

    def canon(u, v):
        return synth_parent.get(u) or synth_parent.get(v) or (min(u, v), max(u, v))

    nodes = matcher.path_pred_onlynodes
    pairs = {canon(u, v) for u, v in zip(nodes[:-1], nodes[1:]) if u != v}

    # (a, b) -> (edge_id, a->b oriented geometry, length); assumes no parallel (a, b) edges
    edge_lookup = edges.drop_duplicates(["a", "b"]).set_index(["a", "b"])[["edge_id", "geometry", "length"]]

    def node_point(node_id):
        lat, lon = hmm_map.node_coordinates(node_id)
        return Point(lon, lat)

    checkpoint_rows = []
    base_dist_m = 0.0          # length of all canonical edges already completed
    prev_edge_id, prev_length = None, None
    for m in matcher.lattice_best:
        if m.edge_m.l2 is None:
            continue
        a, b = canon(m.edge_m.l1, m.edge_m.l2)
        edge_id, geom, length = edge_lookup.loc[(a, b)]
        if edge_id != prev_edge_id:
            if prev_edge_id is not None:
                base_dist_m += prev_length
            prev_edge_id, prev_length = edge_id, length

        if m.obs_ne != 0:
            continue  # non-emitting hop: no GPS fix to record here

        p1, p2 = node_point(m.edge_m.l1), node_point(m.edge_m.l2)
        forward = geom.project(p1) <= geom.project(p2)
        idx = min(m.obs, len(g) - 1)
        offset_m = geom.project(xy.iloc[idx])
        checkpoint_rows.append({
            "t_utc_ms": int(g.t_utc_ms.iloc[idx]),
            "raw_dist_m": float(g.dist_m.iloc[idx]),
            "lat": float(g.lat.iloc[idx]),
            "lon": float(g.lon.iloc[idx]),
            "edge_id": edge_id,
            "forward": int(forward),
            "offset_m": float(offset_m),
            "mapped_dist_m": base_dist_m + (offset_m if forward else length - offset_m),
        })
    return pairs, checkpoint_rows


# ------------------------------------------------------------- aggregation
def chunk_geometry(edge_geom, chunk):
    start = chunk * CHUNK_M
    return substring(edge_geom, start, min(start + CHUNK_M, edge_geom.length))


def aggregate(points, edges):
    """One row per chunk: roughness statistics over all rides + OSM tags + geometry."""
    chunks = points.groupby("chunk_id").agg(
        edge_id=("edge_id", "first"),
        chunk=("chunk", "first"),
        roughness_median=("mag", "median"),
        roughness_p90=("mag", lambda x: x.quantile(0.9)),
        n_metres=("mag", "size"),
        n_rides=("ride_id", "nunique"),
    ).reset_index()

    e = edges.set_index("edge_id")
    chunks["geometry"] = [
        chunk_geometry(e.geometry[eid], c) for eid, c in zip(chunks.edge_id, chunks.chunk)
    ]
    chunks = chunks.join(e[[t for t in TAGS if t in e.columns]], on="edge_id")
    return gpd.GeoDataFrame(chunks, geometry="geometry", crs=edges.crs)
