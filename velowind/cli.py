"""Command-line entrypoint for velowind: `velowind match`, `velowind export`."""
import argparse
import json

import geopandas as gpd
import pandas as pd

from . import db
from .io import Rides
from .osm_match import aggregate, cluster_rides, load_graph, make_edges, make_hmm_map, match_ride, resample_acc_dist


def _select_rides(r, device, ride, all_rides):
    """Populate {ride_id: (gps, acc)} and {ride_id: {device, ride_name, sidecar_json,
    meta_json}} for the rides matching the given CLI selection, without loading data
    for rides that don't match."""
    selected, info = {}, {}

    def add(dev, name):
        r.ride = (dev, name)
        ride_id = r.name
        selected[ride_id] = (r.data["gps"], r.data["acc"])
        info[ride_id] = {
            "device": dev,
            "ride_name": name,
            "sidecar_json": open(r.json).read(),
            "meta_json": json.dumps(r.data["meta"]),
        }

    if device is not None and ride is not None:
        add(device, ride)
    elif all_rides or device is not None or ride is not None:
        for dev, names in r.rides.items():
            if device is not None and dev != device:
                continue
            for name in names:
                if ride is not None and name != ride:
                    continue
                add(dev, name)
    return selected, info


def cmd_match(args):
    conn = db.connect(args.db)
    r = Rides()
    selected, info = _select_rides(r, args.device, args.ride, args.all)

    if not selected:
        print("No rides matched the given selection (--all / --device / --ride).")
        return

    for cid, cluster_rides_ in cluster_rides(selected).items():
        need = [rid for rid in cluster_rides_ if args.overwrite or not db.ride_exists(conn, rid)]
        for rid in cluster_rides_:
            if rid not in need:
                print(f"{rid}: already matched, skipping (use --overwrite to recompute)")
        if not need:
            continue  # no ride in this cluster needs (re)matching -> skip the OSM graph too

        print(f"cluster {cid}: matching {len(need)} of {len(cluster_rides_)} rides")
        Gp = load_graph(cluster_rides_, name=f"cluster_{cid}")
        crs = Gp.graph["crs"]
        edges = make_edges(Gp)
        hmm_map, synth_parent = make_hmm_map(Gp)
        db.save_edges(conn, edges, cluster_id=cid)

        for rid in need:
            gps, acc = cluster_rides_[rid]
            try:
                _pairs, checkpoint_rows = match_ride(gps, edges, hmm_map, synth_parent, crs)
                db.save_ride(
                    conn, rid, info[rid]["device"], info[rid]["ride_name"], cid,
                    info[rid]["sidecar_json"], info[rid]["meta_json"],
                    pd.DataFrame(checkpoint_rows),
                )
            except Exception as err:
                print(f"  {rid}: FAILED -> {err}")


def cmd_export(args):
    conn = db.connect(args.db)
    r = Rides()

    rides_df = pd.read_sql_query("SELECT ride_id, device, ride_name, cluster_id FROM rides", conn)

    points_by_cluster = {}
    for row in rides_df.itertuples():
        try:
            r.ride = (row.device, row.ride_name)
            proj = db.project_sensor(conn, row.ride_id, r.data["acc"], r.data["gps"])
            binned = resample_acc_dist(proj)
            binned["ride_id"] = row.ride_id
            points_by_cluster.setdefault(row.cluster_id, []).append(binned)
        except Exception as err:
            print(f"  {row.ride_id}: FAILED -> {err}")

    all_chunks = []
    for cid, parts in points_by_cluster.items():
        points = pd.concat(parts, ignore_index=True)
        # edges come back from the DB in EPSG:4326; aggregate()'s chunk-cutting needs
        # metre-based geometry, so reproject into a locally-appropriate UTM CRS first.
        edges = db.load_edges(conn, cluster_id=cid)
        edges = edges.to_crs(edges.estimate_utm_crs())
        chunks = aggregate(points, edges)
        all_chunks.append(chunks.to_crs(4326))   # clusters can lie in different UTM zones

    chunks = pd.concat(all_chunks, ignore_index=True)
    chunks = gpd.GeoDataFrame(chunks, geometry="geometry", crs=4326)
    chunks.to_file(args.out, driver="GPKG")
    print(f"wrote {len(chunks)} chunks to {args.out}")


def main():
    parser = argparse.ArgumentParser(prog="velowind")
    sub = parser.add_subparsers(dest="command", required=True)

    p_match = sub.add_parser("match", help="map-match rides into the track DB")
    p_match.add_argument("--device", help="restrict to rides of this device")
    p_match.add_argument("--ride", help="restrict to rides with this ride_name")
    p_match.add_argument("--all", action="store_true", help="match every ride in the dataset")
    p_match.add_argument("--overwrite", action="store_true", help="re-match rides already in the DB")
    p_match.add_argument("--db", default="velowind.sqlite", help="path to the track DB")
    p_match.set_defaults(func=cmd_match)

    p_export = sub.add_parser("export", help="aggregate the track DB into a comfort-map GeoPackage")
    p_export.add_argument("--out", default="comfort_chunks.gpkg", help="output .gpkg path")
    p_export.add_argument("--db", default="velowind.sqlite", help="path to the track DB")
    p_export.set_defaults(func=cmd_export)

    args = parser.parse_args()
    if args.command == "match" and not (args.all or args.device or args.ride):
        parser.error("match: specify --all, --device, and/or --ride")
    args.func(args)


if __name__ == "__main__":
    main()
