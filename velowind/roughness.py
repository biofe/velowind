"""Velocity-normalized roughness scoring, cross-ride merge, and map visualization.

See ROUGHNESS_PLAN.md for the design this implements. Standalone, importable
pieces for notebook/interactive use -- not wired into the CLI.
"""


def compute_roughness(binned, velocity_exponent=2):
    """Add a velocity-normalized `roughness` column to resample_acc_dist's output.

    roughness = mag / velocity_mps ** velocity_exponent

    `binned`: one ride's output from osm_match.resample_acc_dist (has `mag` =
    per-metre RMS accelerometer magnitude, `velocity_mps` = that bin's mean GPS
    speed, already >= MIN_KMH/3.6 so no zero-division risk).
    """
    return binned.assign(roughness=binned.mag / binned.velocity_mps ** velocity_exponent)


def merge_segment_roughness(points, score_col="roughness"):
    """One row per chunk_id: roughness_median/roughness_p90/roughness_mean of
    `score_col` across every ride that passed through this chunk, plus
    n_metres/n_rides. Pure pandas -- no geometry, no OSM tags (deliberately
    separate from osm_match.aggregate's geometry/tag-joining tail, per the user's
    modularity request -- see §1 decision 5).

    `points`: concat of multiple rides' compute_roughness() output, each with a
    `ride_id` column added by the caller (same convention cli.py's cmd_export
    already uses before calling osm_match.aggregate).
    """
    return points.groupby("chunk_id").agg(
        edge_id=("edge_id", "first"),
        chunk=("chunk", "first"),
        roughness_median=(score_col, "median"),
        roughness_p90=(score_col, lambda x: x.quantile(0.9)),
        roughness_mean=(score_col, "mean"),
        n_metres=(score_col, "size"),
        n_rides=("ride_id", "nunique"),
    ).reset_index()


def attach_chunk_geometry(merged, edges):
    """Join merged's edge_id/chunk to `edges` (a cluster's edges GeoDataFrame, in a
    metre-based CRS -- see osm_match.chunk_geometry's a->b-oriented assumption) to
    get each chunk's geometry + OSM tags. Returns a GeoDataFrame in `edges`' CRS.

    Mirrors the geometry-joining tail of osm_match.aggregate (imports and reuses
    osm_match.chunk_geometry and osm_match.TAGS directly -- does not duplicate
    their logic, and does not modify osm_match.aggregate itself).
    """
    from .osm_match import TAGS, chunk_geometry
    e = edges.set_index("edge_id")
    merged = merged.copy()
    merged["geometry"] = [
        chunk_geometry(e.geometry[eid], c) for eid, c in zip(merged.edge_id, merged.chunk)
    ]
    # a chunk/offset landing right at (or past) an edge's true length -- floating-point
    # noise from map-matching -- makes substring() collapse to a single Point instead
    # of a short LineString; drop those, they carry no usable segment geometry.
    merged = merged[merged.geometry.apply(lambda g: g.geom_type == "LineString")]
    merged = merged.join(e[[t for t in TAGS if t in e.columns]], on="edge_id")
    import geopandas as gpd
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=edges.crs)


def plot_roughness_map(chunks, score_col="roughness_median", tiles="OpenStreetMap", attr=None,
                        vmax_quantile=0.95):
    """folium.Map with each chunk's segment colored by `score_col` (linear
    colormap via branca, with a legend). `chunks` must already be in EPSG:4326
    (reproject with .to_crs(4326) first if it came out of attach_chunk_geometry in
    a projected CRS). Returns the folium.Map object (renders inline in Jupyter);
    does not save or call .show().

    `vmax_quantile`: the colormap's upper end is clamped to this quantile of
    `score_col` (default 0.95) rather than the raw max, so a single outlier chunk
    doesn't wash out the color scale -- chunks above it just show as the top color.
    Pass 1.0 to use the raw max instead.
    """
    import folium
    import branca.colormap as cm

    values = chunks[score_col]
    colormap = cm.LinearColormap(
        ["#2c7bb6", "#ffff8c", "#d7191c"],
        vmin=float(values.min()), vmax=float(values.quantile(vmax_quantile)),
    )
    bounds = chunks.total_bounds  # [minx, miny, maxx, maxy] in lon/lat
    m = folium.Map(
        location=[(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2],
        zoom_start=13, tiles=tiles, attr=attr,
    )
    folium.GeoJson(
        chunks,
        style_function=lambda f: {
            "color": colormap(f["properties"][score_col]),
            "weight": 5,
            "opacity": 0.85,
        },
        tooltip=folium.GeoJsonTooltip(fields=[score_col, "n_rides", "n_metres"]),
    ).add_to(m)
    colormap.caption = score_col
    colormap.add_to(m)
    return m
