"""Persistent store for map-matched rides: OSM edges, per-ride checkpoints, and the
projection of arbitrary sensor data onto a ride's stored matched track.

See TRACK_DB_PLAN.md for the design this implements.
"""
import json
import sqlite3
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkb

SCHEMA = """
CREATE TABLE IF NOT EXISTS edges (
    edge_id      TEXT PRIMARY KEY,
    cluster_id   INTEGER NOT NULL,
    a            INTEGER NOT NULL,
    b            INTEGER NOT NULL,
    key          INTEGER NOT NULL,
    length       REAL NOT NULL,
    highway      TEXT,
    name         TEXT,
    surface      TEXT,
    smoothness   TEXT,
    cycleway     TEXT,
    geometry     BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS rides (
    ride_id         TEXT PRIMARY KEY,
    device          TEXT NOT NULL,
    ride_name       TEXT NOT NULL,
    cluster_id      INTEGER NOT NULL,
    bike_type       TEXT,
    duration_s      REAL,
    distance_km     REAL,
    bbox_lat_min    REAL, bbox_lon_min REAL, bbox_lat_max REAL, bbox_lon_max REAL,
    matched_at_utc  TEXT NOT NULL,
    sidecar_json    TEXT NOT NULL,
    meta_json       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ride_checkpoints (
    ride_id       TEXT NOT NULL REFERENCES rides(ride_id),
    seq           INTEGER NOT NULL,
    t_utc_ms      INTEGER NOT NULL,
    raw_dist_m    REAL NOT NULL,
    lat           REAL NOT NULL,
    lon           REAL NOT NULL,
    edge_id       TEXT NOT NULL REFERENCES edges(edge_id),
    forward       INTEGER NOT NULL,
    offset_m      REAL NOT NULL,
    mapped_dist_m REAL NOT NULL,
    PRIMARY KEY (ride_id, seq)
);
CREATE INDEX IF NOT EXISTS ix_checkpoints_ride_t      ON ride_checkpoints(ride_id, t_utc_ms);
CREATE INDEX IF NOT EXISTS ix_checkpoints_ride_mapped ON ride_checkpoints(ride_id, mapped_dist_m);
"""

EDGE_TAGS = ("highway", "name", "surface", "smoothness", "cycleway")


def connect(path="velowind.sqlite"):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def save_edges(conn, edges, cluster_id):
    """Upsert a cluster's matched edges. Ignored if an edge_id is already present --
    edges are a property of the OSM extract, not of any one ride."""
    e = edges.to_crs(4326) if edges.crs is not None and edges.crs.to_epsg() != 4326 else edges
    for tag in EDGE_TAGS:
        if tag not in e.columns:
            e = e.assign(**{tag: None})

    rows = list(zip(
        e["edge_id"], [cluster_id] * len(e), e["a"].astype(int), e["b"].astype(int), e["key"].astype(int),
        e["length"].astype(float), e["highway"], e["name"], e["surface"], e["smoothness"], e["cycleway"],
        [wkb.dumps(g) for g in e["geometry"]],
    ))
    conn.executemany(
        """INSERT OR IGNORE INTO edges
           (edge_id, cluster_id, a, b, key, length, highway, name, surface, smoothness, cycleway, geometry)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )
    conn.commit()


def ride_exists(conn, ride_id):
    return conn.execute("SELECT 1 FROM rides WHERE ride_id = ?", (ride_id,)).fetchone() is not None


def save_ride(conn, ride_id, device, ride_name, cluster_id, sidecar_json, meta_json, checkpoints):
    """Upsert the ride row and replace its checkpoints (delete-then-insert), so a
    re-match with --overwrite is idempotent rather than duplicating/appending rows."""
    sidecar = json.loads(sidecar_json)
    lat_min, lon_min, lat_max, lon_max = sidecar.get("bbox") or (None, None, None, None)

    conn.execute(
        """INSERT INTO rides (ride_id, device, ride_name, cluster_id, bike_type, duration_s,
                               distance_km, bbox_lat_min, bbox_lon_min, bbox_lat_max, bbox_lon_max,
                               matched_at_utc, sidecar_json, meta_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ride_id) DO UPDATE SET
               device=excluded.device, ride_name=excluded.ride_name, cluster_id=excluded.cluster_id,
               bike_type=excluded.bike_type, duration_s=excluded.duration_s,
               distance_km=excluded.distance_km,
               bbox_lat_min=excluded.bbox_lat_min, bbox_lon_min=excluded.bbox_lon_min,
               bbox_lat_max=excluded.bbox_lat_max, bbox_lon_max=excluded.bbox_lon_max,
               matched_at_utc=excluded.matched_at_utc, sidecar_json=excluded.sidecar_json,
               meta_json=excluded.meta_json""",
        (
            ride_id, device, ride_name, cluster_id, sidecar.get("bike_type"),
            sidecar.get("duration_s"), sidecar.get("distance_km"),
            lat_min, lon_min, lat_max, lon_max,
            datetime.now(timezone.utc).isoformat(), sidecar_json, meta_json,
        ),
    )

    conn.execute("DELETE FROM ride_checkpoints WHERE ride_id = ?", (ride_id,))
    cp = checkpoints.reset_index(drop=True)
    rows = list(zip(
        [ride_id] * len(cp), range(len(cp)), cp.t_utc_ms.astype(int), cp.raw_dist_m.astype(float),
        cp.lat.astype(float), cp.lon.astype(float), cp.edge_id, cp.forward.astype(int),
        cp.offset_m.astype(float), cp.mapped_dist_m.astype(float),
    ))
    conn.executemany(
        """INSERT INTO ride_checkpoints
           (ride_id, seq, t_utc_ms, raw_dist_m, lat, lon, edge_id, forward, offset_m, mapped_dist_m)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )
    conn.commit()


def load_checkpoints(conn, ride_id):
    return pd.read_sql_query(
        "SELECT * FROM ride_checkpoints WHERE ride_id = ? ORDER BY seq", conn, params=(ride_id,)
    )


def load_edges(conn, cluster_id=None):
    if cluster_id is None:
        df = pd.read_sql_query("SELECT * FROM edges", conn)
    else:
        df = pd.read_sql_query("SELECT * FROM edges WHERE cluster_id = ?", conn, params=(cluster_id,))
    df["geometry"] = df["geometry"].apply(wkb.loads)
    return gpd.GeoDataFrame(df, geometry="geometry", crs=4326)


def resolve_track_position(conn, ride_id, mapped_dist_m):
    """Vectorized: map an array of mapped_dist_m values (along the ride's matched
    route) to their (edge_id, offset_m)."""
    cp = load_checkpoints(conn, ride_id)
    new_edge = cp.edge_id != cp.edge_id.shift()
    seq = cp.loc[new_edge, ["edge_id", "forward", "mapped_dist_m", "offset_m"]].reset_index(drop=True)

    placeholders = ",".join("?" * len(seq))
    lengths = pd.read_sql_query(
        f"SELECT edge_id, length FROM edges WHERE edge_id IN ({placeholders})",
        conn, params=list(seq.edge_id),
    ).set_index("edge_id")["length"]
    seq["length"] = lengths.loc[seq.edge_id].values

    # the first checkpoint on this edge is rarely exactly at its a-end (offset 0) --
    # back it out to the edge's true mapped_dist_m boundary using that checkpoint's
    # own offset_m, rather than assuming "first checkpoint == edge start".
    fwd = seq.forward.values.astype(bool)
    seq["start"] = np.where(
        fwd, seq.mapped_dist_m - seq.offset_m, seq.mapped_dist_m + seq.offset_m - seq.length
    )

    target = np.asarray(mapped_dist_m)
    idx = np.clip(np.searchsorted(seq.start.values, target, side="right") - 1, 0, len(seq) - 1)
    sel = seq.iloc[idx]
    rel = target - sel.start.values
    offset_m = np.where(sel.forward.values.astype(bool), rel, sel.length.values - rel)
    return pd.DataFrame({"edge_id": sel.edge_id.values, "offset_m": offset_m})


def project_sensor(conn, ride_id, df, gps):
    """Project a raw, un-resampled sensor dataframe (every row, not pre-binned) onto
    the ride's stored matched track: adds edge_id/offset_m/mapped_dist_m/velocity_mps
    per row. Rows outside the checkpoints' time range (ride not matched there, or
    sensor recorded slightly before/after GPS lock) are dropped."""
    cp = load_checkpoints(conn, ride_id)
    df = df[df.t_utc_ms.between(cp.t_utc_ms.min(), cp.t_utc_ms.max())].copy()
    df["velocity_mps"] = np.interp(df.t_utc_ms, gps.t_utc_ms, gps.speed_mps)
    df["mapped_dist_m"] = np.interp(df.t_utc_ms, cp.t_utc_ms, cp.mapped_dist_m)
    pos = resolve_track_position(conn, ride_id, df.mapped_dist_m.values)
    df["edge_id"] = pos.edge_id.values
    df["offset_m"] = pos.offset_m.values
    return df

