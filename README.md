# velowind

Turns recorded bike rides (GPS, accelerometer, gyroscope, sound, optionally
barometer) into a **cycling comfort map**: each ride's GPS track is map-matched onto
the local OSM cycling network, and accelerometer roughness from many rides is
aggregated per ~25 m stretch of road/path.

## Data

Each ride is recorded by a companion phone app as a zip containing per-sensor CSVs
(`gps.csv`, `accel.csv`, `gyro.csv`, `sound.csv`, optionally `pressure.csv`) plus a
`meta.json` (sensor/recording config). A sidecar `<ride_name>.json` next to the zip
holds a quick summary (bbox, duration, distance, row counts).

Expected layout (not included in this repo — gitignored, bring your own data):

```
data/dataset/<device_id>/<ride_name>.zip
data/dataset/<device_id>/<ride_name>.json
```

## Project layout

```
velowind/
  io.py         # Rides / LazyDataDict: load ride zips into pandas DataFrames
  osm_match.py  # OSM graph loading, HMM map-matching, chunk aggregation pipeline
  db.py         # SQLite persistence: edges/rides/ride_checkpoints, project_sensor()
  roughness.py  # velocity-normalized roughness scoring, cross-ride merge, folium plot
  cli.py        # `velowind match` / `velowind export` entrypoint
TRACK_DB_PLAN.md  # design + migration plan the persistence layer above implements
ROUGHNESS_PLAN.md # design for the velocity-normalized roughness scoring above
velowind.sqlite # the persisted track DB (gitignored, built by `velowind match`)
osm/            # cached OSM extracts per ride cluster (gitignored, built on demand)
```

`master.ipynb` and `preprocessing.ipynb` are scratch notebooks from early
development (ad hoc testing / the original `Rides` class prototyping,
respectively) — neither is a maintained pipeline; don't rely on them.

## Setup

The Python environment is nix-managed via `.envrc` (`direnv allow` once), pointing
at the system flake `/etc/nixos/shells/velowind.nix`, which provides
numpy/pandas/geopandas/osmnx/leuvenmapmatching/scikit-learn/etc. `pyproject.toml`
only registers `velowind` as an importable package — it does not manage
dependencies.

Also needed, outside the nix shell:
- **`osmium`** on `PATH` (used to cut per-ride-cluster extracts out of a larger PBF).
- A regional OSM extract at **`osm/area.osm.pbf`** covering all your rides (e.g. from
  [Geofabrik](https://download.geofabrik.de/)) — not included, bring your own.

## Usage

Load and inspect a ride:

```python
from velowind import Rides

r = Rides()
r.ride = (device_id, ride_name)   # or r.set_random()
r.data["gps"], r.data["acc"], r.data["gyro"], r.data["snd"]  # pandas DataFrames
r.mk_plot()                        # quick Plotly map of the GPS track
```

Map-match rides into the track DB (`velowind.sqlite`, created on first use):

```
python -m velowind.cli match --all               # match every ride in the dataset
python -m velowind.cli match --device D --ride R # match one specific ride
python -m velowind.cli match --device D          # match every ride of one device
python -m velowind.cli match --all --overwrite   # force re-matching already-stored rides
```

This builds/reuses a per-cluster OSM graph, map-matches each selected ride's GPS
track onto it (HMM-based, handles long unbroken OSM edges and dense junctions — see
`TRACK_DB_PLAN.md` §0 for background), and persists the result (matched edges +
per-checkpoint position) to `velowind.sqlite`. A ride already in the DB is skipped
unless `--overwrite` is passed, and a cluster's OSM graph is only built at all if at
least one of its selected rides actually needs (re)matching — so re-running `match`
after the first time is cheap.

Export the persisted matches into a comfort map:

```
python -m velowind.cli export --out comfort_chunks.gpkg
```

Reads `rides`/`ride_checkpoints`/`edges` back out of the DB, projects every ride's
raw accelerometer data onto its matched route (`db.project_sensor`), aggregates
roughness into 25 m chunks, and writes a GeoPackage (viewable in QGIS) — no
re-matching needed.

## The track DB

`velowind/db.py` persists each ride's map-match once (`edges`, `rides`,
`ride_checkpoints` tables — schema in `TRACK_DB_PLAN.md` §3) and exposes a generic
way to project *any* raw, un-resampled sensor dataframe (accelerometer, gyro,
pressure, sound — anything with `t_utc_ms`) onto a ride's stored matched track:

```python
from velowind import db

conn = db.connect("velowind.sqlite")
projected = db.project_sensor(conn, ride_id, df, gps)
# -> df + edge_id, offset_m, mapped_dist_m, velocity_mps per row
```

Velocity always comes from the GPS's own recorded `speed_mps`, time-interpolated —
never derived from differencing matched position — so it stays artifact-free even
where the matched polyline cuts a corner the real ride didn't. Position/velocity
are added at full sample resolution; binning them down to some spatial/temporal
aggregate (today's 1 m roughness RMS for accelerometer, via
`osm_match.resample_acc_dist`) is a separate step layered on top, left open for
sensors that need a different resolution (e.g. sound, for car-pass detection).

## Velocity-normalized roughness

The raw RMS accelerometer magnitude (`comfort_chunks.gpkg`'s `roughness_median`/
`roughness_p90`) isn't comparable across rides taken at different speeds: the same
road surface produces a larger measured RMS at higher speed. `velowind/roughness.py`
adds a velocity-normalized score on top, as standalone functions for
notebook/interactive use (no CLI wiring — the normalization formula is meant to be
tuned, not fixed into a pipeline yet):

```python
from velowind import db, Rides
from velowind.osm_match import resample_acc_dist
from velowind.roughness import (
    compute_roughness, merge_segment_roughness, attach_chunk_geometry, plot_roughness_map,
)

conn = db.connect("velowind.sqlite")
r = Rides()
r.ride = (device_id, ride_name)
proj = db.project_sensor(conn, ride_id, r.data["acc"], r.data["gps"])
binned = compute_roughness(resample_acc_dist(proj))   # roughness = mag / velocity_mps ** velocity_exponent
binned["ride_id"] = ride_id
# concat across rides, then:
merged = merge_segment_roughness(points)              # one row per chunk_id, median/p90/mean + n_rides
chunks = attach_chunk_geometry(merged, edges).to_crs(4326)
plot_roughness_map(chunks)                            # folium map, segments colored by score
```

`velocity_exponent` (default 2, from the `v² · z''(x)` chain-rule argument for a
rigid-contact accelerometer) is a free parameter rather than a constant: phone
mount position varies per ride and changes how strongly road vibration couples in,
so the right exponent isn't fixed. See `ROUGHNESS_PLAN.md` for the full rationale,
including an empirical note that on the current dataset (mixed mount positions
across rides) correlation between score and velocity is minimized closer to
`velocity_exponent≈0.5`, not the physically-derived default of 2 — worth
experimenting with per ride/mount position rather than trusting the default blindly.

## Status

The full `TRACK_DB_PLAN.md` migration is implemented: `velowind/` is a package
(`io.py`, `osm_match.py`, `db.py`, `cli.py`) with the SQLite persistence layer,
generic `project_sensor`, and `match`/`export` CLI described above. See
`TRACK_DB_PLAN.md` for the design rationale, schema, and algorithms if you're
changing any of this.

`ROUGHNESS_PLAN.md`'s velocity-normalized roughness scoring is also implemented
(`velowind/roughness.py`) and verified end-to-end against the full `velowind.sqlite`
(107 rides, both clusters) — see that file for the design rationale.
