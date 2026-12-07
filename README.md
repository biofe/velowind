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
TRACK_DB_PLAN.md # design + migration plan for the in-progress SQLite persistence layer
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

Run the map-matching + comfort aggregation pipeline:

```
python -m velowind.osm_match
```

This builds/reuses a per-cluster OSM graph, map-matches each ride's GPS track onto
it (HMM-based, handles long unbroken OSM edges and dense junctions — see
`TRACK_DB_PLAN.md` §0 for background), aggregates accelerometer roughness into
25 m chunks, and writes `comfort_chunks.gpkg` (viewable in QGIS). Currently this
re-matches every ride on every run and the ride selection is hardcoded in
`osm_match.py`'s `__main__` — see Status below.

## Status

The `velowind.py`/`comfort_map.py` split into a `velowind/` package is done. Still
to come, per `TRACK_DB_PLAN.md`: a SQLite persistence layer (`velowind/db.py`) so
map-matching results are computed once per ride and reused, a generic
sensor-to-track projection function (position + velocity for any sensor, not just
accelerometer), and a `velowind` CLI (`match`/`export` subcommands) as the real
entrypoint. Read `TRACK_DB_PLAN.md` for the full schema, algorithms, and migration
checklist.
