import os
from pathlib import Path
import io, json, zipfile

import numpy as np
import pandas as pd
import scipy as sci
from scipy import signal

import plotly.graph_objects as go

DATA_PATH = Path("data", "dataset")

GRAVITY = sci.constants.g

DEVICES = os.listdir(DATA_PATH)
RIDES = {}
for device in DEVICES:
    RIDES[device] = {}
    for f in os.listdir(DATA_PATH / device):
        ride, file_type = f.split(".", 1)
        if ride not in RIDES[device].keys():
            RIDES[device][ride] = []
        RIDES[device][ride].append(file_type)


class LazyDataDict(dict):
    """Dict that loads its values on first access, using the key."""

    def __init__(self):
        super().__init__()

    def __missing__(self, key):
        value = self._loader(key)      # only runs if key isn't cached yet
        self[key] = value              # cache it
        return value

    def _loader(self, ride):
        dat = {}
        zip = DATA_PATH / Path(ride[0], ride[1] + ".zip")
        with zipfile.ZipFile(zip) as z:
            ride_id = ride[1]
            read = lambda name: pd.read_csv(io.BytesIO(z.read(f"{ride_id}/{name}")))
            dat["acc"], dat["gps"], dat["snd"] = (
                read("accel.csv"),
                read("gps.csv"),
                read("sound.csv"),
            )
            dat["meta"] = json.loads(z.read(f"{ride_id}/meta.json"))
            names = set(z.namelist())
            # Newer rides may also have gyroscope, barometer and the rider's annotations
            dat["gyro"] = read("gyro.csv") if f"{ride_id}/gyro.csv" in names else None
            dat["ann"] = (
                read("annotations.csv")
                if f"{ride_id}/annotations.csv" in names
                else None
            )

            sensors = ['acc', 'gps', 'snd', 'gyro']
            # not all smartphones have a barometer -> make it optional
            p = read("pressure.csv") if f"{ride_id}/pressure.csv" in names else None
            if p is not None:
                dat["pressure"] = (
                    p
                )
                sensors += ['pressure']

            for k in sensors:
                dat[k]["dt_ms"] = dat[k].loc[:, "t_utc_ms"] - dat[k].loc[0, "t_utc_ms"]

            v = dat["gps"].speed_mps.values
            dat["gps"]["dt_s"] = dat["gps"]["dt_ms"] / 1000
            dat["gps"]["dist_m"] = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(dat["gps"].dt_s.values))]
            dat["gps"]["kmh"] = dat["gps"].speed_mps * 3.6
            dat["gps"]["elev_m"] = dat["gps"].alt_m.rolling(15, center=True, min_periods=1).median()

            dat["acc"]["mag"] = np.sqrt(np.abs(dat["acc"].ax**2 + dat["acc"].ay**2 + dat["acc"].az**2 - GRAVITY**2))

            to_dist = lambda t: np.interp(t, dat["gps"].dt_ms, dat["gps"].dist_m)
            # to_kmh = lambda t: np.interp(t, dat["gps"].dt_s, dat["gps"].kmh) # Keep this line for later use
            for sensor in ("acc", "snd"):
                df = dat[sensor]
                df["dist_m"] = to_dist(df.dt_ms)
        return dat


class Rides:
    def __init__(self):
        self.devices = os.listdir(DATA_PATH)
        self.rides = {}
        self.n_rides = 0
        # tuple containing first the device, then the ride id
        self._ride = None
        self._dat = LazyDataDict()
        self._init_done = False

        for device in self.devices:
            self.rides[device] = {}
            for f in os.listdir(DATA_PATH / device):
                ride, file_type = f.split(".", 1)
                if ride not in self.rides[device].keys():
                    self.rides[device][ride] = []
                self.rides[device][ride].append(file_type)
            self.n_rides += len(self.rides[device])

        self.n_devices = len(self.devices)
        self.ride_list = [(d, r) for d in self.rides for r in self.rides[d]]
        self.n_rides = len(self.ride_list)
        self._iter = 0


        rides = []
        for ride in self:
            with open(ride.json, "r") as f:
                js = json.load(f)
                js["bbox"] = {
                    key: value for key, value in zip(["a", "b", "c", "d"], js["bbox"])
                }
            rides.append(pd.json_normalize(js))
            rides[-1]["device"] = ride.ride[0]
        self.summary = pd.concat(rides, ignore_index=True).set_index(
            ["device", "ride_name"]
        )

        self._init_done = True

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) == 2:
                return self.rides[key[0]][key[1]]
            if len(key) == 1:
                return self.rides[key[0]]
            else:
                raise KeyError("key must have 1 or 2 elements")
        elif isinstance(key, str):
            return self.rides[key]
        else:
            raise KeyError("key must be a string or a tuple of length 1 or 2")

    def __iter__(self):
        return self

    def __next__(self):
        if self._iter == self.n_rides:
            self._iter = 0
            raise StopIteration
        ride = self.ride_list[self._iter]
        self._iter += 1
        self.ride = ride
        return self

    def set_random(self):
        device = np.random.choice(list(self.rides))
        ride = np.random.choice(list(self.rides[device]))
        self.ride = (device, ride)

    @property
    def ride(self):
        return self._ride

    @ride.setter
    def ride(self, value):
        device, ride = value
        if device in self.rides and ride in self.rides[device]:
            self._ride = (device, ride)
            if self._init_done:
                self.data = self._dat[self._ride]
        else:
            raise ValueError(f"No dataset found for {device}/{ride}")

    @property
    def name(self):
        return "_".join(self.ride)

    @property
    def zip(self):
        if self.ride is not None:
            if "zip" in self[self.ride]:
                return DATA_PATH / Path(self.ride[0], self.ride[1] + ".zip")
            else:
                raise FileNotFoundError(
                    f"No zip file present for {self.ride[0]}/{self.ride[1]}"
                )
        else:
            raise ValueError("No ride selected")

    @property
    def json(self):
        if self.ride is not None:
            if "json" in self[self.ride]:
                return DATA_PATH / Path(self.ride[0], self.ride[1] + ".json")
            else:
                raise FileNotFoundError(
                    f"No json file present for {self.ride[0]}/{self.ride[1]}"
                )
        else:
            raise ValueError("No ride selected")

    @property
    def labels_csv(self):
        if self.ride is not None:
            if "labels.csv" in self[self.ride]:
                return DATA_PATH / Path(self.ride[0], self.ride[1] + ".labels.csv")
            else:
                raise FileNotFoundError(
                    f"No .labels.csv file present for {self.ride[0]}/{self.ride[1]}"
                )
        else:
            raise ValueError("No ride selected")

    def geo_output(self):
        """Format gps and acc data for osm interface

        returns {ride_id: (gps_df, acc_df)}
        """
        self._iter = 0
        return {r.name: (r.data["gps"], r.data["acc"]) for r in self}

    def geo_output_ride(self):
        """Format gps and acc data for osm interface

        returns {ride_id: (gps_df, acc_df)}
        """
        return {self.name: (self.data["gps"], self.data["acc"])}


    def mk_plot(self, color=None, label=None, palette=None, gps=None):
        gps = gps if gps is not None else self.data["gps"]
        fig = go.Figure(
            go.Scattermap(
                lat=gps.lat,
                lon=gps.lon,
                mode="markers",
                marker=dict(
                    size=5,
                    color=color if color is not None else gps.dt_ms / 60_000,
                    colorscale=palette if palette is not None else "Turbo",
                    showscale=True,
                    colorbar=dict(title=label if label is not None else "min"),
                ),
                text=[
                    f"{t / 60_000:.1f} min · {d / 1000:.2f} km"
                    for t, d in zip(gps.dt_ms, gps.dist_m)
                ],
                hoverinfo="text",
            )
        )
        fig.update_layout(
            map=dict(
                style="open-street-map",
                center=dict(lat=gps.lat.mean(), lon=gps.lon.mean()),
                zoom=13,
            ),
            height=550,
            margin=dict(l=0, r=0, t=0, b=0),
        )
        return fig



### Code snippets

# Plot accelerometer frequencies

# acc = r.data["acc"]
# FS = 1000 / np.median(np.diff(acc.t_utc_ms))
#
# SFT = signal.ShortTimeFFT(np.ones(int(FS * 8)), int(FS * 8), FS)
# mag_stft = SFT.stft(acc.mag.values)
#
# T_lo, T_hi, f_lo, f_hi = SFT.extent(acc.dt_ms.shape[0])
#
# fig = make_subplots(rows=1, cols=1)#, shared_xaxes=True, vertical_spacing=0.012)
#                         #row_heights=[0.24, 0.1, 0.24, 0.14, 0.1, 0.1])
# fig.add_trace(go.Heatmap(
#     x = np.linspace(T_lo, T_hi, mag_stft.shape[1]),
#     y = np.linspace(f_lo, f_hi, mag_stft.shape[0]),
#     z = np.log10(np.abs(mag_stft)),
#     #zmin = -50,
#     #zmax = 0,
#     colorscale = "Viridis",
#     colorbar = dict(title="dB", len=0.24, y=0.47),
#     hovertemplate = "%{x:.2f}<br>%{y:.1f} Hz: %{z:.1f} dB<extra></extra>"), 1, 1)
# fig.show()
