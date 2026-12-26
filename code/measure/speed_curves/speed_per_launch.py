# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Smooth speed curves of all 89 launches from the passing times.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/speed_curves/speed_per_launch.py

Input   work/speed_curves/pas/, data/render/typical_run_A.csv and typical_run_B.csv
Output  work/speed_curves/speeds.npz: V = speed in mm/s and t = time in s for every launch and place; a table of the
        medians of every group. Takes some seconds.

The speed scale is the one of the typical runs. Only the differences between the launches are measured here.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import make_smoothing_spline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from speed_curves.cameras_and_route import launches
from speed_curves.passing_times import SA, SB, tA, tB

warnings.filterwarnings("ignore")  # places that no launch shows
SMOOTHING = 3e4  # the deviation from the typical run may only change slowly in time

L = launches()
files = [np.load(f"speed_curves/pas/{l['clip']}_{l['car']}_{l['i']:02d}.npz") for l in L]
places = files[0]["A"]
seen = np.array([q["z"] for q in files])
track, car, cells, score = [np.array([l[k] for l in L]) for k in ("track", "car", "cells", "score")]
typical = {"A": np.interp(places, SA, tA), "B": np.interp(places, SB, tB)}

# Some places show the car a little early or late (view, hidden parts). This common offset of each place comes from the
# launches of car C2 on the same track; the start of every launch comes from the launch ramp.
start = np.zeros(len(L))
offset = {}
ramp = (places > 80) & (places < 380)
for t in "AB":
    group = np.where(track == t)[0]
    c2 = np.where((track == t) & (car == "C2"))[0]
    late = seen[c2] - typical[t]
    o = np.nanmedian(late - np.nanmedian(late[:, ramp], 1)[:, None], 0)
    for _ in range(3):
        for i in group:
            start[i] = np.nanmedian((seen[i] - typical[t] - o)[ramp])
        o = np.nanmedian(seen[c2] - typical[t] - start[c2][:, None], 0)
    offset[t] = o
deviation = np.array([(seen[i] - start[i] - offset[track[i]]) - typical[track[i]] for i in range(len(L))])

share_seen = np.isfinite(deviation).mean(0)
smooth = np.zeros_like(deviation)
speed = np.zeros_like(deviation)
scatter = []
for i in range(len(L)):
    u = typical[track[i]]
    ok = np.isfinite(deviation[i]) & (share_seen > 0.5)
    for _ in range(3):
        f = make_smoothing_spline(u[ok].astype(float), deviation[i][ok], lam=SMOOTHING)
        rest = deviation[i] - f(u)
        ok &= np.abs(rest) < max(3 * 1.4826 * np.nanmedian(np.abs(rest[ok])), 0.4)
    smooth[i] = f(u)
    scatter.append(np.sqrt(np.mean(rest[ok] ** 2)))
    speed[i] = np.gradient(places) / np.maximum(np.gradient(u + smooth[i]), 0.05) * 120
print("scatter around the smooth curve, pictures: median %.2f, worst %.2f" % (np.median(scatter), max(scatter)))

time = np.array([typical[track[i]] + smooth[i] for i in range(len(L))]) / 120
edge = int(np.argmin(np.abs(places - 2350)))
print("median speed in mm/s: after the launch ramp, top of the loop, before the bend, after it, edge | ms to the edge")
for t in "AB":
    for c in ("C1", "C2"):
        for b in "DE":
            q = (track == t) & (car == c) & (cells == b)
            at = lambda x: np.median(speed[q][:, np.argmin(np.abs(places - x))])
            row = " ".join("%5.0f" % at(x) for x in (370, 980, 1700, 2250, 2350))
            print(t, c, b, row, "| %.0f" % np.median(time[q][:, edge] * 1000))
names = {k: np.array([l[k] for l in L]) for k in ("clip", "track", "car", "cells", "i", "start", "score")}
np.savez("speed_curves/speeds.npz", places=places, t=time, V=speed, scatter=scatter, **names)
