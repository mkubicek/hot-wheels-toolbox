# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Reads the places of the car in the upper bend and on the green ramp. Other scripts import from here.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/places.py

Input   work/route/track_<clip>.json (friction/track_all.py), work/clips/takeoff.json
Output  median speed from place to place, for a first look
Time    less than 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS

TIMES = {(r["clip"], r["i"]): r for r in json.load(open("clips/takeoff.json"))}
W = {l: json.load(open(f"route/track_{l}.json")) for l in LAUNCH_SECONDS}


def places_of_launch(l, i):
    a = np.array(W[l][str(i)])
    r = TIMES[(l, i)]
    k = a[:, 0]
    b = a[(k <= r["t358"] + 12) & (a[:, 3] > 0.03) & (a[:, 1] < 540)]
    m = a[(k > r["t358"] + 14) & (a[:, 4] > 0.4) & (a[:, 3] > 0.05)]
    return b, m


if __name__ == "__main__":
    C = np.arange(235, 535, 15.0)
    G = {}
    # time at which the car's middle passes given places (linear interpolation between frames)
    for (l, i), r in TIMES.items():
        b, m = places_of_launch(l, i)
        s, k = b[:, 1], b[:, 0]
        o = np.maximum.accumulate(s)
        ok = np.r_[True, np.diff(o) > 0.5]
        T = np.interp(C, o[ok], k[ok], left=np.nan, right=np.nan)
        G[(l, i)] = T
    print("median time (frames) from place to place, 15 mm steps; speeds in m/s")
    print("  s:", " ".join("%5.0f" % c for c in (C[1:] + C[:-1]) / 2))
    for t in "AB":
        for c in ("C1", "C2"):
            for bt in "DE":
                X = np.array(
                    [np.diff(G[k]) for k, r in TIMES.items() if r["track"] == t and r["car"] == c and r["bat"] == bt]
                )
                print(t, c, bt, " ".join("%5.2f" % v for v in 15 * 0.12 / np.nanmedian(X, 0)))
