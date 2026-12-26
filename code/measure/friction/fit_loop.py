# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Speed from the launch ramp through the loop to jump 2: an energy balance fitted to the measured times and speeds.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/fit_loop.py

Input   work/route/route.json (first_half_line.py), work/clips/sections.json (launch_times.py), work/photos/ramp.npy
Output  work/friction/loopfit.json; prints for each track and cells: start speed, friction in the loop, share of energy
        lost at the entrance of the loop, and the misfit
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.loop_line import LOOP_ANGLES, loop_points

pieces = {r["name"]: np.array(r["p"])[:, :3] for r in json.load(open("route/route.json"))}
G = 9810.0
med = np.nanmedian
X = np.r_[pieces["launch"], pieces["air1"][1:], pieces["loop"][1:], pieces["takeoff2"][1:]]
nm = (
    ["launch"] * len(pieces["launch"])
    + ["air1"] * (len(pieces["air1"]) - 1)
    + ["loop"] * (len(pieces["loop"]) - 1)
    + ["takeoff2"] * (len(pieces["takeoff2"]) - 1)
)
nm = np.array(nm)
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
q = np.arange(0, s[-1], 4.0)
P = np.array([np.interp(q, s, X[:, k]) for k in range(3)]).T
part = nm[np.minimum(np.searchsorted(s, q), len(nm) - 1)]

Q = np.array([gf(P[:, k], 6, mode="nearest") for k in range(3)]).T
d1 = np.gradient(Q, 4.0, axis=0)
d2 = np.gradient(d1, 4.0, axis=0)
K = np.linalg.norm(np.cross(d1, d2), axis=1) / np.linalg.norm(d1, axis=1) ** 3

RL = np.load("photos/ramp.npy")
rs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(RL, axis=0), axis=1))]
nearest_place = lambda p: float(q[np.argmin(np.linalg.norm(P - p, axis=1))])
sr = nearest_place(np.array([np.interp(65, rs, RL[:, k]) for k in range(3)]))
lp = loop_points(10)
sl = nearest_place(np.array([np.interp(-78, -LOOP_ANGLES, lp[:, k]) for k in range(3)]))
se = q[-1]
print(
    "stations: ramp %.0f, loop 78 deg %.0f, edge of jump 2 %.0f mm; heights %.0f %.0f %.0f"
    % (sr, sl, se, *[np.interp(a, q, P[:, 1]) for a in (sr, sl, se)])
)
enter = q[part == "loop"][0]


def run_loop(v0, mu, hit, rr=0.03):  # speed at every place, one-off loss (share of energy) at the loop entrance
    i0 = int(np.searchsorted(q, sr))
    e = v0 * v0
    v = np.full(len(q), np.nan)
    v[i0] = v0
    done = False
    for i in range(i0, len(q) - 1):
        fr = 0 if part[i] == "air1" else rr * G + mu * K[i] * e
        e = e - 2 * fr * 4 - 2 * G * (P[i + 1, 1] - P[i, 1])
        if not done and q[i + 1] >= enter:
            e *= 1 - hit
            done = True
        if e < 1e5:
            return v
        v[i + 1] = np.sqrt(e)
    return v


def time_between(v, a, b, extra=0):
    m = (q >= a) & (q <= b) & np.isfinite(v)
    return (4 / v[m]).sum() * 120 + extra


S = json.load(open("clips/sections.json"))
out = {}
for t in "AB":
    for b in "DE":
        z = [r for r in S if r["track"] == t and r["bat"] == b and "tr" in r and "tl" in r]
        f = lambda k: med([k(r) for r in z])
        y = [
            f(lambda r: 120 / r["sr"]),
            f(lambda r: 120 / r["sl"]),
            f(lambda r: 120 / r["sj"]),
            f(lambda r: r["tl"] - r["tr"]),
            f(lambda r: r["tj"] - r["tl"]),
        ]

        def res(p):
            v = run_loop(p[0] * 1000, p[1], p[2])
            if not np.isfinite(v[-1]):
                return np.ones(5) * 9
            vj = v[-1]
            return np.array(
                [
                    (p[0] * 1000 - y[0]) / 90,
                    (np.interp(sl, q, v) - y[1]) / 200,
                    (vj - y[2]) / 70,
                    (time_between(v, sr, sl) - y[3]) / 0.35,
                    (time_between(v, sl, se, 60 / vj * 120) - y[4]) / 0.35,
                ]
            )

        w = min(
            (
                least_squares(res, [y[0] / 1000, m0, h0], bounds=([3.5, 0, 0], [5.5, 0.4, 0.6]))
                for m0 in (0.02, 0.1)
                for h0 in (0.02, 0.15)
            ),
            key=lambda w: w.cost,
        )
        v = run_loop(w.x[0] * 1000, w.x[1], w.x[2])
        E = lambda a: np.interp(a, q, v) ** 2 / 2e6 + G * np.interp(a, q, P[:, 1]) / 1e6
        print(
            t,
            b,
            len(z),
            "measured",
            np.round(y, 2).tolist(),
            "| start %.2f m/s, wall friction in the loop %.3f, lost at the entrance %.0f%% of energy, misfit"
            % (w.x[0], w.x[1], 100 * w.x[2]),
            np.round(w.fun, 1).tolist(),
            "| energy ramp %.1f, loop top %.1f, jump 2 %.1f" % (E(sr), E(sl), E(se)),
        )
        out[t + b] = dict(v=np.nan_to_num(v).round(0).tolist(), fit=w.x.tolist())
json.dump(
    dict(q=q.tolist(), part=part.tolist(), y=P[:, 1].round(1).tolist(), P=P.round(1).tolist(), sr=sr, out=out),
    open("friction/loopfit.json", "w"),
)
