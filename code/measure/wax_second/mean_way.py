# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Mean way of the car in the picture, from jump 2 through the upper bend to just behind jump 3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/mean_way.py

Input   work/wax_second/timer/trk/
Output  work/wax_second/timer/mean_way.npy: one point per pixel of way. Takes some seconds.

It also prints for every run the picture where the car leaves jump 2. These numbers are typed in as START in
car_edges.py.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, UnivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax_second.run_pictures import FOLDER

pts = []
for r in range(33):
    o = np.load(FOLDER + f"trk/c{r:02d}.npz")["o"]
    # start of the flight track: first picture with x in 430..560 and area>1500 and then moving right
    x = o[:, 1]
    y = o[:, 2]
    A = o[:, 7]
    i0 = None
    for i in range(len(o) - 3):
        if (
            A[i] > 1200
            and 425 < x[i] < 560
            and 15 < x[i + 1] - x[i] < 50
            and 15 < x[i + 2] - x[i + 1] < 50
            and 560 < y[i] < 630
        ):
            i0 = i
            break
    i1 = i0
    while (
        i1 + 1 < len(o)
        and np.hypot(x[i1 + 1] - x[i1], y[i1 + 1] - y[i1]) < 48
        and not (i1 - i0 > 30 and y[i1 + 1] > 600 and x[i1 + 1] < 636)
    ):
        i1 += 1
    P = np.c_[
        np.full(i1 - i0 + 1, r), o[i0 : i1 + 1, 0], x[i0 : i1 + 1], y[i0 : i1 + 1], A[i0 : i1 + 1], o[i0 : i1 + 1, 3:7]
    ]
    pts.append(P)
    print(
        r, "start pic", int(o[i0, 0]), "x0 %.0f" % x[i0], "end pic", int(o[i1, 0]), "x1 %.0f" % x[i1], "n", i1 - i0 + 1
    )
P = np.concatenate(pts)
# start with the way of run 1, lay the points of all runs onto it and take their middle, four rounds
r1 = P[P[:, 0] == 1]
xy = r1[:, 2:4]


def resample(xy, step=1.0):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    n = int(s[-1] / step) + 1
    g = np.arange(n) * step
    return np.c_[np.interp(g, s, xy[:, 0]), np.interp(g, s, xy[:, 1])]


C = resample(xy)
for it in range(4):
    d = np.hypot(P[:, None, 2] - C[None, :, 0], P[:, None, 3] - C[None, :, 1])
    k = d.argmin(1)
    near = d.min(1) < 15
    s = np.arange(len(C), dtype=float)[k]
    # smooth x(s), y(s)
    o = np.argsort(s[near])
    ss = s[near][o] + np.random.default_rng(0).uniform(0, 1e-3, near.sum())
    o2 = np.argsort(ss)
    X = P[near, 2][o][o2]
    Y = P[near, 3][o][o2]
    ss = ss[o2]
    ss = np.maximum.accumulate(ss + np.arange(len(ss)) * 1e-6)
    fx = UnivariateSpline(ss, X, k=3, s=len(ss) * 1.2**2)
    fy = UnivariateSpline(ss, Y, k=3, s=len(ss) * 1.2**2)
    g = np.linspace(ss[0], ss[-1], 4000)
    C = resample(np.c_[fx(g), fy(g)])
    print(
        it,
        len(C),
        near.sum(),
        len(P),
        "rms",
        np.sqrt(np.mean((X - fx(ss)) ** 2)),
        np.sqrt(np.mean((Y - fy(ss)) ** 2)),
        len(fx.get_knots()),
    )
# extend a little past both ends (straight)
u = (C[0] - C[12]) / np.hypot(*(C[0] - C[12]))
v = (C[-1] - C[-15]) / np.hypot(*(C[-1] - C[-15]))
C = np.vstack([C[0] + u * np.arange(30, 0, -1)[:, None], C, C[-1] + v * np.arange(1, 61)[:, None]])
# behind the edge of jump 3 the car flies on: points of its real way in run 1
k = np.concatenate([C[1040:1100:20], [(632, 625.6), (615, 623), (594, 621), (575, 620), (555, 620), (535, 620.5)]])
s = np.r_[0, np.cumsum(np.hypot(*np.diff(k, axis=0).T))]
q = CubicSpline(s, k)(np.linspace(0, s[-1], 2000))
ss = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
n = int(ss[-1])
e = np.c_[np.interp(np.arange(n), ss, q[:, 0]), np.interp(np.arange(n), ss, q[:, 1])]
WAY = np.vstack([C[:1040], e])
d = np.hypot(*np.diff(WAY, axis=0).T)
print(len(WAY), d.min(), d.max())
np.save(FOLDER + "mean_way.npy", WAY)
