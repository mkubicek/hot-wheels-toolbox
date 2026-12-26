# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Effect of the track and of the car on the speed in every part of the upper bend, at equal speed before it.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/bend_comparison.py

Input   work/clips/delay.npy, nose.json, bend.json, work/photos/path.npz
Output  work/clips/table.json: one line per launch, used by launch_times.py; a printed table
Time    about 3 seconds

How: log(time) = constant + car + track + slope * log(time at an earlier place), fitted with weights against outliers.
The errors come from 400 random selections of the launches.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


med = np.nanmedian
passing_times = np.load("clips/delay.npy", allow_pickle=True).item()
z = np.load("photos/path.npz")
th = z["th"]
jump_2 = {(r["clip"], r["i"]): r for r in json.load(open("clips/nose.json"))}
launches = []
for k, (T, car, sc) in passing_times.items():
    f, r = T[:, 0], T[:, 1]
    g = lambda a, b, x: med(x[(th >= a) & (th <= b)])
    n = jump_2[k]
    mid = (f + r) / 2
    launches.append(
        dict(
            clip=k[0],
            i=k[1],
            track=k[0][0],
            car=car,
            sc=sc,
            bat="D" if k[0] in ("A-D-1", "B-D-3") else "E",
            vj=n["v"],
            w1=g(240, 262, r - f),
            w2=g(262, 279, r - f),
            w3=g(334, 349, r - f),
            w4=g(352, 364, r - f),
            fr=(g(359, 364, f) - g(242, 248, f)),
            re=(g(352, 364, r) - g(242, 248, r)),
            mi=g(359, 364, mid) - g(242, 248, mid),
            t245=g(242, 248, mid),
            tj=n["tn0"],
        )
    )
values = lambda k, s=None: np.array([r[k] for r in launches if s is None or s(r)], float)
print(
    "correlation over all launches: jump speed with time to pass at 240-262 deg: %.2f; with time 245->362 deg: %.2f; "
    "first width with last width: %.2f"
    % tuple(
        np.corrcoef(np.log(x), np.log(y))[0, 1]
        for x, y in ((values("vj"), values("w1")), (values("vj"), values("mi")), (values("w1"), values("w4")))
    )
)


def compare(yk, xk, nm):
    """log(y)=car + track + battery + slope*log(x), robust; track effect as speed percent"""
    y = np.log(values(yk))
    cols = [
        np.ones(len(launches)),
        np.array([r["car"] == "C2" for r in launches], float),
        np.array([r["track"] == "A" for r in launches], float),
    ]
    if xk:
        cols.append(np.log(values(xk)) - np.nanmean(np.log(values(xk))))
    X = np.c_[tuple(cols)]
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y2 = X[ok], y[ok]

    def fit(X, y):
        w = np.ones(len(y))
        for _ in range(30):
            b = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
            r = y - X @ b
            s = 1.4826 * np.median(np.abs(r)) + 1e-9
            w = 1 / (1 + (r / (2.5 * s)) ** 2)
        return b, s

    b, s = fit(X, y2)
    rng = np.random.default_rng(0)
    bs = np.array([fit(X[q], y2[q])[0] for q in rng.integers(0, len(y2), (400, len(y2)))])
    print(
        f"  {nm:66s} A slower by {100 * (np.exp(b[2]) - 1):+5.1f}% +-{100 * bs[:, 2].std():.1f}   C2 against C1 "
        f"{100 * (np.exp(b[1]) - 1):+5.1f}% +-{100 * bs[:, 1].std():.1f}"
        + (f"   slope {b[3]:+.2f}+-{bs[:, 3].std():.2f}" if xk else "")
        + f"   spread {100 * s:.1f}%"
    )


for r in launches:
    r["invj"] = 1 / r["vj"]
print("plain comparison")
compare("invj", None, "jump before the bend")
for k, n in (
    ("w1", "bend 240-262"),
    ("w2", "bend 262-279"),
    ("w3", "bend 334-349"),
    ("w4", "bend 352-364"),
    ("mi", "time from 245 to 362 deg"),
):
    compare(k, None, n)
print("at equal speed at an earlier place")
compare("w1", "invj", "bend 240-262 at equal jump speed")
compare("w4", "w1", "bend 352-364 at equal speed at 240-262")
compare("w3", "w1", "bend 334-349 at equal speed at 240-262")
compare("mi", "w1", "time 245 to 362 at equal speed at 240-262")
compare("w4", "w2", "bend 352-364 at equal speed at 262-279")
json.dump(launches, open("clips/table.json", "w"))
