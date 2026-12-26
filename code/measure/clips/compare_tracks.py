# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""How much slower the car is on A than on B, place by place, at equal launch speed. Makes docs/RESULTS.md, chapter 1.2.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/compare_tracks.py

Input   work/clips/sections.json (launch_times.py), takeoff.json (read_times.py), work/photos/path.npz
Output  work/clips/balance.json and printed tables: speed of A against B in percent, both cars and each car alone;
        at the end the effect of the cells (E against D +4.8%) and of the car (C2 against C1 +7.8%) on the green ramp (this
        fit is without the last term below)
Time    some seconds

How: the time the car needs to pass one spot stands for its speed. For each place
    log(time) = constant + track + car + slope * log(time from the launch ramp to the top of the loop)
is fitted to all launches, with small weights for outliers. The last term makes the launches equally strong, so that a
stronger or weaker motor does not count. The errors are standard errors from 250 random selections of the launches.
The second table uses the time from the top of the loop to jump 2 for the last term.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


launch_times = {(r["clip"], r["i"]): r for r in json.load(open("clips/sections.json"))}
launches = json.load(open("clips/takeoff.json"))
z = np.load("photos/path.npz")
th = z["th"]
med = np.nanmedian
on_a = np.array([r["track"] == "A" for r in launches]) * 1.0
is_c2 = np.array([r["car"] == "C2" for r in launches]) * 1.0
column = lambda k: np.array([launch_times[(r["clip"], r["i"])].get(k, np.nan) for r in launches], float)
ramp_to_loop = np.log(column("tl") - column("tr"))
loop_to_jump_2 = np.log(column("tj") - column("tl"))
bf = np.array([r["bfr"] for r in launches], float)
bb = np.array([r["bre"] for r in launches], float)
time_to_pass = bb - bf
mid = (bf + bb) / 2


def robust_fit(X, y):
    w = np.ones(len(y))
    for _ in range(40):
        b = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        r = y - X @ b
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        w = 1 / (1 + (r / (2.5 * s)) ** 2)
    return b, s


def effect_of_a(y, cov, sel=None):
    Y = np.log(y)
    X = np.c_[np.ones(len(Y)), on_a, is_c2, cov - np.nanmean(cov)]
    # launches without a clear trace at this place are left out
    ok = np.isfinite(Y) & np.isfinite(X).all(1) & (True if sel is None else sel)
    if sel is not None:
        X = X[:, [0, 1, 3]]
    b, s = robust_fit(X[ok], Y[ok])
    rng = np.random.default_rng(1)
    n = ok.sum()
    bs = np.array([robust_fit(X[ok][q], Y[ok][q])[0][1] for q in rng.integers(0, n, (250, n))])
    return 100 * (np.exp(-b[1]) - 1), 100 * bs.std(), n, 100 * s


PLACES = (
    [("jump before the bend", column("sj"))]
    + [
        (f"upper bend {a} deg", med(time_to_pass[:, (th >= a - 3) & (th <= a + 3)], 1))
        for a in (242, 250, 258, 266, 274, 320, 344, 358)
    ]
    + [("green ramp", np.array([r["pass"] for r in launches], float))]
)
out = []
for nm, cov in (
    ("equal time ramp -> top of the loop", ramp_to_loop),
    ("equal time top of the loop -> jump", loop_to_jump_2),
):
    print("\n" + nm + ": speed of A against B, %")
    for n, y in PLACES:
        e = effect_of_a(y, cov)
        e1 = effect_of_a(y, cov, is_c2 == 0)
        e2 = effect_of_a(y, cov, is_c2 == 1)
        print(
            f"  {n:22s} both {e[0]:+5.1f} +- {e[1]:.1f}   C1 {e1[0]:+5.1f} +- {e1[1]:.1f}   C2 {e2[0]:+5.1f} +- "
            f"{e2[1]:.1f}"
        )
        out.append((nm, n, e[0], e[1]))
json.dump(out, open("clips/balance.json", "w"))
print("\nper set of cells (C2 and C1 together), equal loop time:")
for bat in "DE":
    k = np.array([r["bat"] == bat for r in launches])
    for n, y in (PLACES[1], PLACES[2], PLACES[8], PLACES[9]):
        Y = np.log(y)
        X = np.c_[np.ones(len(Y)), on_a, is_c2, loop_to_jump_2 - np.nanmean(loop_to_jump_2)]
        ok = np.isfinite(Y) & np.isfinite(X).all(1) & k
        b, s = robust_fit(X[ok], Y[ok])
        print(f"  {bat} {n:22s} {100 * (np.exp(-b[1]) - 1):+5.1f} %")
print("\neffect of the cells (E against D) on the time ramp -> top of loop:")
X = np.c_[np.ones(len(launches)), on_a, is_c2, np.array([r["bat"] == "E" for r in launches]) * 1.0]
b, s = robust_fit(X, ramp_to_loop)
rng = np.random.default_rng(0)
bs = np.array([robust_fit(X[q], ramp_to_loop[q])[0][3] for q in rng.integers(0, len(launches), (250, len(launches)))])
print(f"  cells E {100 * (np.exp(-b[3]) - 1):+.1f} +- {100 * bs.std():.1f} % faster")
Y = np.log(np.array([r["pass"] for r in launches], float))
ok = np.isfinite(Y)
b, s = robust_fit(X[ok], Y[ok])
print(
    f"  on the green ramp: cells E {100 * (np.exp(-b[3]) - 1):+.1f} %, C2 against C1 "
    f"{100 * (np.exp(-b[2]) - 1):+.1f} %, A against B {100 * (np.exp(-b[1]) - 1):+.1f} %"
)
