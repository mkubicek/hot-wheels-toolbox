# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT 1.7, "lines in the picture": time of the car between fixed lines across the upper bend.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/line_times.py

Input   work/wax_second/timer/edges.npz, shift.npz, mean_way.npy, work/wax/clock.npz
Output  prints the passing times of every run and the change against the 11 runs before the wax. Takes some seconds.
        From the landing in the bend (line B0) to the end of the bend (B7): +7.6 +- 2.1% in runs 1 to 4 after the wax,
        -0.8 +- 1.1% in runs 5 to 12, -2.9 +- 1.1% in the last ten. Here +- is one standard error of the change.

This is the independent check of wax/before_and_after.py: no 3D model, no camera model. A line counts as passed when the
middle between front and rear end of the visible car is on it. The lines are fixed to the toy, not to the picture.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.clip_reader import RUN_SECONDS
from wax_second.run_pictures import FOLDER, clock

warnings.simplefilter("ignore")
WAY = np.load(FOLDER + "mean_way.npy")
EDGES = np.load(FOLDER + "edges.npz")
FIRST = int(EDGES["c0"])
SHIFT = np.load(FOLDER + "shift.npz")


def passing_time(pos, sk, half=2.5, deg=1):
    """pos[t]: edge position per picture. returns time (pictures, offset c0 added) at which pos passes sk; local fit
    s->t
    """
    t = np.arange(len(pos), dtype=float)
    ok = np.isfinite(pos)
    if ok.sum() < 4:
        return np.nan
    p = pos.copy()
    # first upward crossing
    idx = [i for i in range(len(p) - 1) if ok[i] and ok[i + 1] and p[i] <= sk < p[i + 1]]
    if not idx:
        return np.nan
    i = idx[-1] if len(idx) == 1 else idx[0]
    tc = i + (sk - p[i]) / (p[i + 1] - p[i])
    if half <= 0.6:
        return tc + FIRST
    m = ok & (np.abs(t - tc) <= half)
    if m.sum() < deg + 2:
        return tc + FIRST
    # fit p(t)=polynomial around tc, solve for sk
    f = np.polyfit(t[m] - tc, p[m] - sk, deg)
    r = np.roots(f)
    r = r[np.isreal(r)].real
    if len(r) == 0:
        return tc + FIRST
    return tc + r[np.argmin(np.abs(r))] + FIRST


def shift_at(part, r, x, y):
    p = SHIFT[f"{part}|{r}"]
    u = (x - p[6]) / 200.0
    w = (y - p[7]) / 200.0
    return np.array([p[0] + p[2] * u + p[4] * w, p[1] + p[3] * u + p[5] * w])


def direction(C, s):
    s = int(round(s))
    d = C[min(s + 8, len(C) - 1)] - C[max(s - 8, 0)]
    return d / np.hypot(*d)


# name of the line, its place on the way in pixels, which measure of the car, part of the toy
LINES = [
    ("J1", 110, "Kc", "jump2"),
    ("J2", 200, "Kc", "jump2"),
    ("B0", 300, "Kc", "bend"),
    ("B1", 420, "Kc", "bend"),
    ("B2", 520, "Kc", "bend"),
    ("B3", 610, "Kc", "bend"),
    ("B4", 700, "Kc", "bend"),
    ("B5", 840, "Kr", "bend"),
    ("B6", 920, "Kr", "bend"),
    ("B7", 1030, "Kc", "bend"),
    ("G1", 1080, "Kc", "ramp"),
    ("G2", 1140, "Kc", "ramp"),
]
START = np.array([clock[int(round(t * 30))] for t in RUN_SECONDS])


def shift_along(part, r, C, s):
    x, y = C[int(round(s))]
    return float(shift_at(part, r, x, y) @ direction(C, s))


FRONT = {}
REAR = {}
LINE_SHIFT = {}
for n, s, k, part in LINES:
    FRONT[n] = np.full(34, np.nan)
    REAR[n] = np.full(34, np.nan)
    LINE_SHIFT[n] = np.zeros(34)
    for r in range(34):
        d = shift_along(part, r, WAY, s)
        LINE_SHIFT[n][r] = d
        FRONT[n][r] = passing_time(EDGES[f"{k}{r}"][:, 1], s + d, 1.6, 1) + START[r]
        REAR[n][r] = passing_time(EDGES[f"{k}{r}"][:, 0], s + d, 1.6, 1) + START[r]
ORDER = [b[0] for b in LINES]
MIDDLE = {k: (FRONT[k] + REAR[k]) / 2 for k in ORDER}
print("shift of the lines along the way in pixels: before the wax | after run 4")
for k in ORDER:
    print(k, "%.2f | %.2f" % (LINE_SHIFT[k][:11].mean(), LINE_SHIFT[k][15:33].mean()))
print("passing times in real pictures (1/120 s), line B0 = 0")
print("run " + " ".join(f"{k:>7s}" for k in ORDER))
for r in range(34):
    print(f"{r:3d} " + " ".join("%7.2f" % (MIDDLE[k][r] - MIDDLE["B0"][r]) for k in ORDER))

GROUPS = {"runs 1 to 4": np.arange(11, 15), "runs 5 to 12": np.arange(15, 23), "last ten": np.arange(23, 33)}
SECTIONS = {
    "flight before the bend, J1 to B0": ("J1", "B0"),
    "landing to end of the bend, B0 to B7": ("B0", "B7"),
    "end of the bend to jump edge, B7 to G2": ("B7", "G2"),
}
print("change against the 11 runs before the wax, +- one standard error")
for name, (a, b) in SECTIONS.items():
    x = MIDDLE[b] - MIDDLE[a]
    before = x[:11]
    line = "%-40s before %.2f pictures" % (name, before.mean())
    for g, runs in GROUPS.items():
        y = x[runs]
        error = np.hypot(y.std(ddof=1) / len(y) ** 0.5, before.std(ddof=1) / len(before) ** 0.5)
        line += " | %s %+.1f +- %.1f%%" % (g, 100 * (y.mean() / before.mean() - 1), 100 * error / before.mean())
    print(line)
