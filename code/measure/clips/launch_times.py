# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Time at which the car passes the launch ramp, the top of the loop and jump 2, for all launches.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/launch_times.py

Input   work/clips/up_<clip>_<launch>.npz (launch_strips.py), st_<clip>_<launch>.npz (bend_strips.py), table.json
Output  work/clips/sections.json: tr, tl, tj = passing times at ramp, loop, jump 2 in real pictures (1/120 s);
        sr, sl, sj = pictures per mm; w1, w4, mi = times in the bend. compare_tracks.py uses it.
Time    about 4 seconds

How: on a short piece the car draws a straight line in a position-over-time picture. The best line is searched first,
then the middle of the car is measured at every place and a line is fitted through these points.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS, SCORES
from clips.loop_line import LOOP_ANGLES, loop_points

RAMP = np.load("photos/ramp.npy")
ramp_length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(RAMP, axis=0), axis=1))]
jump_places = np.arange(-45, 150, 2.0)
lp = loop_points(10)
loop_length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lp, axis=0), axis=1))]


def straight_trace(change, x, ref, t0s, sls, win=2.6, mn=5.0):
    """straight trace: best line first, then centre times spot by spot; returns time at ref, slope, scatter, spots,
    width
    """
    G = gaussian_filter1d(change, 0.6, axis=0)
    G = G / np.maximum(np.percentile(G, 99, axis=0), mn)
    best = (-1,)
    for sl in sls:
        f = t0s[:, None] + sl * (x - ref)[None]
        k = np.clip(f.astype(int), 0, len(change) - 2)
        fr = f - k
        j = np.arange(len(x))[None]
        v = (G[k, j] * (1 - fr) + G[k + 1, j] * fr).mean(1)
        i = int(v.argmax())
        best = max(best, (float(v[i]), float(t0s[i]), float(sl)))
    v, t0, sl = best
    P = []
    for _ in range(2):
        P = []
        for j in range(len(x)):
            c = t0 + sl * (x[j] - ref)
            lo, hi = int(np.floor(c - win)), int(np.ceil(c + win)) + 1
            if lo < 3 or hi > len(change) - 3:
                continue
            b = np.median(np.r_[change[lo - 3 : lo, j], change[hi : hi + 3, j]])
            w = np.maximum(change[lo:hi, j] - b, 0)
            m = np.sort(w)[-2:].mean()
            if m < mn:
                continue
            w = np.where(w < 0.2 * m, 0, w)
            P.append((x[j], (w * np.arange(lo, hi)).sum() / w.sum(), w.sum() / m))
        if len(P) < max(6, 0.25 * len(x)):
            return None
        Q = np.array(P)
        w = np.ones(len(Q))
        for _ in range(25):
            p = np.polyfit(Q[:, 0] - ref, Q[:, 1], 1, w=w)
            r = Q[:, 1] - np.polyval(p, Q[:, 0] - ref)
            g = max(1.4826 * np.median(np.abs(r)), 0.05)
            w = 1 / (1 + (r / (2 * g)) ** 2)
        t0, sl = p[1], p[0]
    return float(t0), float(sl), float(g), len(Q), float(np.median(Q[:, 2])), v


def change(v):
    v = v.astype(np.float32)
    return np.abs(v - np.median(v, 0)).max(2)


def times_of_one_launch(a):
    l, i = a
    q = np.load(f"clips/up_{l}_{i:02d}.npz")
    o = dict(clip=l, i=i)
    J = change(q["jump"])
    k = (jump_places >= 42) & (jump_places <= 92)
    r = straight_trace(J[:, k], jump_places[k], 60.0, np.arange(70, 115, 0.25), np.arange(0.030, 0.0521, 0.002))
    if r is None:
        return o
    o["tj"] = r[0]
    o["sj"] = r[1]
    o["gj"] = r[2]
    o["wj"] = r[4]
    L = change(q["loop"])
    k = (LOOP_ANGLES <= 95) & (LOOP_ANGLES >= 60)
    x = loop_length[k]
    ref = float(np.interp(-78, -LOOP_ANGLES, loop_length))
    r = straight_trace(
        L[:, k], x, ref, np.arange(o["tj"] - 27, o["tj"] - 15, 0.25), np.arange(0.034, 0.0701, 0.003), win=2.2
    )
    if r:
        o["tl"] = r[0]
        o["sl"] = r[1]
        o["gl"] = r[2]
        o["wl"] = r[4]
        o["nl"] = r[3]
    R = change(q["ramp"])
    r = straight_trace(
        R,
        ramp_length,
        65.0,
        np.arange(o["tj"] - 56, o["tj"] - 34, 0.25),
        np.arange(0.018, 0.0401, 0.002),
        win=2.0,
        mn=4.0,
    )
    if r:
        o["tr"] = r[0]
        o["sr"] = r[1]
        o["gr"] = r[2]
        o["wr"] = r[4]
        o["nr"] = r[3]
        o["vr"] = r[5]
    S = np.load(f"clips/st_{l}_{i:02d}.npz")
    s1 = S["S1"]
    k = (jump_places >= 42) & (jump_places <= 92)
    r = straight_trace(s1[:, k], jump_places[k], 60.0, np.arange(25, 75, 0.25), np.arange(0.030, 0.0521, 0.002))
    if r:
        o["tj2"] = r[0]
    return o


if __name__ == "__main__":
    T = {(r["clip"], r["i"]): r for r in json.load(open("clips/table.json"))}
    Ls = [(l, i) for l in LAUNCH_SECONDS for i in range(len(SCORES[l].replace(" ", "")))]
    with Pool(9) as p:
        R = p.map(times_of_one_launch, Ls, chunksize=2)
    for r in R:
        t = T[(r["clip"], r["i"])]
        r.update({k: t[k] for k in ("car", "track", "sc", "w1", "w4", "mi", "t245", "bat")})
    json.dump(R, open("clips/sections.json", "w"))
    f = lambda k: np.array([r.get(k, np.nan) for r in R], float)
    print(
        "found: ramp %d, loop %d, jump %d of %d | scatter of spots: ramp %.2f loop %.2f jump %.2f frames"
        % (
            np.isfinite(f("tr")).sum(),
            np.isfinite(f("tl")).sum(),
            np.isfinite(f("tj")).sum(),
            len(R),
            np.nanmedian(f("gr")),
            np.nanmedian(f("gl")),
            np.nanmedian(f("gj")),
        )
    )
