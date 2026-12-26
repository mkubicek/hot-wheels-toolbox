# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Passing times of nose and tail for every launch: upper bend, green ramp, jump 3, lower road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/read_times.py

These times are the base of docs/RESULTS.md, chapters 1.2, 1.3 (first row, and the times for the last 24 cm) and 2.1.

Input   work/clips/on_<clip>_<launch>.npz (long_strips.py), sections.json (launch_times.py), work/photos/path.npz
Output  work/clips/takeoff.json, one entry per launch, times in real pictures of 1/120 s:
          ofr, ore    nose and tail at places on the green ramp       bfr, bre    the same in the upper bend
          rfr, rre    the same on the lower road                      t358        middle of the car at 358 degrees,
          tn, tt      nose and tail at the edge of jump 3                         the end of the upper bend
          pass        time to pass one spot on the green ramp         sn, st      pictures per mm on the green ramp
Time    about 1 second
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.bend_strips import driving_lines
from clips.launch_list import LAUNCH_SECONDS, SCORES

(u1, P1), (s2, P2), (u3, P3) = driving_lines()
RAMP_PLACES = u3[u3 <= 64]
z = np.load("photos/path.npz")
th = z["th"]
ROAD_PLACES = np.arange(0, 181, 2.0)
med = np.nanmedian


def passing_times(p, thr, k0, k1):
    """first rise and last fall through thr between k0 and k1 (sub-frame); gaps of up to 4 pictures are allowed"""
    q = p[k0:k1]
    on = q > thr
    if on.sum() < 2:
        return None
    # longest stretch, gaps of up to 4 pictures joined
    d = np.diff(np.r_[0, on.astype(int), 0])
    a, b = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    A, B = [a[0]], [b[0]]
    for i, j in zip(a[1:], b[1:]):
        if i - B[-1] <= 5:
            B[-1] = j
        else:
            A.append(i)
            B.append(j)
    n = int(np.argmax([j - i for i, j in zip(A, B)]))
    i, j = A[n], B[n]
    if i == 0 or j >= len(q) - 1:
        return (np.nan if i == 0 else i - (q[i] - thr) / max(q[i] - q[i - 1], 1e-6) + k0), (
            np.nan if j >= len(q) - 1 else j + (q[j] - thr) / max(q[j] - q[j + 1], 1e-6) + k0
        )
    return i - (q[i] - thr) / max(q[i] - q[i - 1], 1e-6) + k0, j + (q[j] - thr) / max(q[j] - q[j + 1], 1e-6) + k0


def times_of_one_launch(a):
    l, i = a
    Q = np.load(f"clips/on_{l}_{i:02d}.npz")
    o = Q["out"][:, 1].astype(np.float32)
    r = Q["road"][:, 1].astype(np.float32)
    b = Q["bend"][:, 1].astype(np.float32)
    ou = o[:, 2:9].mean(1)
    lev = np.percentile(ou[95:150][:, (RAMP_PLACES >= -28) & (RAMP_PLACES <= 10)], 97)
    res = dict(clip=l, i=i, lev=float(lev))
    thr = 0.33 * lev
    T = np.array([passing_times(ou[:, j], thr, 88, 190) or (np.nan, np.nan) for j in range(len(RAMP_PLACES))])
    res["ofr"], res["ore"] = T[:, 0].tolist(), T[:, 1].tolist()
    ro = r[:, 4:].mean(1)
    T = np.array([passing_times(ro[:, j], thr * 0.8, 88, 200) or (np.nan, np.nan) for j in range(len(ROAD_PLACES))])
    res["rfr"], res["rre"] = T[:, 0].tolist(), T[:, 1].tolist()
    be = b[:, 4:9].mean(1)
    T = np.full((len(th), 2), np.nan)
    for j in np.where((th >= 238) & (th <= 280) | (th >= 316) & (th <= 366))[0]:
        lv = np.percentile(be[60:125, j], 97)
        c = passing_times(be[:, j], 0.45 * lv, 62, 130) if lv > 25 else None
        if c:
            T[j] = c
    res["bfr"], res["bre"] = T[:, 0].tolist(), T[:, 1].tolist()
    return res


if __name__ == "__main__":
    L = [(l, i) for l in LAUNCH_SECONDS for i in range(len(SCORES[l].replace(" ", "")))]
    with Pool(9) as p:
        R = p.map(times_of_one_launch, L, chunksize=2)
    S = {(r["clip"], r["i"]): r for r in json.load(open("clips/sections.json"))}
    for r in R:
        s = S[(r["clip"], r["i"])]
        r.update({k: s.get(k) for k in ("car", "track", "sc", "bat", "mi", "w1", "w4")})
    json.dump(R, open("clips/takeoff.json", "w"))

    def fit_line(u, t, lo, hi):
        k = (u >= lo) & (u <= hi) & np.isfinite(t)
        if k.sum() < 6:
            return np.nan, np.nan
        x, y = u[k], t[k]
        w = np.ones(len(x))
        for _ in range(20):
            p = np.polyfit(x, y, 1, w=w)
            e = y - np.polyval(p, x)
            g = max(1.4826 * np.median(np.abs(e)), 0.08)
            w = 1 / (1 + (e / (2 * g)) ** 2)
        return p[0], p[1]

    for r in R:
        f, e = np.array(r["ofr"], float), np.array(r["ore"], float)
        a, b = fit_line(RAMP_PLACES, f, -30, 10)
        r["sn"], r["tn"] = a, b
        a, b = fit_line(RAMP_PLACES, e, -30, 10)
        r["st"], r["tt"] = a, b
        k = (RAMP_PLACES >= -28) & (RAMP_PLACES <= -4)
        r["pass"] = float(med((e - f)[k]))
        bf, bb = np.array(r["bfr"], float), np.array(r["bre"], float)
        g = (th >= 354) & (th <= 362)
        r["t358"] = float(med(((bf + bb) / 2)[g]))
        r["p358"] = float(med((bb - bf)[g]))
        g = (th >= 242) & (th <= 250)
        r["t246"] = float(med(((bf + bb) / 2)[g]))
        rf = np.array(r["rfr"], float)
        r["n20"], r["n60"], r["n80"] = [
            float(med(rf[(ROAD_PLACES >= c - 4) & (ROAD_PLACES <= c + 4)])) for c in (20, 60, 80)
        ]
    json.dump(R, open("clips/takeoff.json", "w"))
    F = lambda k: np.array([r[k] if r[k] is not None else np.nan for r in R], float)
    print(
        "found: take-off nose %d tail %d, bend 358 %d"
        % (np.isfinite(F("sn")).sum(), np.isfinite(F("st")).sum(), np.isfinite(F("t358")).sum())
    )
    print("median mm per frame on the green piece (nose, tail), m/s, passing time")
    for c in ("C1", "C2"):
        for t in "AB":
            k = [r for r in R if r["track"] == t and r["car"] == c]
            q = lambda n: med([r[n] if r[n] is not None else np.nan for r in k])
            print(
                c,
                t,
                len(k),
                "nose %.3f m/s tail %.3f m/s" % (0.12 / q("sn"), 0.12 / q("st")),
                "pass %.2f" % q("pass"),
                "| 246->358 %.2f" % med([r["t358"] - r["t246"] for r in k]),
                "358-> nose at take-off %.2f" % med([r["tn"] - r["t358"] for r in k]),
                "take-off -> nose 60 mm on the road %.2f" % med([r["n60"] - r["tn"] for r in k]),
            )
