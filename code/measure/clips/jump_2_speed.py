# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed in jump 2, measured from nose and tail together.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/jump_2_speed.py

Input   work/clips/ns_<clip>_<launch>.npz (jump_2_strips.py)
Output  work/clips/nose.json and a table: about 3.0 to 3.3 m/s
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.jump_2_strips import HEIGHTS_JUMP, PLACES
from clips.launch_list import LAUNCH_SECONDS, SCORES

med = np.median
std_err = lambda x: 1.25 * 1.4826 * med(np.abs(x - med(x))) / len(x) ** 0.5


def tail_and_nose(p, x, thr, lo, hi):
    """outer ends of the largest stretch above thr; nan where it runs into lo/hi"""
    k = (p > thr) & (x >= lo) & (x <= hi)
    d = np.diff(np.r_[0, k.astype(int), 0])
    a, b = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    if len(a) == 0:
        return np.nan, np.nan, 0
    # join stretches less than 14 mm apart
    A, B = [a[0]], [b[0]]
    for i, j in zip(a[1:], b[1:]):
        if x[i] - x[B[-1]] < 14:
            B[-1] = j
        else:
            A.append(i)
            B.append(j)
    w = [b_ - a_ for a_, b_ in zip(A, B)]
    q = int(np.argmax(w))
    i, j = A[q], B[q]
    t = x[i] - (p[i] - thr) / max(p[i] - p[i - 1], 1e-6) * (x[1] - x[0]) if x[i] > lo + 0.5 and i > 0 else np.nan
    n = (
        x[j] + (p[j] - thr) / max(p[j] - p[j + 1], 1e-6) * (x[1] - x[0])
        if x[j] < hi - 0.5 and j < len(x) - 1
        else np.nan
    )
    return t, n, x[j] - x[i]


def common_speed(tt, y, g):
    """one speed for nose and tail together (g: 0 nose, 1 tail)"""
    X = np.c_[tt - tt.mean(), g == 0, g == 1].astype(float)
    X = X[:, [True, (g == 0).any(), (g == 1).any()]]
    w = np.ones(len(y))
    for _ in range(25):
        s = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        r = y - X @ s
        sg = max(1.4826 * med(np.abs(r)), 0.6)
        w = 1 / (1 + (r / (2 * sg)) ** 2)
    return s, sg, r


def speed_of_one_launch(l, i):
    S = np.load(f"clips/ns_{l}_{i:02d}.npz")["air"].astype(float)
    h = (HEIGHTS_JUMP >= -6) & (HEIGHTS_JUMP <= 12)
    p = S[:, h].mean(1)
    e = p[:, (PLACES > 10) & (PLACES < 90)].mean(1)
    k0 = int(e[30:75].argmax()) + 30
    lev = np.percentile(p[k0][(PLACES > 20) & (PLACES < 80)], 60)
    thr = 0.5 * lev
    N, T, Hh = [], [], []
    for k in range(k0 - 5, k0 + 6):
        t, n, w = tail_and_nose(p[k], PLACES, thr, -42, 132)
        if np.isfinite(n) and 4 < n < 92 and w > 12:
            N.append((k, n))
        if np.isfinite(t) and 2 < t < 92 and w > 12:
            T.append((k, t))
        if w > 50 and np.isfinite(t) and np.isfinite(n) and t > -5 and n < 128:
            q = S[k][:, (PLACES >= t + 8) & (PLACES <= n - 8)]
            hc = (q * HEIGHTS_JUMP[:, None]).sum(0) / q.sum(0)
            uu = PLACES[(PLACES >= t + 8) & (PLACES <= n - 8)]
            c = np.polyfit(uu - uu.mean(), hc, 1)
            Hh.append(((t + n) / 2, hc.mean(), np.degrees(np.arctan(c[0])), n - t))
    N, T = np.array(N).reshape(-1, 2), np.array(T).reshape(-1, 2)
    if len(N) + len(T) < 5:
        return None
    tt = np.r_[N[:, 0], T[:, 0]]
    y = np.r_[N[:, 1], T[:, 1]]
    g = np.r_[np.zeros(len(N)), np.ones(len(T))]
    s, sg, r = common_speed(tt, y, g)
    o = dict(v=s[0] * 0.12, sg=float(sg), nn=len(N), nt=len(T))
    if len(N) >= 3:
        o["vn"] = float(np.polyfit(N[:, 0], N[:, 1], 1)[0] * 0.12)
    if len(T) >= 3:
        o["vt"] = float(np.polyfit(T[:, 0], T[:, 1], 1)[0] * 0.12)
    o["tn0"] = float(tt.mean() - (s[1] - 60) / s[0]) if len(N) else np.nan  # time when the nose is 60 mm past the edge
    if Hh:
        Hh = np.array(Hh)
        o.update(hc=float(med(Hh[:, 1])), uc=float(med(Hh[:, 0])), pitch=float(med(Hh[:, 2])), L=float(med(Hh[:, 3])))
    return o


if __name__ == "__main__":
    R = []
    for l in LAUNCH_SECONDS:
        n1 = len(LAUNCH_SECONDS[l].split("|")[0].split())
        for i, sc in enumerate(SCORES[l].replace(" ", "")):
            o = speed_of_one_launch(l, i)
            if o:
                o.update(clip=l, i=i, car="C1" if i < n1 else "C2", score=sc)
                R.append(o)
    json.dump(R, open("clips/nose.json", "w"))
    print(
        len(R),
        "launches measured; nose/tail points per launch",
        med([r["nn"] + r["nt"] for r in R]),
        "scatter %.1f mm" % med([r["sg"] for r in R]),
    )
    for k, nm, d in (
        ("v", "speed in the jump, m/s", 3),
        ("vn", "  from the nose only", 3),
        ("vt", "  from the tail only", 3),
        ("L", "car length incl. blur, mm", 1),
        ("hc", "height against assumed path, mm", 1),
        ("pitch", "tilt in the air, deg", 1),
    ):
        for c in ("C1", "C2"):
            v = {
                t: np.array([r[k] for r in R if r["clip"][0] == t and r["car"] == c and k in r and np.isfinite(r[k])])
                for t in "AB"
            }
            a, b = v["A"], v["B"]
            ma, mb = med(a), med(b)
            print(
                f"  {nm:34s} {c}  A {ma:.{d}f}+-{std_err(a):.{d}f} ({len(a)})  B {mb:.{d}f}+-{std_err(b):.{d}f} "
                f"({len(b)})  A-B {ma - mb:+.{d}f}+-{np.hypot(std_err(a), std_err(b)):.{d}f}   A/B "
                f"{100 * ma / mb:.1f}%+-{abs(100 * ma / mb) * np.hypot(std_err(a) / ma, std_err(b) / mb):.1f}"
            )
    for l in LAUNCH_SECONDS:
        print(
            l, {c: round(float(med([r["v"] for r in R if r["clip"] == l and r["car"] == c])), 3) for c in ("C1", "C2")}
        )
