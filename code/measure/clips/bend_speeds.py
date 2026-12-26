# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""When nose and tail of the car pass each place of the upper bend, and the speed there.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/bend_speeds.py

Input   work/clips/st_<clip>_<launch>.npz (bend_strips.py), work/photos/path.npz
Output  work/clips/bend.json and a first table of speeds of A against B
Time    less than 30 seconds
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS, SCORES


def passing_times(x, lo, hi, frac=0.5, mn=22):
    """times when the car's front and rear pass one spot"""
    w = x[lo:hi]
    m = w.max()
    if m < mn:
        return None
    k = int(w.argmax())
    th = frac * min(m, np.percentile(w, 99))
    i = k
    while i > 0 and w[i - 1] > th:
        i -= 1
    j = k
    while j < len(w) - 1 and w[j + 1] > th:
        j += 1
    if i == 0 or j == len(w) - 1:
        return None
    return lo + i - (w[i] - th) / max(w[i] - w[i - 1], 1e-6), lo + j + (w[j] - th) / max(w[j] - w[j + 1], 1e-6)


def fit_track(S, pos, use, lo, hi, sign=1, deg=1, vr=(300, 6000)):
    """robust track of mid-time against place; returns fit, points"""
    T = []
    for j in use:
        c = passing_times(S[:, j], lo, hi)
        if c and 0.5 < c[1] - c[0] < 16:
            T.append((pos[j], (c[0] + c[1]) / 2, c[1] - c[0]))
    if len(T) < 8:
        return None
    T = np.array(T)
    best = None
    rng = np.random.default_rng(0)
    for _ in range(300):
        i = rng.choice(len(T), 2, replace=False)
        dx = T[i[1], 0] - T[i[0], 0]
        if abs(dx) < 20:
            continue
        sl = (T[i[1], 1] - T[i[0], 1]) / dx
        if not 120 / vr[1] < sl * sign < 120 / vr[0]:
            continue
        e = np.abs(T[:, 1] - T[i[0], 1] - sl * (T[:, 0] - T[i[0], 0]))
        m = (e < (1.2 if deg == 1 else 4)).sum()
        best = (m, i, sl) if best is None or m > best[0] else best
    if best is None:
        return None
    _, i, sl = best
    e = np.abs(T[:, 1] - T[i[0], 1] - sl * (T[:, 0] - T[i[0], 0]))
    k = e < (1.2 if deg == 1 else 5)
    c0 = T[k, 0].mean()
    w = np.ones(k.sum())
    for _ in range(20):
        p = np.polyfit((T[k, 0] - c0) / 100, T[k, 1], deg, w=w)
        r = T[k, 1] - np.polyval(p, (T[k, 0] - c0) / 100)
        g = max(1.4826 * np.median(np.abs(r)), 0.05)
        w = 1 / (1 + (r / (2 * g)) ** 2)
    return p, c0, T[k], g


if __name__ == "__main__":
    z = np.load("photos/path.npz")
    th = z["th"]
    s = z["s"]
    out = []
    for l in LAUNCH_SECONDS:
        nC1 = len(LAUNCH_SECONDS[l].split("|")[0].split())
        sc = SCORES[l].replace(" ", "")
        for i in range(len(sc)):
            q = np.load(f"clips/st_{l}_{i:02d}.npz")
            S2 = q["S2"]
            vis = np.where(((th >= 238) & (th <= 279)) | ((th >= 292) & (th <= 301)) | ((th >= 315) & (th <= 364)))[0]
            b = fit_track(S2, s, vis, 52, 125, 1, 3, (350, 4000))
            r = dict(clip=l, i=i, car="C1" if i < nC1 else "C2", score=sc[i])
            if b:
                p, c0, T, g = b
                f = lambda a: np.interp(a, th, s)
                d = np.polyder(p)
                v = lambda a: 120 / (np.polyval(d, (f(a) - c0) / 100) / 100) / 1000
                tm = lambda a: np.polyval(p, (f(a) - c0) / 100)
                r.update(
                    v240=v(242),
                    v300=v(300),
                    v360=v(360),
                    t240=tm(242),
                    t360=tm(360),
                    n=len(T),
                    g=g,
                    mean1=(f(300) - f(240)) / (tm(300) - tm(240)) * 0.12,
                    mean2=(f(360) - f(300)) / (tm(360) - tm(300)) * 0.12,
                    L240=float(np.median(T[(T[:, 0] < f(270))][:, 2])) if (T[:, 0] < f(270)).sum() > 3 else np.nan,
                    L355=float(np.median(T[(T[:, 0] > f(350))][:, 2])) if (T[:, 0] > f(350)).sum() > 3 else np.nan,
                )
                u = q["u1"]
                a = fit_track(q["S1"], u, np.where((u > 0) & (u < 120))[0], 20, int(r["t240"]) - 3, 1, 1, (700, 5000))
                if a:
                    r.update(vin=1.2 / a[0][0] * 10, nin=len(a[2]), tin=a[0][1] - a[1] / 100 * a[0][0])
                u = q["u3"]
                a = fit_track(
                    q["S3"], u, np.where((u > -20) & (u < 120))[0], int(r["t360"]) + 3, 150, 1, 1, (300, 4000)
                )
                if a:
                    r.update(vout=1.2 / a[0][0] * 10, nout=len(a[2]))
            out.append(r)
    json.dump(out, open("clips/bend.json", "w"))
    ok = [r for r in out if "v240" in r]
    print(
        len(ok),
        "of",
        len(out),
        "traced; typical scatter of single points %.2f frames; with jump before %d, jump after %d"
        % (np.median([r["g"] for r in ok]), sum("vin" in r for r in ok), sum("vout" in r for r in ok)),
    )
    f = lambda k, c, t: np.array(
        [
            r[k] * (10 if k in ("vin", "vout") and 0 else 1)
            for r in ok
            if r["car"] == c and r["clip"][0] == t and k in r and np.isfinite(r[k])
        ]
    )
    print("\nspeed in m/s: median +- standard error (number of launches)")
    for c in ("C1", "C2"):
        for k, nm in (
            ("vin", "jump before the bend"),
            ("mean1", "bend 240-300 deg"),
            ("mean2", "bend 300-360 deg"),
            ("v240", "at 242 deg"),
            ("v300", "at 300 deg"),
            ("v360", "at 360 deg"),
            ("vout", "jump after the bend"),
        ):
            a, b = f(k, c, "A"), f(k, c, "B")
            se = lambda x: 1.25 * np.std(x) / len(x) ** 0.5 if len(x) else np.nan
            m = lambda x: np.median(x) if len(x) else np.nan
            ra = m(a) / m(b)
            er = ra * np.hypot(se(a) / m(a), se(b) / m(b))
            print(
                f"  {c} {nm:22s} A {m(a):.3f}+-{se(a):.3f} ({len(a)})   B {m(b):.3f}+-{se(b):.3f} ({len(b)})   A/B "
                f"{100 * ra:.1f}% +-{100 * er:.1f}"
            )
