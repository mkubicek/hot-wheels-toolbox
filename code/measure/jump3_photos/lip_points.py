# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Exact place of the ramp edge and the landing edge at five places across the road, from outlines and front views.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/lip_points.py <A.pkl>:<B.pkl> [...] > lips_all.txt

The output has to be written to work/jump3_photos/lips_all.txt, the next steps read it there. All pairs of runs are in
README.md of this folder.

Input   the files of lip_outlines.py
Output  place and height of both edges with errors, the gap and the drop, for every pair of runs
Time    some seconds, on a busy machine up to 1 minute

A photo that looks along the road sees the rounded edge as an outline: its line of sight just touches the plastic. A
photo from the front sees the step a little further round the edge. This offset is fitted too, the same for both tracks.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


FOLDER = "jump3_photos/"


def first_step(pf, res, o, first=True, rel=0.4, mn=6.0, lim=12):
    st = o[1] - o[0]
    sig = max(0.8 / res, 1.5 * st) / st
    g = gaussian_filter1d(pf, sig, axis=0, order=1)
    d = np.sqrt((g**2).sum(1)) * sig * 2.5
    j = np.where((d[1:-1] >= d[:-2]) & (d[1:-1] > d[2:]))[0] + 1
    j = j[(j > lim) & (j < len(o) - lim)]
    j = j[(d[j] > max(rel * d[lim:-lim].max(), mn))]
    if not len(j):
        return np.nan, 0
    j = j[0] if first else j[-1]
    y0, y1, y2 = d[j - 1 : j + 2]
    return o[j] + st * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9), d[j]


def offsets_by_photo(q, lo, hi, nb, hw, first=True, ids=None):
    """rows: photo id, angle, res, N (unit normal in d,h), rho at every n bin"""
    P0, P1 = q["P0"], q["P1"]
    out = []
    for r in q["R"]:
        if ids is not None and r["id"] not in ids:
            continue
        NP = len(r["ok"])
        n = P0[2] + (np.arange(NP) + 0.5) / NP * (P1[2] - P0[2])
        o = np.linspace(-4, 4, r["pf"].shape[1])
        rho = np.full(len(nb), np.nan)
        nv = np.full((len(nb), 2), np.nan)
        phs = np.full(len(nb), np.nan)
        for b, n0 in enumerate(nb):
            k = (np.abs(n - n0) < hw) & r["ok"]
            if k.sum() < 3:
                continue
            v = r["dir"][k].mean(0)
            ph = np.degrees(np.arctan2(v[1], v[0]))
            if not lo <= ph <= hi:
                continue
            a = r["a"][k].mean(0)[:2]  # offset per mm movement in d and h
            s, _ = first_step(r["pf"][k].astype(float).mean(0), r["res"], o, first)
            x0 = P0 + (n0 - P0[2]) / (P1[2] - P0[2]) * (P1 - P0)
            if np.isfinite(s):
                rho[b] = s + a @ x0[:2]
                nv[b] = a
                phs[b] = ph
        if np.isfinite(rho).any():
            out.append((r["id"], r["res"], phs, nv, rho))
    return out


def rows_of_run(fn, key, nb, sil, frt, hw=2.6, wide=True):
    q = pickle.load(open(FOLDER + fn, "rb"))[key]
    T = offsets_by_photo(q, min(sil[0], frt[0]), max(sil[1], frt[1]), nb, hw, True)
    o = []
    for id, res, ph, nv, rho in T:
        if wide and res > 8.5:
            continue
        for i in range(len(nb)):
            if np.isfinite(rho[i]):
                f = 0 if sil[0] <= ph[i] <= sil[1] else 1 if frt[0] <= ph[i] <= frt[1] else -1
                o.append((i, f, ph[i], nv[i][0], nv[i][1], rho[i], res, id))
    return [r for r in o if r[1] >= 0]


def fit_edges(DA, DB, nb, mid, clip=0.35, useB=True, noise=0.12, qf=0.3):
    m = len(nb)
    R = [(0,) + r for r in DA] + ([(1,) + r for r in DB] if useB else [])
    M = np.zeros((len(R), 4 * m + 2))
    y = np.zeros(len(R))
    s = np.zeros(len(R))
    for k, (t, i, f, ph, a, b, rho, res, id) in enumerate(R):
        M[k, 2 * m * t + 2 * i] = a
        M[k, 2 * m * t + 2 * i + 1] = b
        y[k] = rho
        s[k] = np.hypot(noise, 0.2 / res) if f == 0 else np.hypot(qf, 0.2 / res)
        if f:
            M[k, 4 * m] = 1
            M[k, 4 * m + 1] = (ph - mid) / 30.0
    P = np.diag(np.r_[np.full(4 * m, 1e-8), 1 / 1.0**2, 1 / 0.5**2])
    w = 1 / s
    W = w.copy()
    # start from the medians, long tails cut
    for it in range(80):
        A = M * W[:, None]
        x = np.linalg.solve(A.T @ A + P, A.T @ (y * W))
        e = y - M @ x
        c = max(clip * (3 - 2 * min(it / 40, 1)), 0.05)
        W = w / (1 + (e / (3 * np.maximum(s, c / 3))) ** 2)
    C = np.linalg.inv(A.T @ A + P)
    C *= max(np.sum((W * e) ** 2) / max(np.sum((W / w) ** 2) - len(x), 1), 0.3)
    return x, np.sqrt(np.diag(C)), e, R, W / w


if __name__ == "__main__":
    nb = np.array([-12.0, -6.0, 0.0, 6.0, 12.0])
    m = len(nb)
    for a, b in [s.split(":") for s in sys.argv[1:]]:
        out = {}
        for key, sil, frt, mid in (("g", (95, 172), (17, 75), 40.0), ("b", (8, 88), (100, 165), 130.0)):
            x, sx, e, R, w = fit_edges(
                rows_of_run(a, "A" + key, nb, sil, frt), rows_of_run(b, "B" + key, nb, sil, frt), nb, mid
            )
            f = np.array([r[2] for r in R])
            t = np.array([r[0] for r in R])
            g = w > 0.4
            out[key] = (x, sx)
            print(
                f"{a} {b} {key}: front offset {x[-2]:+.2f}+-{sx[-2]:.2f}, change per 30 deg {x[-1]:+.2f}; scatter "
                f"outline A {np.median(abs(e[(f == 0) & (t == 0) & g])):.2f} B "
                f"{np.median(abs(e[(f == 0) & (t == 1) & g])):.2f}, front A "
                f"{np.median(abs(e[(f == 1) & (t == 0) & g])):.2f} B "
                f"{np.median(abs(e[(f == 1) & (t == 1) & g])):.2f}; photos front A "
                f"{len(set(r[-1] for r in R if r[0] == 0 and r[2] == 1))} B "
                f"{len(set(r[-1] for r in R if r[0] == 1 and r[2] == 1))}"
            )
        for t, n in enumerate("AB"):
            for i in range(m):
                g, sg = [out["g"][k][2 * m * t + 2 * i : 2 * m * t + 2 * i + 2] for k in (0, 1)]
                b_, sb = [out["b"][k][2 * m * t + 2 * i : 2 * m * t + 2 * i + 2] for k in (0, 1)]
                print(
                    f"  {n} n{nb[i]:+4.0f} green d {g[0]:6.2f}+-{sg[0]:.2f} h {g[1]:.2f}+-{sg[1]:.2f} | blue d "
                    f"{b_[0]:.2f}+-{sb[0]:.2f} h {b_[1]:.2f}+-{sb[1]:.2f} | gap {b_[0] - g[0]:.2f} drop "
                    f"{g[1] - b_[1]:.2f}"
                )
