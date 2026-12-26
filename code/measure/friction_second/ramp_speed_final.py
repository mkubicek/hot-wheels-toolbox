# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Best speed on the green ramp for every launch. Makes the row "tracking along the route" in docs/RESULTS.md, 1.3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/ramp_speed_final.py

Input   work/route/launches.json with the launch speeds (launch_speed.py), and the inputs of ramp_speed.py
Output  adds vramp and evramp (its error) to launches.json; prints mean and scatter per group: A C1 0.74, A C2 0.83,
        B C1 0.87, B C2 0.94 m/s; and how the ramp speed follows the speed in jump 2
Time    about 2 seconds

How: six readings are averaged with weights from their noise. The noise values l and psi were read from the output of
ramp_speed.py.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.ramp_speed import L, all_readings


def best_ramp_speed():
    X = all_readings()
    G = np.array([d["track"] + d["car"] + d["bat"] for d in L])
    X[np.abs(X - np.nanmedian(X, 0)) > 0.45] = np.nan
    use = [0, 1, 2, 3, 4, 5]
    X = X[:, use]
    l = np.array([3.7, 3.0, 2.5, 3.4, 3.2, 3.2]) / 100
    psi = np.array([2.4, 2.7, 4.2, 2.7, 1.9, 1.0]) / 100
    Y = X.copy()
    gm = {}
    for g in set(G):
        Y[G == g] -= np.nanmedian(X[G == g], 0)
    # scale: nose edge is trusted most (place errors 0.5 mm), outline second; the other direct readings are put on
    # the same scale
    off = np.array([np.nanmedian(X[:, m] - X[:, 0]) for m in (0, 1, 2, 3)])
    sc = 0.3 * off[3]
    for g in set(G):
        D = np.array([np.nanmedian(X[G == g, m]) - off[m] for m in (0, 1, 2, 3)])
        gm[g] = float(
            (D * np.array([1 / 2.4, 1 / 2.7, 1 / 4.2, 1 / 2.7]) ** 2).sum()
            / (np.array([1 / 2.4, 1 / 2.7, 1 / 4.2, 1 / 2.7]) ** 2).sum()
            + sc
        )
    f = np.zeros(len(L))
    e = f.copy()
    for i in range(len(L)):
        y = Y[i]
        ok = np.isfinite(y) & (np.abs(y) < 0.30)
        w = l[ok] / psi[ok] ** 2
        s = (w * l[ok]).sum()
        f[i] = (w * y[ok]).sum() / s * 0.034
        e[i] = 0.034 / np.sqrt(s) if ok.any() else np.nan
        # a reading far from the others counts less
        r = (y - f[i] / 0.034 * l) / psi
        bad = ok & (np.abs(r) > 3.5)
        if bad.any() and (ok & ~bad).sum() >= 2:
            ok &= ~bad
            w = l[ok] / psi[ok] ** 2
            s = (w * l[ok]).sum()
            f[i] = (w * y[ok]).sum() / s * 0.034
            e[i] = 0.034 / np.sqrt(s)
    return np.exp(np.array([gm[g] for g in G]) + f), e, G, gm


if __name__ == "__main__":
    v, e, G, gm = best_ramp_speed()
    print(
        "error of one launch inside its group: median %.1f %% (%.1f..%.1f)"
        % (100 * np.median(e), 100 * e.min(), 100 * e.max())
    )
    vL = np.array([d["vL"] for d in L])
    vJ = np.array([d["vJ"] for d in L])
    for g in sorted(gm):
        q = G == g
        print(
            g,
            "n=%d" % q.sum(),
            "launch %.2f+-%.2f" % (np.nanmean(vL[q]), np.nanstd(vL[q], ddof=1)),
            "jump 2 %.2f+-%.2f" % (np.nanmean(vJ[q]), np.nanstd(vJ[q], ddof=1)),
            "ramp %.3f+-%.3f" % (v[q].mean(), v[q].std(ddof=1)),
            "ramp/jump %.3f+-%.3f" % (np.nanmean(v[q] / vJ[q]), np.nanstd(v[q] / vJ[q], ddof=1)),
        )
    y = np.log(v)
    x = np.log(vJ)
    ok = np.isfinite(x + y)
    A = np.c_[
        [
            (np.array([d["track"] for d in L]) == t) & (np.array([d["car"] for d in L]) == c)
            for t in "AB"
            for c in ("C1", "C2")
        ]
    ].T.astype(float)
    M = np.c_[A, x - np.log(3.3)][ok]
    b, *_ = np.linalg.lstsq(M, y[ok], rcond=None)
    r = y[ok] - M @ b
    s = r.std() * np.sqrt(ok.sum() / (ok.sum() - 5))
    C = np.linalg.inv(M.T @ M) * s**2
    print(
        "ln ramp = group + n ln(jump/3.3): at 3.3 m/s:",
        dict(zip(("AC1", "AC2", "BC1", "BC2"), np.exp(b[:4]).round(3))),
        "n %.2f+-%.2f" % (b[4], np.sqrt(C[4, 4])),
        "left-over scatter %.1f %%" % (100 * s),
    )
    for w in ("D", "E"):
        q = ok & (np.array([d["bat"] for d in L]) == w)
        M2 = np.c_[A, x - np.log(3.3)][q]
        b2, *_ = np.linalg.lstsq(M2, y[q], rcond=None)
        r2 = y[q] - M2 @ b2
        s2 = r2.std() * np.sqrt(q.sum() / (q.sum() - 5))
        print(
            "  inside pack",
            w,
            "n %.2f+-%.2f, scatter %.1f %%" % (b2[4], s2 * np.sqrt(np.linalg.inv(M2.T @ M2)[4, 4]), 100 * s2),
        )
    for d, a, b_ in zip(L, v, e):
        d["vramp"], d["evramp"] = float(a), float(a * b_)
    json.dump(L, open("route/launches.json", "w"))
