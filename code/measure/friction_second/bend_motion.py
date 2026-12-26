# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Smooth motion of every launch through the visible part of the upper bend.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/bend_motion.py

Input   work/route/track_<clip>.json, work/clips/takeoff.json
Output  a table of speeds along the bend. gather.py imports fit_bend_motion() and time_and_speed_at().
Time    about 2 seconds

How: 1 / speed is a cubic curve of the place, with its own numbers for each launch. At some places the outline of the
car misleads the tracking. This reading error depends only on the place, so it is found from all launches of a track
together and taken out.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.places import TIMES, places_of_launch

MIDDLE = 366.0
HALF_WIDTH = 134.0  # middle and half width of the used range


def fit_bend_motion(t, lo=232.0, hi=504.0, step=9.0, lam=0.03, skip=((274.0, 291.0),), lc=0.5, per=None, verbose=False):
    L = [k for k, r in TIMES.items() if (r["track"] == t if per is None else k[0] == per)]
    D = []
    for j, k in enumerate(L):
        b, _ = places_of_launch(*k)
        s = b[:, 1]
        q = (s > lo) & (s < hi) & (b[:, 0] > TIMES[k]["t246"] - 4) & (b[:, 0] < TIMES[k]["t358"] + 9) & (b[:, 3] > 0.12)
        for a, z in skip:
            q &= ~((s > a) & (s < z))
        D += [(j, f, x) for f, x in b[q][:, :2]]
    D = np.array(D)
    J = np.unique(D[:, 0]).astype(int)
    col = {j: n for n, j in enumerate(J)}
    nJ = len(J)
    kn = np.arange(lo - 2, hi + step, step)
    K = len(kn)
    W = np.ones(len(D))
    e = np.zeros(K)
    w0 = np.ones(len(D)) * 0.09
    nP = 4
    P = None
    for it in range(14):
        x = (D[:, 2] - np.interp(D[:, 2], kn, e) - MIDDLE) / HALF_WIDTH
        A = np.zeros((len(D) + K + 3 + nJ, nP * nJ + K))
        y = np.zeros(len(A))
        for n, (j, f, s) in enumerate(D):
            c = nP * col[int(j)]
            A[n, c : c + 4] = W[n] * np.array(
                [1, x[n] * HALF_WIDTH, x[n] ** 2 * HALF_WIDTH / 2, x[n] ** 3 * HALF_WIDTH / 3]
            )
            y[n] = W[n] * (f + 0 * 0)
            a = np.clip((s - kn[0]) / step, 0, K - 1.001)
            i = int(a)
            A[n, nP * nJ + i] -= W[n] * w0[n] * (1 - (a - i))
            A[n, nP * nJ + i + 1] -= W[n] * w0[n] * (a - i)
        # time = t0 + integral of w ds at the true place; correction de enters as -w de
        for i in range(K):
            A[len(D) + i, nP * nJ + i] = lam
            y[len(D) + i] = -lam * e[i]
        h = np.histogram(D[:, 2], bins=np.r_[kn - step / 2, kn[-1] + step / 2])[0] + 1e-3
        h = h / h.sum()
        z = (kn - MIDDLE) / HALF_WIDTH
        for m in range(3):
            A[len(D) + K + m, nP * nJ :] = 30 * h * z**m
            y[len(D) + K + m] = -30 * (h * z**m * e).sum()
        mc = 0.0 if it == 0 else np.median([p[3] / p[1] for p in P])
        for n in range(nJ):
            if it > 0:
                A[len(D) + K + 3 + n, nP * n + 3] = lc * 40
                A[len(D) + K + 3 + n, nP * n + 1] = -lc * 40 * mc
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        P = sol[: nP * nJ].reshape(nJ, nP)
        e = e + np.clip(sol[nP * nJ :], -4, 4)
        jj = np.array([col[int(j)] for j in D[:, 0]])
        w0 = P[jj, 1] + P[jj, 2] * x + P[jj, 3] * x**2
        res = (
            D[:, 1] - (P[jj, 0] + HALF_WIDTH * (P[jj, 1] * x + P[jj, 2] * x**2 / 2 + P[jj, 3] * x**3 / 3))
        ) / np.maximum(w0, 0.02)
        sg = 1.48 * np.median(np.abs(res))
        W = 1 / (w0 * 8) / np.sqrt(1 + (res / (2.5 * max(sg, 0.3))) ** 2)
    out = {L[j]: P[col[j]] for j in J}
    return out, (kn, e, h), D, res, sg, L


def time_and_speed_at(p, s):
    x = (np.asarray(s, float) - MIDDLE) / HALF_WIDTH
    return p[0] + HALF_WIDTH * (p[1] * x + p[2] * x**2 / 2 + p[3] * x**3 / 3), 0.12 / (p[1] + p[2] * x + p[3] * x**2)


if __name__ == "__main__":
    C = np.array([240, 250, 270, 290, 310, 330, 350, 370, 390, 410, 430, 450, 466, 480, 495.0])
    Z = {}
    for t in "AB":
        O, E, D, res, sg, L = fit_bend_motion(t)
        Z[t] = O
        print(t, "noise %.2f mm (all %.2f), %d places" % (sg, res.std(), len(D)))
        print("  reading error by place", " ".join("%d:%.1f" % (a, b) for a, b, h in zip(*E) if h > 0.004))
        for c in ("C1", "C2"):
            for b in "DE":
                V = np.array(
                    [time_and_speed_at(O[k], C)[1] for k in O if TIMES[k]["car"] == c and TIMES[k]["bat"] == b]
                )
                print(
                    "  ",
                    t,
                    c,
                    b,
                    " ".join("%.2f" % v for v in np.median(V, 0)),
                    " sd%",
                    " ".join("%.0f" % v for v in 100 * np.std(np.log(V), 0)[[0, 5, 12]]),
                )
    print("   s   ", " ".join("%4d" % c for c in C))
