# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed on the green ramp from the places of the nose.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/nose_speed.py

Input   work/route/nose_ramp.json (nose_on_ramp.py), work/clips/takeoff.json
Output  tables for five choices of the used piece of the ramp. gather.py and ramp_speed.py import fit_nose_speed().
Time    about 1 second

How: every launch moves evenly over the ramp. The reading error depends only on the place and is shared by all launches
of a track.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction_second.places import TIMES

W = json.load(open("route/nose_ramp.json"))


def fit_nose_speed(lo=-30.0, hi=5.0, step=5.0, lam=0.02, per="track", plmin=45, src=None):
    kn = np.arange(lo - 2.5, hi + 2.6, step)
    out = {}
    E = {}
    for t in ("A", "B") if per == "track" else list(LAUNCH_SECONDS):
        L = [k for k, r in TIMES.items() if (r["track"] if per == "track" else k[0]) == t]
        D = []
        for j, k in enumerate(L):
            w = [a for a in W[k[0]][str(k[1])] if lo < a[1] < hi and a[2] > plmin and a[0] < TIMES[k]["tn"] + 7]
            if len(w) >= 3:
                D += [(j, a[0], a[1]) for a in w]
        D = np.array(D)
        J = np.unique(D[:, 0]).astype(int)
        col = {j: n for n, j in enumerate(J)}
        nJ = len(J)
        K = len(kn)
        cen = {j: np.mean(D[D[:, 0] == j, 1]) for j in J}
        w_ = np.ones(len(D))
        for it in range(8):
            A = np.zeros((len(D) + K + 2, 2 * nJ + K))
            y = np.zeros(len(D) + K + 2)
            for n, (j, f, s) in enumerate(D):
                w = w_[n]
                c = col[int(j)]
                A[n, 2 * c] = w
                A[n, 2 * c + 1] = w * (f - cen[int(j)])
                y[n] = w * s
                a = np.clip((s - kn[0]) / step, 0, K - 1.001)
                i = int(a)
                A[n, 2 * nJ + i] += w * (1 - (a - i))
                A[n, 2 * nJ + i + 1] += w * (a - i)
            for i in range(K):
                A[len(D) + i, 2 * nJ + i] = lam * 5
            h = np.histogram(D[:, 2], bins=np.r_[kn - step / 2, kn[-1] + step / 2])[0] + 1e-3
            A[-2, 2 * nJ :] = 100 * h / h.sum()
            mk = (h * kn).sum() / h.sum()
            A[-1, 2 * nJ :] = 10 * h / h.sum() * (kn - mk)
            x = np.linalg.lstsq(A, y, rcond=None)[0]
            res = (y - A @ x)[: len(D)] / np.maximum(w_, 1e-3)
            sg = 1.48 * np.median(np.abs(res))
            w_ = 1 / np.sqrt(1 + (res / (2.5 * sg)) ** 2)
        E[t] = (kn, x[2 * nJ :], sg, res.std())
        for j in J:
            q = D[:, 0] == j
            v = x[2 * col[j] + 1]
            out[L[j]] = (
                v * 0.12,
                0.12 * max(sg, 0.4) / np.sqrt(((D[q, 1] - cen[j]) ** 2).sum()),
                cen[j] + (0 - x[2 * col[j]]) / v,
                int(q.sum()),
            )
    return out, E


def print_groups(V):
    for t in "AB":
        for c in ("C1", "C2"):
            for b in "DE":
                g = [V[k][0] for k in V if (TIMES[k]["track"], TIMES[k]["car"], TIMES[k]["bat"]) == (t, c, b)]
                print("   ", t, c, b, "%.3f +- %.3f (n=%d)" % (np.mean(g), np.std(g, ddof=1), len(g)), end=";")
    print()


if __name__ == "__main__":
    for lo, hi in ((-30, 5), (-30, 0), (-33, 8), (-26, 8), (-22, 8)):
        V, E = fit_nose_speed(lo, hi)
        print("range", lo, hi)
        for t in E:
            print(
                "  ",
                t,
                "reading error by place",
                " ".join("%d:%.1f" % (a, b) for a, b in zip(E[t][0], E[t][1])),
                "noise %.2f / %.2f mm" % E[t][2:],
            )
        X = np.array(
            [
                (
                    V[k][0],
                    TIMES[k]["pass"],
                    1 / TIMES[k]["sn"] * 0.12,
                    1 / TIMES[k]["st"] * 0.12,
                    V[k][1],
                    TIMES[k]["track"] == "A",
                    TIMES[k]["car"] == "C2",
                )
                for k in V
                if V[k][0] > 0.3
            ]
        )
        q = np.isfinite(X).all(1)
        X = X[q]
        e = X[:, 0] * X[:, 1] / 0.12
        print(
            "   n",
            len(X),
            "v x pass (mm): median %.1f, A %.1f, B %.1f, C1 %.1f, C2 %.1f; scatter %.1f %%; claimed error of v %.1f %%"
            % (
                np.median(e),
                np.median(e[X[:, 5] == 1]),
                np.median(e[X[:, 5] == 0]),
                np.median(e[X[:, 6] == 0]),
                np.median(e[X[:, 6] == 1]),
                100 * 1.48 * np.median(np.abs(np.log(e / np.median(e)))),
                100 * np.median(X[:, 4] / X[:, 0]),
            ),
        )
        print_groups(V)
