# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed on the green ramp from the tracked outline of the car, as a second reading beside the nose.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/outline_speed.py

Input   work/route/track_<clip>.json, work/clips/takeoff.json
Output  tables for three choices of the used piece. ramp_speed.py imports fit_outline_speed().
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction_second.places import TIMES, places_of_launch


def fit_outline_speed(lo=633.0, hi=675.0, step=6.0, lam=0.02, per="track", acc=0.0):
    kn = np.arange(lo - 3, hi + 3.1, step)
    out = {}
    E = {}
    for t in ("A", "B") if per == "track" else list(LAUNCH_SECONDS):
        L = [k for k, r in TIMES.items() if (r["track"] if per == "track" else k[0]) == t]
        D = []
        for j, k in enumerate(L):
            b, m = places_of_launch(*k)
            q = (m[:, 1] > lo) & (m[:, 1] < hi)
            if q.sum() < 3:
                continue
            D += [(j, f, s) for f, s in m[q][:, :2]]
        D = np.array(D)
        J = np.unique(D[:, 0]).astype(int)
        col = {j: n for n, j in enumerate(J)}
        nJ = len(J)
        K = len(kn)
        cen = {j: np.mean(D[D[:, 0] == j, 1]) for j in J}
        W = np.ones(len(D))
        for it in range(6):
            A = np.zeros((len(D) + K + 2, 2 * nJ + K))
            y = np.zeros(len(D) + K + 2)
            for n, (j, f, s) in enumerate(D):
                w = W[n]
                c = col[int(j)]
                dt = f - cen[int(j)]
                A[n, 2 * c] = w
                A[n, 2 * c + 1] = w * dt
                y[n] = w * (s - acc * dt * dt / 2)
                a = np.clip((s - kn[0]) / step, 0, K - 1.001)
                i = int(a)
                A[n, 2 * nJ + i] += w * (1 - (a - i))
                A[n, 2 * nJ + i + 1] += w * (a - i)
            for i in range(K):
                A[len(D) + i, 2 * nJ + i] = lam * 5
            # e has no mean and no slope over the range (weights of the data)
            A[-2, 2 * nJ :] = 100
            A[-1, 2 * nJ :] = 10 * (kn - kn.mean())
            x = np.linalg.lstsq(A, y, rcond=None)[0]
            res = (y - A @ x)[: len(D)] / np.maximum(W, 1e-3)
            sg = 1.48 * np.median(np.abs(res))
            W = 1 / np.sqrt(1 + (res / (2.5 * sg)) ** 2)
        E[t] = (kn, x[2 * nJ :], sg, res.std())
        for j in J:
            q = D[:, 0] == j
            out[L[j]] = (
                x[2 * col[j] + 1] * 0.12,
                0.12 * max(sg, 0.5) / np.sqrt(((D[q, 1] - cen[j]) ** 2).sum()),
                cen[j] + (660 - x[2 * col[j]]) / x[2 * col[j] + 1],
                int(q.sum()),
            )
    return out, E


if __name__ == "__main__":
    for lo, hi in ((633, 675), (633, 668), (636, 680)):
        V, E = fit_outline_speed(lo, hi)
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
            ]
        )
        q = np.isfinite(X).all(1)
        X = X[q]
        print(
            "   n",
            len(X),
            "v x pass (mm): median %.1f, A %.1f, B %.1f; scatter %.1f %%; claimed error of v %.1f %%"
            % (
                np.median(X[:, 0] * X[:, 1] / 0.12),
                np.median((X[:, 0] * X[:, 1] / 0.12)[X[:, 5] == 1]),
                np.median((X[:, 0] * X[:, 1] / 0.12)[X[:, 5] == 0]),
                100 * np.std(np.log(X[:, 0] * X[:, 1])),
                100 * np.mean(X[:, 4] / X[:, 0]),
            ),
        )
        print(
            "   v / nose slope speed: median %.3f scatter %.3f; v / tail slope speed: %.3f scatter %.3f"
            % (
                np.median(X[:, 0] / X[:, 2]),
                np.std(np.log(X[:, 0] / X[:, 2])),
                np.median(X[:, 0] / X[:, 3]),
                np.std(np.log(X[:, 0] / X[:, 3])),
            )
        )
        for t in "AB":
            for c in ("C1", "C2"):
                for b in "DE":
                    g = [V[k][0] for k in V if (TIMES[k]["track"], TIMES[k]["car"], TIMES[k]["bat"]) == (t, c, b)]
                    print(
                        "   ", t, c, b, "v ramp %.3f +- %.3f (n=%d)" % (np.mean(g), np.std(g, ddof=1), len(g)), end=";"
                    )
        print()
