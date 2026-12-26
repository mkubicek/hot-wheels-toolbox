# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Step and gap of the wall joints in the upper bend (docs/RESULTS.md, chapter 1.8, "Joints in the upper bend").

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/wall_steps.py

Input   work/photos/ws_<joint>_<A, A1, A2, B, B1, B2>.npz (wall_seams.py; 1 and 2 are the halves of the photos)
Output  a printed table: step in mm at four heights, + means the next piece stands out towards the car
Time    about 5 seconds

How: seen from the side, a step makes the dark line of the joint wider or narrower. The visible width is fitted against
the viewing direction: the slope is the step, the constant part is the gap. Errors from 100 random selections.
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


rng = np.random.default_rng(1)
print(
    "outer wall, step after the joint in mm (+ = next piece stands out towards the car, - = set back); four heights "
    "from low to high"
)


def line_widths(f):
    z = np.load(f)
    P, x = z["P"], z["xx"]
    dx = x[1] - x[0]
    n = len(P)
    EW = np.zeros((n, 4))
    CT = np.zeros((n, 4))
    for i in range(n):
        for h in range(4):
            p = P[i, h]
            l = np.median(p[(x > -3) & (x < -1.3)])
            r = np.median(p[(x > 1.3) & (x < 3)])
            k = np.abs(x) < 1.3
            j = np.where(k)[0][p[k].argmin()]
            base = np.where(np.arange(len(x)) < j, l, r)
            q = np.clip(1 - p / np.maximum(base, 1), -0.15, 1)
            EW[i, h] = q[k].sum() * dx
            CT[i, h] = q[k].max()
    ok = (z["res"] > 2.8) & (np.abs(z["c"]) < 3.5) & (np.abs(z["tau"]) < 2.2)
    return EW, CT, z["tau"], ok, z["w"], z


def gap_and_step(e, t, w):
    X = np.c_[np.ones(len(t)), -t]
    W = np.sqrt(w)
    for _ in range(25):
        s = np.linalg.lstsq(X * W[:, None], e * W, rcond=None)[0]
        r = e - X @ s
        g = max(1.4826 * np.median(np.abs(r)), 0.04)
        W = np.sqrt(w) / (1 + (r / (2 * g)) ** 2)
    return s


# how dark an open joint of full width looks compared with the wall
DARKNESS = 0.62
for j in ("1st_blue", "2nd_blue", "3rd_blue", "to_green"):
    print(j)
    for t in ("A", "A1", "A2", "B", "B1", "B2"):
        f = f"photos/ws_{j}_{t}.npz"
        if not os.path.exists(f):
            print("  ", t, "missing")
            continue
        EW, CT, tau, ok, w, z = line_widths(f)
        n = int(ok.sum())
        if n < 5:
            print("  ", t, "only", n, "photos")
            continue
        S = []
        E = []
        G = []
        for h in range(4):
            e = EW[ok, h] / DARKNESS
            s = gap_and_step(e, tau[ok], w[ok])
            b = []
            for _ in range(100):
                k = rng.integers(0, n, n)
                b.append(gap_and_step(e[k], tau[ok][k], w[ok][k])[1])
            S.append(s[1])
            G.append(s[0])
            E.append(np.std(b))
        print(
            "  ",
            t.ljust(3),
            f"{n:3d} photos  step",
            " ".join(f"{x:+.2f}±{e:.2f}" for x, e in zip(S, E)),
            "  gap",
            " ".join(f"{x:.2f}" for x in G),
            "  deepest dark %.2f" % np.percentile(CT[ok], 90),
        )
