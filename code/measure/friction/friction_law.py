# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Does one friction value for the whole outer wall explain all times? Prints the fit and what is left over in mm.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/friction_law.py

Input   the same as loss_along_bend.py
Output  a table. The left-over errors are a few mm, so one value is enough (docs/RESULTS.md, chapter 2.1).
Time    about 2 seconds

The friction law (docs/METHODS.md): v dv/ds = -mu v^2 / R - c g - g dh/ds. mu is the friction on the outer wall, R the
radius of the bend, c the rolling resistance, h the height. The other fits import run_law() from here.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction.loss_along_bend import (
    EDGE_PLACE,
    FIRST_CONTACT,
    JUMP_SPOT,
    LAUNCHES,
    LINE,
    NOSE_AHEAD,
    PLACE_358,
    PLACES,
    dH,
    step,
    typical_launch,
    x,
)

warnings.filterwarnings("ignore")

X = np.array([np.interp(x, LINE.s, LINE.X[:, k]) for k in range(3)]).T
xz = np.array([gf(X[:, k], 9, mode="nearest") for k in (0, 2)]).T
d1 = np.gradient(xz, step, axis=0)
d2 = np.gradient(d1, step, axis=0)
# 1 / R along the line, in 1/mm
CURVATURE = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
CURVATURE = gf(CURVATURE, 15, mode="nearest")


def run_law(f, mu, rolling, vj, land=FIRST_CONTACT):
    m = mu if np.ndim(mu) else np.full(len(x), mu)
    v = np.zeros(len(x))
    v[x < land] = vj
    i0 = int(np.searchsorted(x, land))
    v[i0] = f * vj
    for i in range(i0, len(x) - 1):
        v[i + 1] = np.sqrt(
            max(v[i] ** 2 - 2 * step * (m[i] * CURVATURE[i] * v[i] ** 2 + rolling * 9810 + 9810 * dH[i]), 2500.0)
        )
    return v, (np.r_[0, np.cumsum(0.5 * step * (1 / v[1:] + 1 / v[:-1]))] + (0 - JUMP_SPOT) / vj) * 120


if __name__ == "__main__":
    for n, k in {
        "A": ("A", ("C1", "C2")),
        "B": ("B", ("C1", "C2")),
        "A C2": ("A", ("C2",)),
        "B C2": ("B", ("C2",)),
        "A C1": ("A", ("C1",)),
        "B C1": ("B", ("C1",)),
    }.items():
        G = [r for r in LAUNCHES if r["track"] in k[0] and r["car"] in k[1]]
        vj, z, t358, tn, vr = typical_launch(G)

        def res(p):
            v, t = run_law(p[0], p[1], p[2], vj)
            vz = np.interp(PLACES, x, v)
            q = np.isfinite(z)
            r = [((np.interp(PLACES, x, t) - z) * vz / 120 / 6.0)[q]]
            r.append(
                [
                    (np.interp(PLACE_358, x, t) - t358) * np.interp(PLACE_358, x, v) / 120 / 6.0,
                    (np.interp(EDGE_PLACE - NOSE_AHEAD, x, t) - tn)
                    * np.interp(EDGE_PLACE - NOSE_AHEAD, x, v)
                    / 120
                    / 5.0,
                    (np.interp(EDGE_PLACE - 20, x, v) - vr) / 40.0,
                    (p[2] - 0.04) / 0.02,
                ]
            )
            return np.concatenate(r)

        w = least_squares(res, [0.85, 0.2, 0.04], bounds=([0.4, 0.02, 0], [1.05, 0.6, 0.15]))
        v, t = run_law(*w.x, vj)
        vz = np.interp(PLACES, x, v)
        mm = (np.interp(PLACES, x, t) - z) * vz / 120
        print(
            f"{n:5s} kept at landing {w.x[0]:.2f}, wall friction {w.x[1]:.3f}, rolling {w.x[2]:.3f} | model "
            f"behind(+)/ahead(-) in mm at",
            " ".join(f"{int(a)}:{b:+.0f}" for a, b in zip(PLACES, mm)),
            "| 358 deg %+.0f, ramp nose %+.0f mm, ramp speed %.0f vs %.0f"
            % (
                (np.interp(PLACE_358, x, t) - t358) * np.interp(PLACE_358, x, v) / 120,
                (np.interp(EDGE_PLACE - NOSE_AHEAD, x, t) - tn) * np.interp(EDGE_PLACE - NOSE_AHEAD, x, v) / 120,
                np.interp(EDGE_PLACE - 20, x, v),
                vr,
            ),
        )
