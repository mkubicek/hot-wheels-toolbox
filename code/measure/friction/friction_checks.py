# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Does "A brakes harder" survive other assumptions? Makes the line "same loss on both tracks" in docs/RESULTS.md, 2.1.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/friction_checks.py

Input   the same as loss_along_bend.py
Output  work/friction/samef.json; prints the ratio A / B for: the same loss at the first contact on both tracks
        (A 0.245, B 0.226, ratio 1.08 (1.04 to 1.13)), other rolling resistance, other place of the first contact, only
        the times at the end of the bend
Time    about 5 seconds
"""

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction.fit_friction import GROUPS
from friction.friction_law import run_law
from friction.loss_along_bend import EDGE_PLACE, NOSE_AHEAD, PLACES, typical_launch, x

warnings.filterwarnings("ignore")


def fit_both_tracks(ga, gb, rr0, land, use="all"):
    def part(p, mu, g):
        vj, z, t358, tn, vr = g
        v, t = run_law(p[0], mu, p[3], vj, land)
        vz = np.interp(PLACES, x, v)
        q = np.isfinite(z)
        r = [((np.interp(PLACES, x, t) - z) * vz / 120 / 5.0)[q] if use == "all" else np.zeros(1)]
        r.append(
            [
                (np.interp(EDGE_PLACE - NOSE_AHEAD, x, t) - tn) * np.interp(EDGE_PLACE - NOSE_AHEAD, x, v) / 120 / 4.0,
                (np.interp(EDGE_PLACE - 20, x, v) - vr) / 35.0,
            ]
        )
        return np.concatenate(r)

    w = least_squares(
        lambda p: np.r_[part(p, p[1], ga), part(p, p[2], gb), (p[3] - rr0) / 0.004],
        [0.82, 0.25, 0.21, rr0],
        bounds=([0.4, 0.02, 0.02, 0], [1.05, 0.6, 0.6, 0.15]),
    )
    return w.x


def one_repeat(n):
    rng = np.random.default_rng(900 + n)
    A = GROUPS[("A", "C1")] + GROUPS[("A", "C2")]
    B_ = GROUPS[("B", "C1")] + GROUPS[("B", "C2")]
    ga = typical_launch([A[q] for q in rng.integers(0, len(A), len(A))])
    gb = typical_launch([B_[q] for q in rng.integers(0, len(B_), len(B_))])
    o = {}
    for nm, (rr, la, u) in {
        "same landing loss": (0.04, 25.0, "all"),
        "rolling .02": (0.02, 25.0, "all"),
        "rolling .06": (0.06, 25.0, "all"),
        "landing at 5 mm": (0.04, 5.0, "all"),
        "landing at 60 mm": (0.04, 60.0, "all"),
        "only times at the end": (0.04, 25.0, "end"),
    }.items():
        p = fit_both_tracks(ga, gb, rr, la, u)
        o[nm] = (p[1] / p[2], p[0], p[1], p[2])
    return o


if __name__ == "__main__":
    with Pool(9) as p:
        repeats = p.map(one_repeat, range(54), chunksize=3)
    out = {}
    for k in repeats[0]:
        a = np.array([r[k] for r in repeats])
        out[k] = [float(q) for q in np.percentile(a[:, 0], [10, 50, 90])]
        print(
            f"{k:24s} friction A/B {np.median(a[:, 0]):.2f} ({out[k][0]:.2f}..{out[k][2]:.2f}), A higher in "
            f"{100 * np.mean(a[:, 0] > 1):.0f}% | kept at landing {np.median(a[:, 1]):.2f}, friction A "
            f"{np.median(a[:, 2]):.3f}, B {np.median(a[:, 3]):.3f}"
        )
    json.dump(out, open("friction/samef.json", "w"))
