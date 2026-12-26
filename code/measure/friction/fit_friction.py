# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Friction on the outer wall of the upper bend, A against B. Makes the main fit in docs/RESULTS.md, chapter 2.1.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/fit_friction.py

Input   the same as loss_along_bend.py
Output  work/friction/fitmu.json; prints friction and kept share for each track and car, and the ratio A / B:
        A 0.251 (0.233 to 0.266), B 0.217 (0.197 to 0.229), ratio 1.17 (1.11 to 1.24)
Time    about 10 seconds with 9 processes

How: three unknowns per group: share of speed kept at the first contact after jump 2, friction mu, rolling resistance
c (held near 0.04). The fit is repeated 180 times with a random selection of the launches and random reading errors.
Errors of the places are the same for both tracks in each repeat, because both use the same line. The ranges are the
10% and 90% points of the repeats.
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

from friction.friction_law import CURVATURE, X, run_law
from friction.loss_along_bend import (
    EDGE_PLACE,
    FIRST_CONTACT,
    LAUNCHES,
    NOSE_AHEAD,
    PLACE_358,
    PLACES,
    typical_launch,
    x,
)

warnings.filterwarnings("ignore")


def fit_group(g, bias, rr0=0.04, free358=8.0):
    vj, z, t358, tn, vr = g

    def res(p):
        v, t = run_law(p[0], p[1], p[2], vj)
        vz = np.interp(PLACES, x, v)
        q = np.isfinite(z)
        r = [((np.interp(PLACES, x, t) - z) * vz / 120 / 5.0 + bias[: len(PLACES)] / 5.0)[q]]
        r.append(
            [
                ((np.interp(PLACE_358, x, t) - t358) * np.interp(PLACE_358, x, v) / 120 + bias[-3]) / free358,
                (
                    (np.interp(EDGE_PLACE - NOSE_AHEAD, x, t) - tn) * np.interp(EDGE_PLACE - NOSE_AHEAD, x, v) / 120
                    + bias[-2]
                )
                / 4.0,
                (np.interp(EDGE_PLACE - 20, x, v) - vr * (1 + bias[-1] / 200)) / 35.0,
                (p[2] - rr0) / 0.012,
            ]
        )
        return np.concatenate(r)

    w = least_squares(res, [0.85, 0.2, 0.04], bounds=([0.4, 0.02, 0], [1.05, 0.6, 0.15]))
    v, t = run_law(*w.x, vj)
    return w.x, v


GROUPS = {(t, c): [r for r in LAUNCHES if r["track"] == t and r["car"] == c] for t in "AB" for c in ("C1", "C2")}


def boot(n):
    rng = np.random.default_rng(500 + n)
    # reading errors in mm that both tracks share, then a small part of their own
    bias = np.r_[
        rng.normal(0, 3) + rng.normal(0, 3.0, len(PLACES)), rng.normal(0, 8), rng.normal(0, 4), rng.normal(0, 4)
    ]
    rr = rng.normal(0.04, 0.008)
    o = {}
    for t in "AB":
        for c in ("C1", "C2", "both"):
            G = (GROUPS[(t, "C1")] + GROUPS[(t, "C2")]) if c == "both" else GROUPS[(t, c)]
            s = [G[q] for q in rng.integers(0, len(G), len(G))]
            b = bias + np.r_[rng.normal(0, 1.0, len(PLACES)), rng.normal(0, 2, 3)]
            p, v = fit_group(typical_launch(s), b, rr)
            h = (p[1] * CURVATURE * v + p[2] * 9810 / v) * 100 / 1000
            o[t + " " + c] = (p.tolist(), v, h, typical_launch(s)[0])
    return o


if __name__ == "__main__":
    with Pool(9) as p:
        repeats = p.map(boot, range(180), chunksize=5)
    out = dict(x=x.tolist(), land=FIRST_CONTACT, edge=EDGE_PLACE, X=X.round(2).tolist(), kap=CURVATURE.tolist(), g={})
    pc = lambda a, q: np.percentile(a, q, axis=0)
    for t in "AB":
        for c in ("C1", "C2", "both"):
            k = t + " " + c
            G = (GROUPS[(t, "C1")] + GROUPS[(t, "C2")]) if c == "both" else GROUPS[(t, c)]
            p, v = fit_group(typical_launch(G), np.zeros(len(PLACES) + 3))
            h = (p[1] * CURVATURE * v + p[2] * 9810 / v) * 100 / 1000
            P_ = np.array([b[k][0] for b in repeats])
            V = np.array([b[k][1] for b in repeats])
            Hh = np.array([b[k][2] for b in repeats])
            out["g"][k] = dict(
                n=len(G),
                vj=float(typical_launch(G)[0]),
                f=float(p[0]),
                mu=float(p[1]),
                rr=float(p[2]),
                f_lo=float(pc(P_[:, 0], 10)),
                f_hi=float(pc(P_[:, 0], 90)),
                mu_lo=float(pc(P_[:, 1], 10)),
                mu_hi=float(pc(P_[:, 1], 90)),
                v=v.round(1).tolist(),
                vlo=pc(V, 10).round(1).tolist(),
                vhi=pc(V, 90).round(1).tolist(),
                h=h.round(4).tolist(),
                hlo=pc(Hh, 10).round(4).tolist(),
                hhi=pc(Hh, 90).round(4).tolist(),
            )
            print(
                f"{k:7s} n {len(G):2d}  friction {p[1]:.3f} ({pc(P_[:, 1], 10):.3f}..{pc(P_[:, 1], 90):.3f})  kept "
                f"at landing {p[0]:.2f} ({pc(P_[:, 0], 10):.2f}..{pc(P_[:, 0], 90):.2f})  edge {v[-1] / 1000:.2f} m/s"
            )
    for c in ("C1", "C2", "both"):
        r = np.array([b["A " + c][0][1] / b["B " + c][0][1] for b in repeats])
        d = np.array([b["A " + c][0][1] - b["B " + c][0][1] for b in repeats])
        f = np.array([b["A " + c][0][0] - b["B " + c][0][0] for b in repeats])
        rel = (
            np.array([(b["A " + c][1] / b["A " + c][3]) / (b["B " + c][1] / b["B " + c][3]) - 1 for b in repeats]) * 100
        )
        out["g"]["diff " + c] = dict(
            ratio=[float(q) for q in pc(r, [10, 50, 90])],
            d=[float(q) for q in pc(d, [10, 50, 90])],
            f=[float(q) for q in pc(f, [10, 50, 90])],
            rel=[pc(rel, q).round(2).tolist() for q in (10, 50, 90)],
        )
        print(
            c,
            "friction A/B %.2f (%.2f..%.2f), share of runs with A higher %.0f%%"
            % (np.median(r), *pc(r, [10, 90]), 100 * np.mean(r > 1)),
            "| kept at landing A-B %+.02f (%+.02f..%+.02f)" % (np.median(f), *pc(f, [10, 90])),
            "| at equal jump-2 speed A against B: at 240 mm %+.1f%%, 420 %+.1f%%, edge %+.1f%% (%+.1f..%+.1f)"
            % (
                *[float(np.interp(a, x, pc(rel, 50))) for a in (240, 420, 700)],
                float(np.interp(700, x, pc(rel, 10))),
                float(np.interp(700, x, pc(rel, 90))),
            ),
        )
    json.dump(out, open("friction/fitmu.json", "w"))
