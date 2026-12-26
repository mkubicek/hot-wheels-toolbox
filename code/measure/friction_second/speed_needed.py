# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed on the green ramp at which half of the launches get past jump 3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/speed_needed.py

Makes "C2 0.87, C1 0.91" in the row "tracking along the route" of docs/RESULTS.md, chapter 1.3.

Input   work/route/launches.json (complete, after ramp_speed_final.py)
Output  half-way speed with ranges, for landing and for getting through, for each car
Time    about 6 seconds

How: a smooth step (logistic curve) is fitted to the outcomes. The width of the step is held near 0.015 m/s.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


L = json.load(open("route/launches.json"))
ramp_speed = np.array([d["vramp"] for d in L])
outcome = np.array([d["sc"] for d in L])
car = np.array([d["car"] for d in L])
track = np.array([d["track"] for d in L])
cells = np.array([d["bat"] for d in L])
for t in "AB":
    for c in ("C1", "C2"):
        q = (track == t) & (car == c)
        print(
            t,
            c,
            {
                o: " ".join("%.2f" % x for x in np.sort(ramp_speed[q & (outcome == o)]))
                for o in "MBRXY-"
                if (q & (outcome == o)).any()
            },
        )


def fit_step(x, y, name, w0=0.02):
    f = lambda p: (
        -np.sum(
            np.log(
                np.clip(
                    np.where(
                        y, 1 / (1 + np.exp(-(x - p[0]) / abs(p[1]))), 1 - 1 / (1 + np.exp(-(x - p[0]) / abs(p[1])))
                    ),
                    1e-9,
                    1,
                )
            )
        )
        + 0.5 * (np.log(abs(p[1]) / 0.015) / 0.7) ** 2
    )
    b = min((minimize(f, [m, w0], method="Nelder-Mead") for m in np.linspace(x.min(), x.max(), 7)), key=lambda r: r.fun)
    g = np.linspace(x.min() - 0.1, x.max() + 0.1, 400)
    pl = np.array(
        [min(minimize(lambda w: f([m, w[0]]), [w_], method="Nelder-Mead").fun for w_ in (0.008, 0.02)) for m in g]
    )
    ok = g[pl < b.fun + 0.5]
    ok2 = g[pl < b.fun + 1.92]
    print(
        "%-34s half-way %.3f (68 %%: %.3f..%.3f, 95 %%: %.3f..%.3f) width %.3f, n=%d, yes %d"
        % (name, b.x[0], ok.min(), ok.max(), ok2.min(), ok2.max(), abs(b.x[1]), len(x), y.sum())
    )
    return b.x


if __name__ == "__main__":
    th = np.isin(outcome, list("RXY")) | (outcome == "-")
    hit = outcome != "M"
    for c in ("C1", "C2"):
        q = car == c
        fit_step(ramp_speed[q], hit[q], c + " lands (not M), both tracks")
        fit_step(ramp_speed[q], th[q], c + " gets through, both tracks")
        for t in "AB":
            q = (car == c) & (track == t)
            (hit[q].any() and not hit[q].all()) and fit_step(ramp_speed[q], hit[q], c + " lands on " + t)
