# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed needed to get past jump 3, from the jump tracking. Makes "C1 on B 0.88" in docs/RESULTS.md, chapter 1.3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/speed_limits.py

Input   work/jump3_clips/scal.pkl (launch_numbers.py)
Output  for every group: the limit with the fewest mistakes, a fitted limit with its width, a bootstrap range; all
        speeds sorted, in mm per picture (times 0.12 = m/s). C1 on B: 7.30, so 0.876 m/s, with 0 of 22 sorted wrongly.
Time    about 20 seconds
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.split_limit import LAUNCH_NUMBERS, best_split
from jump3_clips.take_off_speed import ramp_and_flight

RAMP_OFFSET = {"A-D-1": 0.61, "A-E-2": 0.60, "B-D-3": -0.03, "B-E-4": 0.28}


def take_off_speed(o):
    K, y, s, P = ramp_and_flight(o, RAMP_OFFSET[o["clip"]])
    if len(K) < 8:
        return np.nan, np.nan
    c, cv = np.polyfit(K, y, 1, cov=True)
    return c[0], np.sqrt(cv[0, 0])


def fit_limit(v, y, s0=None):
    """limit m and width w of P(yes)=1/(1+exp(-(v-m)/w)); weak prior on the width (0.02..0.4 mm/frame)"""
    v = np.asarray(v, float)
    y = np.asarray(y, float)

    def nll(p):
        m, lw = p
        z = np.clip((v - m) / np.exp(lw), -40, 40)
        return (
            np.sum(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y))
            + 0.5 * ((lw - np.log(0.08)) / 0.7) ** 2
            + 0.5 * ((m - 7.0) / 2.0) ** 2
        )

    b = min(
        (minimize(nll, [m0, np.log(w0)], method="Nelder-Mead") for m0 in (6.5, 7.0, 7.4, 7.8) for w0 in (0.05, 0.2)),
        key=lambda r: r.fun,
    )
    return b.x[0], np.exp(b.x[1]), b.fun


def bootstrap_limit(v, y, n=400, seed=0, noise=None):
    r = np.random.default_rng(seed)
    v = np.asarray(v, float)
    y = np.asarray(y)
    M = []
    for _ in range(n):
        j = r.integers(0, len(v), len(v))
        if y[j].all() or not y[j].any():
            continue
        M.append(fit_limit(v[j] + (r.normal(0, noise, len(v)) if noise else 0), y[j])[0])
    return np.percentile(M, [16, 50, 84])


if __name__ == "__main__":
    ROWS = [
        (o["track"] + o["car"], o["sc"], *take_off_speed(o), o["key"], o["v_flight"])
        for o in LAUNCH_NUMBERS
        if o["key"] not in (("A-D-1", 11), ("B-D-3", 5))
    ]
    GROUPS = np.array([d[0] for d in ROWS])
    SCORES = np.array([d[1] for d in ROWS])
    SPEEDS = np.array([d[2] for d in ROWS])
    FLIGHT_SPEEDS = np.array([d[5] for d in ROWS])
    thru = np.isin(SCORES, list("RXY-"))
    land = SCORES != "M"
    for nm, y in (("gets through", thru), ("stays on the road (not M)", land)):
        print("==", nm)
        for t, m in (
            ("A C2", GROUPS == "AC2"),
            ("B C2", GROUPS == "BC2"),
            ("C2 A+B", (GROUPS == "AC2") | (GROUPS == "BC2")),
            ("B C1", GROUPS == "BC1"),
            ("A C1", GROUPS == "AC1"),
            ("C1 A+B", (GROUPS == "BC1") | (GROUPS == "AC1")),
            ("all", np.ones(len(GROUPS), bool)),
        ):
            m = m & np.isfinite(SPEEDS)
            e, a, b, N = best_split(SPEEDS[m], y[m]) if y[m].any() and not y[m].all() else (0, np.nan, np.nan, m.sum())
            if y[m].any() and not y[m].all():
                mm, w, _ = fit_limit(SPEEDS[m], y[m])
                q = bootstrap_limit(SPEEDS[m], y[m], 150)
                print(
                    f"  {t:7s} n {m.sum():2d} yes {y[m].sum():2d} | fewest wrong {e} at {a:.2f}..{b:.2f} | limit "
                    f"{mm:.2f} (width {w:.2f}) bootstrap {q[0]:.2f}..{q[2]:.2f} | highest no "
                    f"{SPEEDS[m & ~y].max():.2f} lowest yes {SPEEDS[m & y].min():.2f}"
                )
            else:
                print(
                    f"  {t:7s} n {m.sum():2d} yes {y[m].sum():2d} | range {SPEEDS[m].min():.2f}..{SPEEDS[m].max():.2f}"
                )
    print("through, sorted by speed:")
    for t in ("AC2", "BC2", "BC1", "AC1"):
        m = np.where((GROUPS == t) & np.isfinite(SPEEDS))[0]
        m = m[np.argsort(SPEEDS[m])]
        print(t, " ".join("%.2f%s" % (SPEEDS[j], SCORES[j]) for j in m))
