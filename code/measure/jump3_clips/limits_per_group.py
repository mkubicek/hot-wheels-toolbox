# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Limit speed of jump 3 where all or none of a group got past, and a check of the speed scales of A and B.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/limits_per_group.py

Input   work/jump3_clips/scal.pkl (launch_numbers.py)
Output  bounds for the limit of C2 on B (all 24 got past) and on A (none did); both cars on B together: 0.859 m/s; the
        chance of such a clean split; speed scale of A against B from the way the car tips over the edge
Time    about 5 seconds
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.speed_limits import bootstrap_limit, fit_limit, take_off_speed
from jump3_clips.split_limit import LAUNCH_NUMBERS, best_split

USED = [o for o in LAUNCH_NUMBERS if o["key"] not in (("A-D-1", 11), ("B-D-3", 5))]
GROUPS = np.array([o["track"] + o["car"] for o in USED])
SCORES = np.array([o["sc"] for o in USED])
SPEEDS = np.array([take_off_speed(o)[0] for o in USED])
got_past = np.isin(SCORES, list("RXY-"))
WIDTHS = np.exp(np.linspace(np.log(0.02), np.log(0.35), 25))
PRIOR = 0.5 * ((np.log(WIDTHS) - np.log(0.08)) / 0.7) ** 2


def limit_from_one_side(v, yes):
    """profile over the width; limit m where -logL rises by .5 and 2 from the flat end"""
    m = np.arange(6.0, 8.6, 0.005)
    z = (v[None, None] - m[:, None, None]) / WIDTHS[None, :, None]
    L_ = ((np.logaddexp(0, -z) if yes else np.logaddexp(0, z)).sum(2) + PRIOR).min(1)
    L_ -= L_.min()
    q = []
    for lv in (0.5, 2.0):
        j = np.where(L_ < lv)[0]
        q.append(m[j[-1]] if yes else m[j[0]])
    return q


v = SPEEDS[GROUPS == "BC2"]
print("B C2 (all through): limit below %.2f (1 sigma), %.2f (2 sigma)" % tuple(limit_from_one_side(v, True)))
v = SPEEDS[(GROUPS == "AC2")]
print("A C2 (none through): limit above %.2f (1 sigma), %.2f (2 sigma)" % tuple(limit_from_one_side(v, False)))
v = SPEEDS[(GROUPS == "AC1")]
print("A C1 (none through): limit above %.2f (1 sigma), %.2f (2 sigma)" % tuple(limit_from_one_side(v, False)))
m = (GROUPS == "BC1") | (GROUPS == "BC2")
a, w, _ = fit_limit(SPEEDS[m], got_past[m])
q = bootstrap_limit(SPEEDS[m], got_past[m], 60)
print(
    "B both cars: %.2f (width %.2f), bootstrap %.2f..%.2f" % (a, w, q[0], q[2]),
    "fewest wrong",
    best_split(SPEEDS[m], got_past[m]),
)
lo, hi = SPEEDS[GROUPS == "BC2"].min(), SPEEDS[GROUPS == "AC2"].max()
print(
    "overlap %.2f..%.2f: A C2 stall %d, B C2 through %d"
    % (lo, hi, ((GROUPS == "AC2") & (SPEEDS >= lo)).sum(), ((GROUPS == "BC2") & (SPEEDS <= hi)).sum()),
    "chance of a perfect split 1/%d"
    % math.comb(
        ((GROUPS == "AC2") & (SPEEDS >= lo)).sum() + ((GROUPS == "BC2") & (SPEEDS <= hi)).sum(),
        ((GROUPS == "AC2") & (SPEEDS >= lo)).sum(),
    ),
)
# independent check of the relative speed scale: tipping angle and rate at leaving, same car on both tracks. log y =
# a_car + p log v + s*[A]
for n in ("pitch_off", "rate_off"):
    y = np.log(np.array([o[n] for o in USED], float))
    ok = np.isfinite(y) & np.isfinite(SPEEDS)
    A = np.c_[
        (GROUPS == "AC1") | (GROUPS == "BC1"),
        (GROUPS == "AC2") | (GROUPS == "BC2"),
        np.log(SPEEDS),
        (GROUPS == "AC1") | (GROUPS == "AC2"),
    ].astype(float)
    for _ in range(3):
        c, cv = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0], None
        r = y - A @ c
        ok &= np.abs(r) < 3 * np.std(r[ok])
    cv = np.linalg.inv(A[ok].T @ A[ok]) * np.var(r[ok])
    print(
        n,
        "power of v %.2f+-%.2f, A against B at equal measured speed %+.3f+-%.3f -> speed scale A/B %+.1f+-%.1f %%"
        % (c[2], np.sqrt(cv[2, 2]), c[3], np.sqrt(cv[3, 3]), 100 * c[3] / c[2], 100 * np.sqrt(cv[3, 3]) / abs(c[2])),
        "rest %.3f" % np.std(r[ok]),
        "C2 against C1 %+.3f" % (c[1] - c[0]),
    )
