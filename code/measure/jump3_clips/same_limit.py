# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Does track A need more speed at jump 3 than track B? One limit for both tracks against one limit each.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/same_limit.py

Input   work/jump3_clips/scal.pkl (launch_numbers.py)
Output  extra speed needed on A, with 0, 1 and 2% error between the speed scales of A and B. docs/LIMITS.md uses the
        result with 2%: at least 0.041 m/s (one standard error), 0.014 m/s (two).
Time    about 2 minutes

How: P(gets past) = 1 / (1 + exp(-(v - limit - dA - dC) / width)). The likelihood is calculated on a grid.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.speed_limits import take_off_speed
from jump3_clips.split_limit import LAUNCH_NUMBERS

ROWS = [
    (o["track"] == "A", o["car"] == "C1", o["sc"], take_off_speed(o)[0])
    for o in LAUNCH_NUMBERS
    if o["key"] not in (("A-D-1", 11), ("B-D-3", 5))
]
IS_A = np.array([d[0] for d in ROWS], float)
IS_C1 = np.array([d[1] for d in ROWS], float)
SPEEDS = np.array([d[3] for d in ROWS])
SCORES = np.array([d[2] for d in ROWS])


got_past = np.isin(SCORES, list("RXY-"))
stayed = SCORES != "M"
WIDTHS = np.exp(np.linspace(np.log(0.02), np.log(0.35), 12))
LIMITS = np.arange(6.3, 7.8, 0.02)
PRIOR = 0.5 * ((np.log(WIDTHS) - np.log(0.08)) / 0.7) ** 2
EXTRA_A = np.arange(-0.6, 1.01, 0.04)
EXTRA_C1 = np.arange(-0.6, 0.81, 0.04)


def table(y, m):
    v, a, c, yy = SPEEDS[m], IS_A[m], IS_C1[m], y[m].astype(float)
    out = np.empty((len(EXTRA_A), len(EXTRA_C1)))
    z = (v[None, None, :] - LIMITS[:, None, None]) / WIDTHS[None, :, None]
    for i, da in enumerate(EXTRA_A):
        for j, dc in enumerate(EXTRA_C1):
            q = np.clip(z - (da * a + dc * c)[None, None, :] / WIDTHS[None, :, None], -40, 40)
            out[i, j] = ((np.logaddexp(0, -q) * yy + np.logaddexp(0, q) * (1 - yy)).sum(2) + PRIOR[None]).min()
    return 2 * out


for nm, y in (("gets through", got_past), ("stays on the road", stayed)):
    L_ = table(y, np.ones(len(SPEEDS), bool))
    L0 = L_.min()
    i0 = np.argmin(np.abs(EXTRA_A))
    j0 = np.argmin(np.abs(EXTRA_C1))
    print("==", nm)
    print("  one limit for all (A=B, C1=C2): 2 dlogL %.1f above the free fit" % (L_[i0, j0] - L0))
    print("  A=B, C free: %.1f | C1=C2, A free: %.1f" % (L_[i0].min() - L0, L_[:, j0].min() - L0))
    for sg in (0.0, 0.07, 0.145):
        # true offset dT = apparent offset dA minus scale error s, s ~ N(0,sg)
        pa = L_.min(1)
        T = np.arange(-0.4, 0.81, 0.02)
        r = []
        for t in T:
            r.append(
                min(
                    np.interp(t + s, EXTRA_A, pa) + ((s / sg) ** 2 if sg else 0)
                    for s in (np.arange(-0.45, 0.46, 0.01) if sg else [0.0])
                    if -0.6 <= t + s <= 1.0
                )
            )
        r = np.array(r)
        r -= r.min()
        ok = T[r < 1.0]
        ok2 = T[r < 3.84]
        print(
            "  A minus B with relative speed error %.0f %%: at 0: %.1f | within 1 sigma from %.2f%s | within 2 sigma "
            "from %.2f"
            % (
                100 * sg / 7.25,
                r[np.argmin(np.abs(T))],
                ok[0],
                (" to %.2f" % ok[-1]) if ok[-1] < 0.78 else " up (open)",
                ok2[0],
            )
        )
    pc = L_.min(0) - L0
    ok = EXTRA_C1[pc < 1.0]
    print("  C1 minus C2 (A free): at 0: %.1f, 1 sigma %.2f..%.2f" % (pc[j0], ok[0], ok[-1]))
