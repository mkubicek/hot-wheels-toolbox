# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""RESULT: the wax test in numbers: friction, times and speeds before the wax, after it, and in the last ten runs.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/before_and_after.py

Input   work/wax/final_0.npz, final_1.npz
Output  prints one line for every quantity with the change of the last ten runs and its 95% range (6000 resamples).
        Friction 0.248 before, 0.232 in the last ten: -6.4% (-7.8 to -4.9). The two cameras give the same. 20 seconds.
Time    some seconds
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


rng = np.random.default_rng(1)
CAMERAS = [np.load(f"wax/final_{c}.npz") for c in (0, 1)]
BEFORE = np.arange(11)
LAST_TEN = np.arange(23, 33)
g = CAMERAS[0]["g"]
ix = lambda q: int((q - 1740) / 10)


def report(n, m, f="%.4f"):
    d = m[LAST_TEN].mean() - m[BEFORE].mean()
    bo = (
        np.array([m[rng.choice(LAST_TEN, 10)].mean() / m[rng.choice(BEFORE, 11)].mean() - 1 for _ in range(6000)]) * 100
    )
    print(
        (
            "%-40s before "
            + f
            + " (sd "
            + f
            + ") | run 1..4 after "
            + " ".join([f] * 4)
            + " | 5-12 "
            + f
            + " | last ten "
            + f
            + " (sd "
            + f
            + ") | %+.1f %% (95 %%: %+.1f..%+.1f)"
        )
        % (
            n,
            m[BEFORE].mean(),
            m[BEFORE].std(ddof=1),
            *m[11:15],
            m[15:23].mean(),
            m[LAST_TEN].mean(),
            m[LAST_TEN].std(ddof=1),
            100 * d / m[BEFORE].mean(),
            *np.percentile(bo, [2.5, 97.5]),
        )
    )


for c, z in enumerate(CAMERAS):
    print("CAMERA", c)
    [report("friction " + n, z[n][:, 1]) for n in ("std", "a0_0", "a0_9", "short", "long")]
    T = z["T"]
    report("ms 1760-2300", T[:, ix(2300)] - T[:, ix(1760)], "%.1f")
    report("ms 1760-2000", T[:, ix(2000)] - T[:, ix(1760)], "%.1f")
    report("ms 2000-2300", T[:, ix(2300)] - T[:, ix(2000)], "%.1f")
    report("speed ramp 2300-2360 m/s", 60 / (T[:, ix(2360)] - T[:, ix(2300)]), "%.3f")
    report("fitted start speed m/s", z["std"][:, 0], "%.3f")
m = (CAMERAS[0]["std"][:, 1] + CAMERAS[1]["std"][:, 1]) / 2
print(
    "friction mean of both cameras, per run:",
    " ".join("%.3f" % q for q in m[:11]),
    "|",
    " ".join("%.3f" % q for q in m[11:]),
)
report("friction mean", m)
f = np.polyfit(BEFORE, m[BEFORE], 1)
print("trend before: %+.5f per run, error %.5f" % (f[0], np.std(m[BEFORE] - np.polyval(f, BEFORE), ddof=2) / 110**0.5))
n = np.arange(22)
# the friction falls after the wax and settles
G = lambda n, a, c, t: a + c * np.exp(-n / t)
p, C = curve_fit(G, n, m[11:], [0.225, 0.06, 3.0])
print(
    "settles at %.4f +- %.4f (%.1f %% of before), 1/e after %.1f +- %.1f runs"
    % (p[0], C[0, 0] ** 0.5, 100 * (p[0] / m[BEFORE].mean() - 1), p[2], C[2, 2] ** 0.5)
)
a = np.r_[m[BEFORE], m[LAST_TEN]]
d = abs(m[LAST_TEN].mean() - m[BEFORE].mean())
pm = [abs((lambda q: q[11:].mean() - q[:11].mean())(rng.permutation(a))) for _ in range(20000)]
print(
    "chance",
    (np.sum(np.array(pm) >= d) + 1) / 20001,
    "highest of last ten %.3f, lowest before %.3f" % (m[LAST_TEN].max(), m[BEFORE].min()),
)
