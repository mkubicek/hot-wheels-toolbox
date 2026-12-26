# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Do the cars get slower or faster during a clip? Makes "+0.11 +- 0.10% per launch" in docs/RESULTS.md, chapter 1.8.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/drift_check.py

Input   work/clips/sections.json (launch_times.py), takeoff.json (read_times.py)
Output  one line: change of the passing time on the green ramp per launch, at equal launch speed
Time    about 1 second

How: log(time) = one level for every clip and car + slope * log(launch time) + trend * number of the launch, fitted with
small weights for outliers. The error comes from 300 random selections of the launches.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


launch_times = {(r["clip"], r["i"]): r for r in json.load(open("clips/sections.json"))}
launches = json.load(open("clips/takeoff.json"))
column = lambda k: np.array([launch_times[(r["clip"], r["i"])].get(k, np.nan) for r in launches], float)
ramp_to_loop = np.log(column("tl") - column("tr"))
y = np.log(np.array([r["pass"] for r in launches], float))
clip = np.array([r["clip"] for r in launches])
car = np.array([r["car"] for r in launches])
idx = np.array([r["i"] for r in launches], float)


def robust_fit(X, y):
    w = np.ones(len(y))
    for _ in range(40):
        b = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        r = y - X @ b
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        w = 1 / (1 + (r / (2.5 * s)) ** 2)
    return b, s


ok = np.isfinite(y) & np.isfinite(ramp_to_loop)
rng = np.random.default_rng(0)
BLOCKS = [(c, k) for c in ("A-D-1", "A-E-2", "B-D-3", "B-E-4") for k in ("C1", "C2")]
levels = np.array([(clip == c) & (car == k) for c, k in BLOCKS]).T * 1.0
number_in_block = np.zeros(len(launches))
for c, k in BLOCKS:
    q = (clip == c) & (car == k)
    number_in_block[q] = idx[q] - idx[q].mean()
X = np.c_[levels, ramp_to_loop - np.nanmean(ramp_to_loop), number_in_block]
b, s = robust_fit(X[ok], y[ok])
n = ok.sum()
bs = np.array([robust_fit(X[ok][q], y[ok][q])[0] for q in (rng.integers(0, n, n) for _ in range(300))])
sd = bs.std(0)
print(
    "trend inside a clip: %+.2f +- %.2f %% per launch (minus = getting faster); over 11 launches %+.1f +- %.1f %%"
    % (100 * b[-1], 100 * sd[-1], 1100 * b[-1], 1100 * sd[-1])
)
