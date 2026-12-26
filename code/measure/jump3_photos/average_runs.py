# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT: gap and drop of jump 3 as the mean of the last runs, with the spread between runs and between photo halves.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/average_runs.py

Input   work/jump3_photos/lips_all.txt (lip_points.py)
Output  gap and drop at five places across the road for A and B. In the middle: gap 59.8 mm on A and 60.8 mm on B, drop
        30.5 and 29.4 mm. The final numbers of chapter 1.4 are taken along the path of the car (key_numbers.py).
Time    less than 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos.smooth_surfaces import lips

LIPS = lips()
RUNS = dict(A=["I1", "F1", "C1", "C2"], B=["H1", "E1", "D1", "D2"])
HALF_RUNS = dict(A=["Ih1", "Ih2"], B=["Hh1", "Hh2"])


def mean_lips(t):
    a = np.mean([LIPS[r] for r in RUNS[t]], 0)
    s = np.std([LIPS[r] for r in RUNS[t]], 0, ddof=1)
    h = np.array([LIPS[r] for r in HALF_RUNS[t]])
    return a, s, h


if __name__ == "__main__":
    for t in "AB":
        a, s, h = mean_lips(t)
        print(t)
        for i in range(5):
            g = lambda q: (q[3] - q[1], q[2] - q[4])
            G0 = np.array([g(LIPS[r][i]) for r in RUNS[t]])
            H0 = np.array([g(q[i]) for q in h])
            print(
                f"  n {a[i, 0]:+4.0f}: gap {G0[:, 0].mean():.2f} (runs +-{G0[:, 0].std(ddof=1):.2f}, halves "
                f"{H0[0, 0]:.2f} {H0[1, 0]:.2f}) drop {G0[:, 1].mean():.2f} (runs +-{G0[:, 1].std(ddof=1):.2f}, "
                f"halves {H0[0, 1]:.2f} {H0[1, 1]:.2f})"
            )
