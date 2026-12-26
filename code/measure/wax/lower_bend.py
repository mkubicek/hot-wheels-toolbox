# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT: time from the third jump to the return road, over the lower bend, which was not waxed.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/lower_bend.py

Input   work/wax/Tlap.npz, final_0.npz, final_1.npz
Output  change against the first ten runs: runs 2 to 4 +19%, runs 5 to 12 +5.4%, last ten -1.5%. Takes one second.
        The number behind +- is TWO standard errors: 14.7, 2.8 and 2.0%.

Run 11 of the first group is left out (motor off). Runs without a clear trace on the return road are left out too.
"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


warnings.filterwarnings("ignore")

z = np.load("wax/Tlap.npz")
T, g = z["T"], z["g"]
at = lambda x, r=12: np.nanmedian(np.where(np.abs(g - x) <= r, T, np.nan), 1)
F = [np.load(f"wax/final_{c}.npz") for c in (0, 1)]
# when the car leaves the green ramp, in real pictures
e = np.r_[(F[0]["T"][:, int((2360 - 1740) / 10)] + F[1]["T"][:, int((2360 - 1740) / 10)]) / 2 * 0.11998, np.nan]
duration = (at(3340) - e) / 0.11998
print("third jump to return road, ms per run:", " ".join("-" if not np.isfinite(q) else "%.0f" % q for q in duration))
GROUPS = dict(before=range(0, 10), runs2_4=range(12, 15), runs5_12=range(15, 23), last_ten=range(23, 33))
b = duration[list(GROUPS["before"])]
b = b[np.isfinite(b)]
for n, i in GROUPS.items():
    q = duration[list(i)]
    q = q[np.isfinite(q)]
    print(
        n,
        "n",
        len(q),
        "%.0f ms (sd %.0f) %+.1f %% (+- %.1f)"
        % (
            q.mean(),
            q.std(ddof=1),
            100 * (q.mean() / b.mean() - 1),
            200 * np.hypot(q.std(ddof=1) / len(q) ** 0.5, b.std(ddof=1) / len(b) ** 0.5) / b.mean(),
        ),
    )
