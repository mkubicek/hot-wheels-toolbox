# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT: how far the wheels of both cars point inwards or outwards, and how much they wobble.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/wheel_angles.py

Input   work/car/toe.pkl (wheel_angles_by_frame.py)
Output  work/car/wheel_angles.json: median and 5 to 95% range for every wheel, in degrees
Time    about 5 seconds
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


A = pickle.load(open("car/toe.pkl", "rb"))
out = {}
for w in ("FL", "FR", "RL", "RR"):
    for q in (0, 1):
        r = A[q, w]
        r = r[np.argsort(r[:, 0])]
        r = r[(r[:, 2] > 0.5) & np.isfinite(r[:, 1])]
        a = r[:, 1]
        n = len(a)
        ok = np.array([min([abs(a[i] - a[j]) for j in (i - 1, i + 1) if 0 <= j < n]) < 1.5 for i in range(n)])
        b = a[ok]
        sg = -1 if w[1] == "L" else 1  # sign: + = toe-out
        b = b * sg if w[0] == "F" else b
        out[f"C{q + 1}_{w}"] = dict(
            n=int(ok.sum()),
            dropped=int((~ok).sum()),
            median=round(float(np.median(b)), 1),
            p5=round(float(np.percentile(b, 5)), 1),
            p95=round(float(np.percentile(b, 95)), 1),
            sd=round(float(b.std()), 1),
        )
        print(f"C{q + 1} {w}", out[f"C{q + 1}_{w}"])
json.dump(out, open("car/wheel_angles.json", "w"), indent=1)
