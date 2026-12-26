# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""CHECK: the same with a harder test. The law is fitted on the launches with one set of cells, tested on the other set.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/predict_other_cells.py <D or E>

Fitted on D the law misses the ramp speed with E by 2.5%, the plain rule by 2.6%. Fitted on E: 3.7 and 3.3%.

Input   the same as fit_laws.py
Output  prints typical miss and shift for the law, the plain rule and the plain mean; work/route/holdpack_<cells>.json
Time    less than 2 minutes
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.fit_laws import L, Law, bt, vJ, vR

track_and_car = np.array([d["track"] + d["car"] for d in L])
if __name__ == "__main__":
    cells = sys.argv[1]
    fitted = bt == cells
    tested = (bt != cells) & np.isfinite(vJ)
    out = {}
    f = Law("simple", use=fitted).go()
    p = f.predict(vJ)
    plain_rule = (
        np.array(
            [
                {g_: np.nanmean((vR / vJ)[fitted & (track_and_car == g_)]) for g_ in set(track_and_car)}[g_]
                for g_ in track_and_car
            ]
        )
        * vJ
    )
    plain_mean = np.array(
        [{g_: np.nanmean(vR[fitted & (track_and_car == g_)]) for g_ in set(track_and_car)}[g_] for g_ in track_and_car]
    )
    for nm, q in (("law", p), ("fixed share of the jump speed", plain_rule), ("mean with the other cells", plain_mean)):
        x = np.log(vR / q)[tested]
        out[nm] = dict(
            rms=round(float(100 * np.sqrt((x**2).mean())), 1),
            bias=round(float(100 * x.mean()), 1),
            by_group={
                g_: round(float(100 * np.log(vR / q)[tested & (track_and_car == g_)].mean()), 1)
                for g_ in sorted(set(track_and_car))
            },
            n=int(tested.sum()),
        )
        print("fitted on", cells, nm, out[nm])
    json.dump(out, open(f"route/holdpack_{cells}.json", "w"))
