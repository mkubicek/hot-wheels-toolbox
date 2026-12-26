# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Place of the car's middle in every picture of the upper bend and of the green ramp, for all 89 launches.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/track_all.py

These places are the timings behind the friction fits.

Input   work/route/crops/, occ_<clip>.npz (tracker.py), par.json (fit_outline.py)
Output  work/route/track_<clip>.json: for each launch a list of (picture, place in mm, cost, seen share, seen change,
        sharpness of the fit)
Time    about 1 minute
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction.fit_outline import LiftedTracker
from friction.tracker import LAUNCHES_IN_CLIP, TIMES, bend_pictures, car_shape, pictures_of_launch, ramp_pictures


def track_launches(a):
    l, I = a
    q = car_shape()
    V = np.load(f"route/occ_{l}.npz")["V"]
    t = LiftedTracker(l, q, V)
    out = {}
    for i in I:
        r = TIMES[(l, i)]
        R = []
        for k, M, s0, v in pictures_of_launch(l, i, bend_pictures(r, -6, 10) + ramp_pictures(r, -6, 5)):
            c, x, _, d = t.fit(M, s0, v, span=30.0 if k < r["t246"] - 1 else 24.0)
            P = t.pred(x, 0.0, v * q["te"])
            w = float((P * V).sum() / max(P.sum(), 1))
            h = float((P * V * M).sum() / max((P * V).sum(), 1))
            R.append((k, round(x, 2), round(c, 1), round(w, 3), round(h, 3), round(d, 1)))
        out[i] = R
    return l, out


if __name__ == "__main__":
    t0 = time.time()
    A = [(l, list(range(j, LAUNCHES_IN_CLIP[l], 3))) for l in LAUNCH_SECONDS for j in range(3)]
    R = {l: {} for l in LAUNCH_SECONDS}
    with Pool(3) as p:
        for l, o in p.imap_unordered(track_launches, A):
            R[l].update(o)
    for l in LAUNCH_SECONDS:
        json.dump({str(i): R[l][i] for i in sorted(R[l])}, open(f"route/track_{l}.json", "w"))
    print({l: len(R[l]) for l in R}, "%.0fs" % (time.time() - t0))
