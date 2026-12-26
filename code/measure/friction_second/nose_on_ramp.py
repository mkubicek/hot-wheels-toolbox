# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Place of the car's nose on the green ramp in every picture: the last point with half of the car's own orange.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/nose_on_ramp.py

Input   work/route/crops/ramp_<clip>_<launch>.npz (ramp_crops.py), par.json
Output  work/route/nose_ramp.json: for every launch a list of (picture, place in mm, brightness)
Time    about 2 seconds
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction.tracker import LAUNCHES_IN_CLIP, TIMES
from friction_second.nose_brightness import RAMP_MM, brightness_of_launch, lines_on_ramp


def nose_places(l, i, LN, lv=0.5):
    P, k0 = brightness_of_launch(l, i, LN)
    out = []
    for f, p in enumerate(P):
        # last place from the right where the orange reaches the level of its own plateau 3..11 mm behind
        top = p.max()
        if top < 25:
            continue
        j = np.where(p > 0.25 * np.percentile(p[p > 5], 60) if (p > 5).any() else p > 99)[0]
        if len(j) == 0:
            continue
        j = j[-1]
        for _ in range(3):
            a, b = max(j - 24, 0), max(j - 7, 1)
            pl = np.median(p[a:b]) if b > a else 0
            q = np.where(p[: min(j + 20, len(p))] > lv * pl)[0]
            if len(q) == 0 or pl < 18:
                j = None
                break
            j = q[-1]
        if j is None or j + 1 >= len(p):
            continue
        d = RAMP_MM[j] + 0.5 * (p[j] - lv * pl) / max(p[j] - p[j + 1], 1e-3)
        out.append((k0 + f, float(d), float(pl)))
    return out


if __name__ == "__main__":
    W = {}
    for l in LAUNCH_SECONDS:
        LN = lines_on_ramp(l, nlat=11.0)
        W[l] = {i: nose_places(l, i, LN) for i in range(LAUNCHES_IN_CLIP[l])}
    json.dump(W, open("route/nose_ramp.json", "w"))
    for l, i in (("A-D-1", 2), ("A-D-1", 14), ("A-E-2", 12), ("B-D-3", 11), ("B-E-4", 2), ("B-E-4", 12)):
        print(l, i, "tn %.1f" % TIMES[(l, i)]["tn"], " ".join("%d:%.1f(%.0f)" % a for a in W[l][i]))
