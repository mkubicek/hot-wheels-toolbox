# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Final place of the stopped cars, from the strips along the lower road, in the last quiet moment before the car is
lifted.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/final_places.py

Input   work/clips/lo_<clip>_<launch>.npz (clips/lower_road_strips.py), work/jump3_clips/scal.pkl, rest.pkl
Output  work/jump3_clips/lorest.pkl
Time    less than 10 seconds
"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER

LAUNCH_NUMBERS = pickle.load(open(FOLDER + "scal.pkl", "rb"))
STANDING = pickle.load(open(FOLDER + "rest.pkl", "rb"))
out = {}
for o in LAUNCH_NUMBERS:
    if o["sc"] != "B" or o["key"] in (("A-D-1", 11), ("B-D-3", 5)):
        continue
    l, i = o["key"]
    z = np.load(f"clips/lo_{l}_{i:02d}.npz")
    r = z["road"].astype(np.float32)
    a = r[:, 1].max(1)
    s = z["s"]
    b = a[:, s < 175]
    s_ = s[s < 175]
    T = b.shape[0]
    e = []
    w = []
    base = np.median(a[90:110][:, s < 175], 0)
    for t in range(T):
        m = (b[t] - base) > 45
        m[-1] = False
        if m.sum() < 4:
            e.append(np.nan)
            w.append(np.nan)
            continue
        j = np.where(m)[0]
        e.append(s_[j[0]])
        w.append(s_[j[-1]])
    e = np.array(e)
    w = np.array(w)
    # quiet: rows where the front and the rear end change < 3 mm over 12 frames, latest such run after frame 170
    q = [
        t
        for t in range(170, T - 12)
        if np.isfinite(e[t : t + 12]).all() and np.ptp(e[t : t + 12]) <= 4 and np.ptp(w[t : t + 12]) <= 4
    ]
    if q:
        t = q[-1]
        out[o["key"]] = (float(np.median(e[t : t + 12])), float(np.median(w[t : t + 12])), t)
    f = STANDING.get(o["key"])
    print(
        f"{l}_{i:02d}",
        "band rear %.0f front %.0f at row %d" % out[o["key"]] if q else "no quiet rows",
        (
            "| fit: tail %.0f, near rear corner %.0f, nose %.0f past the lip"
            % (
                f["p"][0] - 35 - 57.4,
                f["p"][0] - 35 * np.cos(f["p"][3]) - 15 * np.sin(f["p"][3]) - 57.4,
                f["p"][0] + 35 - 57.4,
            )
        )
        if f
        else "",
    )
pickle.dump(out, open(FOLDER + "lorest.pkl", "wb"))
