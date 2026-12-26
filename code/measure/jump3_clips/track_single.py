# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""First track of the car: every picture is fitted on its own, starting from the picture before.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/track_single.py shape_a.json raw/ <clip>

Run it for the clips A-D-1, A-E-2, B-D-3 and B-E-4, about 20 s each.

Input   work/jump3_clips/shape_a.json (first_outline.py), cache/, bgshift.json
Output  work/jump3_clips/raw/<clip>_<launch>.npz: starting values for the later tracks
Time    about 20 seconds per clip
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER, KEYS, LAUNCHES, read_launch
from jump3_clips.simple_car import LAUNCH_SHIFT, camera_shake, car_mask, fit_pose, hidden_by_walls, simple_car_parts

SHAPE_FILE = sys.argv[1] if len(sys.argv) > 1 else "shape_a.json"
q = json.load(open(FOLDER + SHAPE_FILE))
Q = simple_car_parts(q)
OUT = FOLDER + (sys.argv[2] if len(sys.argv) > 2 else "raw/")
os.makedirs(OUT, exist_ok=True)


def track_launch(key):
    l, i = key
    v, bg, k0, win = read_launch(l, i)
    tn = LAUNCHES[key]["tn"]
    n0 = int(round(tn))
    sh = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    b = q["b" + l[0]]
    H = hidden_by_walls(l, sh, 1)
    vis = (~H).astype(np.float32)
    R = []
    p = None
    vel = np.array([8.5, -0.3, 0.03])
    a, z = max(-8, k0 - n0), min(k0 + len(v) - 1 - n0, 71)
    for k in range(a, z + 1):
        f = v[n0 + k - k0]
        dd, fr = camera_shake(bg, f)
        al, D = car_mask(f, bg, dd)
        s2 = sh + dd
        st = []
        if p is None:
            st = [np.array([-28.0 + 8.5 * (k - 0), 275.0, 0.0])]
        else:
            st = [p + vel, p, p + 0.5 * vel]
        bst = None
        for p0 in st:
            pr = (
                (np.array(st[0]), np.array([1 / 12.0**2, 1 / 8.0**2, 1 / 0.35**2]) * 1.0)
                if k > 3
                else (np.array([st[0][0], 274.8, 0.0]), np.array([1 / 30.0**2, 8.0, 3e3]))
            )
            try:
                r = fit_pose(l, Q, q, al, vis, s2, p0, b, it=14, prior=pr)
            except Exception:
                continue
            if bst is None or r[1] < bst[1] - 1e-6:
                bst = r
        if bst is None:
            break
        pn, c, se, ar = bst
        if p is not None and k > a + 1:
            vel = 0.5 * vel + 0.5 * np.clip(pn - p, [-3, -8, -0.25], [14, 5, 0.25])
        p = pn
        R.append([k, *pn, *se, c, ar, *dd, fr])
    R = np.array(R)
    np.savez_compressed(OUT + f"{l}_{i:02d}.npz", R=R, tn=tn, n0=n0)
    return key, len(R)


if __name__ == "__main__":
    K = KEYS if len(sys.argv) < 4 else [k for k in KEYS if k[0] == sys.argv[3]]
    with Pool(4) as pool:
        for r in pool.imap_unordered(track_launch, K, chunksize=2):
            pass
    print("done", len(K))
