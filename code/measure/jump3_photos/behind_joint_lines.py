# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "embreex>=2.17",
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10",
#     "pillow>=10.4",
#     "scipy>=1.14",
#     "trimesh>=4.4",
# ]
# ///
"""Corners and wall tops behind the first joint of the lower road, in short pieces.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/behind_joint_lines.py A I1 farA 0 0 0
    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/behind_joint_lines.py B H1 farB -0.5 -1.4 0.8

Arguments: track, run of the cameras, name of the output, shift of the guessed lines in mm.

Input   photos, work/jump3_photos/cam_<run>.npz
Output  work/jump3_photos/farA.json, farB.json
Time    1 to 2 minutes
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos.find_line import fit_line
from jump3_photos.jump_frame import FOLDER
from jump3_photos.moved_cameras import load

# RC: right corner between floor and wall, RT: top of the right wall, LT: top of the left wall
GUESS = {
    "RC": [
        (171, 231.0, 17.2),
        (180, 231, 18.8),
        (189, 231, 21.0),
        (198, 231, 24.0),
        (206, 231, 27.5),
        (215, 231.3, 31.9),
        (223, 231.5, 36.5),
        (230, 231.8, 41.8),
        (238, 232, 48.6),
    ],
    "RT": [
        (170.5, 240.3, 26.9),
        (179, 239.7, 28.4),
        (188, 239.5, 31.0),
        (197, 239.3, 33.9),
        (205, 239.3, 37.6),
        (212, 239.4, 41.5),
        (219, 239.4, 46.3),
        (225, 239.3, 51.3),
        (231, 239.3, 57.7),
    ],
    "LT": [
        (183, 256.5, -14.2),
        (192, 257, -11.1),
        (201, 257.5, -7.3),
        (209, 258, -3.2),
        (217, 258.5, 1.1),
        (225, 259, 5.1),
        (233, 259.5, 9.8),
        (240, 260, 14.8),
        (247, 260.5, 19.6),
    ],
}
if __name__ == "__main__":
    tag, cf, out = sys.argv[1:4]
    sh = np.array(list(map(float, sys.argv[4:7])))
    names = sys.argv[7:] or list(GUESS)
    L = load(tag, FOLDER + f"cam_{cf}.npz")
    res = {}
    with Pool(4) as pool:
        for nm in names:
            Q = np.array(GUESS[nm], float) + sh
            for a, b in zip(Q[:-1], Q[1:]):
                t = b - a
                r = np.array([-t[2], 0, t[0]])
                r /= np.linalg.norm(r)
                lo, hi = (62, 172) if nm == "RC" else (0, 180)
                sel = lambda v, r=r: lo <= np.degrees(np.arctan2(v["dir"].mean(0)[1], v["dir"].mean(0) @ r)) <= hi
                f = fit_line(
                    tag,
                    L,
                    a,
                    b,
                    half=2.5,
                    Win=4.0,
                    pool=pool,
                    hide=None,
                    sel=sel,
                    top=3,
                    tol=0.4,
                )
                if f is None:
                    print(nm, "too few")
                    continue
                o = f[0]
                res.setdefault(nm, []).append(
                    [dict(P0=q["P0"].tolist(), P1=q["P1"].tolist(), m=q["m"], n=q["n"], res=q["res"]) for q in o]
                )
                print(
                    tag,
                    nm,
                    " | ".join(
                        f"d {(q['P0'][0] + q['P1'][0]) / 2:.1f} h {(q['P0'][1] + q['P1'][1]) / 2:.2f} n "
                        f"{(q['P0'][2] + q['P1'][2]) / 2:.2f} vote {q['m']:.2f} n{q['n']}/{q['N']} res {q['res']:.2f}"
                        for q in o
                    ),
                    flush=True,
                )
    json.dump(res, open(FOLDER + out + ".json", "w"))
