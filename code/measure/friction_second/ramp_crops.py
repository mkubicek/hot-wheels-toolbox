# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Pictures of the green ramp in which only the orange of the car is left (red minus green), for every launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/ramp_crops.py <first> <last>

Run it for the launches 0 48 and 48 89.

Input   the four launch clips (private; ffmpeg reads them), work/route/par.json, work/clips/takeoff.json
Output  work/route/crops/ramp_<clip>_<launch>.npz
Time    about 5 minutes for all launches
"""

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction.launch_reader import read_launch
from friction.tracker import LAUNCHES_IN_CLIP, TIMES, B, Tracker, car_shape


def ramp_box(l):
    t = Tracker(l, car_shape(), np.ones((1, 1), bool))
    p = t.c.px(B.at(np.array([662.0])))[0]
    return t.box[0] + int(p[0]) - 100, t.box[1] + int(p[1]) - 70, 170, 120


def crop_one_launch(a):
    l, i = a
    x, y, w, h = ramp_box(l)
    G = read_launch(l, i, (x, y, w, h))[0]
    k0 = int(TIMES[(l, i)]["tn"]) - 7
    g = G[k0 : k0 + 24].astype(np.int16)
    O = np.clip(g[..., 2] - g[..., 1], 0, 255).astype(np.uint8)
    np.savez_compressed(f"route/crops/ramp_{l}_{i:02d}.npz", O=O, k0=k0, box=np.array((x, y, w, h)))
    return l, i, len(O)


if __name__ == "__main__":
    t0 = time.time()
    A = [(l, i) for l in LAUNCH_SECONDS for i in range(LAUNCHES_IN_CLIP[l])]
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with Pool(3) as p:
        R = list(
            p.imap_unordered(
                crop_one_launch, [w for w in A[a:b] if not os.path.exists("route/crops/ramp_%s_%02d.npz" % w)]
            )
        )
    print(len(R), min([r[2] for r in R], default=0), "%.0fs" % (time.time() - t0))
