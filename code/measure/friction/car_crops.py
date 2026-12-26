# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Cuts the piece from jump 2 to the landing after jump 3 out of the clips and keeps only what changes: the car.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/car_crops.py <first> <last>

Run it for the launches 0 30, 30 60 and 60 89.

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, the driving lines
Output  work/route/crops/<clip>_<launch>.npz: change against the empty track, pictures 50 to 151, and the box
Time    about 1 minute for all launches
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.bend_strips import driving_lines
from clips.clip_reader import camera_of, in_own_frame
from clips.launch_list import LAUNCH_SECONDS, SCORES
from clips.lower_road_strips import lower_line
from friction.launch_reader import read_launch


def box_of_clip(l):
    (u1, P1), (s2, P2), (u3, P3) = driving_lines()
    s, P = lower_line()
    c = camera_of(l)
    al = np.concatenate([c(in_own_frame(l, Q)) for Q in (P1, P2, P3[u3 <= 64], P[:56])])
    x0, y0 = (al.min(0) - [34, 40]).astype(int)
    x1, y1 = (al.max(0) + [34, 30]).astype(int)
    return int(x0 // 2 * 2), int(y0 // 2 * 2), int((x1 - x0) // 2 * 2), int((y1 - y0) // 2 * 2)


def crop_one_launch(a):
    l, i = a
    b = box_of_clip(l)
    v, rep, d = read_launch(l, i, b, dur=8.6)
    # the first 45 pictures show the empty track
    bg = np.median(v[:45], 0).astype(np.float32)
    f = v[50:152].astype(np.float32)
    df = f - bg
    D = np.abs(df).max(3)
    D = D.clip(0, 255)
    D[D < 12] = 0
    np.savez_compressed(f"route/crops/{l}_{i:02d}.npz", D=D.astype(np.uint8), box=np.array(b))
    (np.save(f"route/crops/bg_{l}.npy", bg.astype(np.uint8)) if i == 14 else 0)
    return a, b, len(v)


if __name__ == "__main__":
    os.makedirs("route/crops", exist_ok=True)
    L = [(l, i) for l in LAUNCH_SECONDS for i in range(len(SCORES[l].replace(" ", "")))]
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with Pool(4) as p:
        R = p.map(crop_one_launch, L[a:b], chunksize=1)
    print(len(R), set(r[1] for r in R), set(r[2] for r in R))
