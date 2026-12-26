# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Finds the jolt of the lower road when the car lands on it. It gives the time of the first touch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/road_kick.py

Input   work/jump3_clips/cache/, bgshift.json
Output  work/jump3_clips/wall.npz: shift of the blue wall in every picture, and of the rest of the picture beside it;
        a table of medians per group
Time    about 20 seconds

How: the wall of the lower road jumps down by a fraction of a pixel when the car hits the road. The shake of the
camera is measured on parts of the track that the car does not touch and is taken off.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER, KEYS, LAUNCHES, read_launch
from jump3_clips.picture_shift import find_shift
from jump3_clips.simple_car import CLIP_FIX, LAUNCH_SHIFT

WALL_EDGE = dict(
    A=[(249.2, 152), (227.5, 157.9), (200, 163.3), (170, 171.2), (150, 175.6)],
    B=[(246.5, 149.6), (225.6, 156.2), (200, 163.2), (167.5, 170.4), (150, 174.3)],
)


def wall_of_launch(key):
    l, i = key
    v, bg, k0, win = read_launch(l, i)
    n0 = int(round(LAUNCHES[key]["tn"]))
    s = CLIP_FIX[l] + np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    m = np.zeros((220, 340), np.uint8)
    cv2.polylines(m, [np.int32(np.round((np.array(WALL_EDGE[l[0]]) + s - 0.5) * 16))], False, 1, 11, shift=4)
    m = m > 0
    m2 = np.zeros((220, 340), np.uint8)
    xs = 248.8 if l[0] == "A" else 245.6
    cv2.line(m2, (int(xs + s[0]), 128), (int(xs + s[0]), 150), 1, 9)
    m2 = m2 > 0
    G = _g2(bg)
    out = []
    # reference for the rest of the picture: far green arm + dark structure on the left (not touched by the car): x<115
    far = np.zeros((220, 340), bool)
    far[20:210, 8:100] = True
    far[130:190, 60:100] = False
    for k in range(-10, 60):
        if not (0 <= n0 + k - k0 < len(v)):
            continue
        f = _g2(v[n0 + k - k0])
        a = find_shift(G, f, m | m2, it=6)
        D = np.abs(v[n0 + k - k0].astype(int) - bg.astype(int)).max(2)
        b = find_shift(G, f, far & (cv2.dilate((D > 60).astype(np.uint8), np.ones((9, 9))) == 0), it=6)
        out.append((k, *a, *b))
    return key, np.array(out)


_g2 = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
if __name__ == "__main__":
    with Pool(4) as p:
        R = dict(p.map(wall_of_launch, KEYS, chunksize=4))
    np.savez(FOLDER + "wall.npz", **{f"{k[0]}_{k[1]:02d}": a for k, a in R.items()})
    np.set_printoptions(linewidth=230, suppress=True, precision=2)
    for g in (("A", "C2"), ("B", "C2"), ("A", "C1"), ("B", "C1")):
        K = [k for k in KEYS if k[0][0] == g[0] and LAUNCHES[k]["car"] == g[1] and k != ("A-D-1", 11)]
        T = np.full((len(K), 70, 2), np.nan)
        for j, k in enumerate(K):
            a = R[k]
            base = np.median(a[a[:, 0] < 4][:, 1:3] - a[a[:, 0] < 4][:, 3:5], 0)
            for r in a:
                T[j, int(r[0]) + 10] = r[1:3] - r[3:5] - base
        print(g, len(K), "vertical shift of the wall in px (+ = down), median over launches")
        print("k ", np.arange(5, 40))
        print("dy", np.nanmedian(T[:, 15:50, 1], 0))
        print("dx", np.nanmedian(T[:, 15:50, 0], 0))
