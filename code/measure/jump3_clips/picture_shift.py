# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Shift of every launch's picture against the picture the camera was fitted on. The tripod moves a little.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/picture_shift.py

Input   work/jump3_clips/cache/ (cut_launches.py), work/clips/still_<clip>.png
Output  work/jump3_clips/bgshift.json: shift in pixels for every launch
Time    about 10 seconds
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import KEYS, read_launch


def find_shift(ref, im, mask, it=6):
    """translation (dx,dy) such that im(x+d)=ref(x), robust"""
    r = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 1.0)
    g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.0)
    H, W = r.shape
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3) / 8
    d = np.zeros(2)
    m = mask & (np.hypot(gx, gy) > 3)
    for _ in range(it):
        M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
        w = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        e = (r - w)[m]
        A = np.c_[gx[m], gy[m]]
        s = 1.4826 * np.median(np.abs(e - np.median(e))) + 1
        wt = 1 / (1 + (e / (2 * s)) ** 2)
        d += np.linalg.solve((A * wt[:, None]).T @ A, (A * wt[:, None]).T @ e)
    return d


def shift_of_launch(a):
    l, i = a
    v, bg, k0, (X, Y, W, H) = read_launch(l, i)
    st = cv2.imread(f"clips/still_{l}.png", 0)[Y : Y + H, X : X + W]
    m = np.ones((H, W), bool)
    m[:8] = m[-8:] = False
    m[:, :8] = m[:, -8:] = False
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    D = np.abs(v.astype(np.int16) - bg.astype(np.int16)).max(3)
    fr = (D > 70).mean((1, 2))
    return l, i, find_shift(st, g, m), fr.max(), int(fr.argmax()) + k0, len(v)


if __name__ == "__main__":
    with Pool(4) as p:
        R = p.map(shift_of_launch, KEYS, chunksize=4)
    for r in R:
        if r[3] > 0.1:
            print("odd frames:", r)
    for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4"):
        s = np.array([r[2] for r in R if r[0] == l])
        print(l, "dx", s[:, 0].round(2).tolist())
        print("     dy", s[:, 1].round(2).tolist())
    json.dump({f"{r[0]}_{r[1]:02d}": r[2].tolist() for r in R}, open("jump3_clips/bgshift.json", "w"))
