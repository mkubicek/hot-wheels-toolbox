# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Rolls the road out into a straight strip and adds up the change of the picture across the road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/unroll_road.py 0 34

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz, work/wax_second/timer/mean_way.npy.
        The two numbers: first run, last run + 1.
Output  work/wax_second/timer/kym/k<run>.npz: Kq, Kr, Kc [real picture, place on the way]. About 1 minute.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax_second.run_pictures import FOLDER, run_pictures

WAY = np.load(FOLDER + "mean_way.npy")
DIRECTION = np.gradient(WAY, axis=0)
DIRECTION /= np.hypot(DIRECTION[:, 0], DIRECTION[:, 1])[:, None]
k = np.ones(21) / 21
SMOOTH_DIRECTION = np.c_[
    np.convolve(np.pad(DIRECTION[:, 0], 10, "edge"), k, "valid"),
    np.convolve(np.pad(DIRECTION[:, 1], 10, "edge"), k, "valid"),
]
SMOOTH_DIRECTION /= np.hypot(SMOOTH_DIRECTION[:, 0], SMOOTH_DIRECTION[:, 1])[:, None]
SIDEWAYS = np.c_[-SMOOTH_DIRECTION[:, 1], SMOOTH_DIRECTION[:, 0]]
crop = (400, 430, 1080, 730)
# 26 pixels to each side of the way
OFFSETS = np.arange(-26, 27)
MX = (WAY[:, 0][:, None] + SIDEWAYS[:, 0][:, None] * OFFSETS - crop[0]).astype(np.float32)
MY = (WAY[:, 1][:, None] + SIDEWAYS[:, 1][:, None] * OFFSETS - crop[1]).astype(np.float32)


def unroll(img):
    return cv2.remap(img, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # [s,n,3]


if __name__ == "__main__":
    for r in range(int(sys.argv[1]), int(sys.argv[2])):
        t = time.time()
        c0, c1 = 24, 128
        v, b = run_pictures(r, c0, c1, crop)
        bg = np.median(np.concatenate([v[:6], v[-14:]]).astype(np.float32), axis=0)
        ub = unroll(bg)
        U = np.stack([unroll(x.astype(np.float32)) - ub for x in v])  # [t,s,n,3] differences
        q = U[..., 2] - U[..., 1]
        # three measures of the car: redder than green, share of the road that is covered, redder than before
        Kq = np.clip(q - 15, 0, None).sum(2)
        cov = np.clip((np.maximum(q, U[..., 2] * 0.8) - 12) / 45, 0, 1)
        Kc = cov.sum(2)
        Kr = np.clip(U[..., 2] - 20, 0, None).sum(2)
        np.savez_compressed(
            FOLDER + f"kym/k{r:02d}.npz",
            Kc=Kc.astype(np.float32),
            Kq=Kq.astype(np.float32),
            Kr=Kr.astype(np.float32),
            c0=c0,
            b=b,
        )
        print(r, round(time.time() - t, 1), flush=True)
