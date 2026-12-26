# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Finds the car as a coloured spot in every real picture of the upper bend.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/car_spot.py 0 34

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz. The two numbers: first run, last run
        + 1.
Output  work/wax_second/timer/trk/c<run>.npz: number of the picture, centre, frame and size of the spot. About 2
        minutes.

Nothing of the 3D model is used here. mean_way.py makes the mean way of the car in the picture from it.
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

# the part of the picture with the upper bend: left, top, right, bottom
crop = (400, 430, 1080, 730)


def redder_than_before(v, bg):
    d = v.astype(np.float32) - bg
    return d[..., 2] - d[..., 1]


def find_spot(run, c0, c1):
    v, b = run_pictures(run, c0, c1, crop)
    # the empty road: pictures before the car comes and after it has gone
    bg = np.median(np.concatenate([v[:8], v[-12:]]).astype(np.float32), axis=0)
    out = []
    for i in range(len(v)):
        q = redder_than_before(v[i], bg)
        q = cv2.GaussianBlur(q, (3, 3), 0)
        m = (q > 25).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cn = cv2.connectedComponentsWithStats(m)
        if n < 2:
            out.append((i + c0,) + (np.nan,) * 7)
            continue
        k = np.argmax(st[1:, 4]) + 1
        w = np.where(lab == k, q, 0)
        ys, xs = np.nonzero(lab == k)
        ww = w[ys, xs]
        out.append(
            (
                i + c0,
                (xs * ww).sum() / ww.sum() + crop[0],
                (ys * ww).sum() / ww.sum() + crop[1],
                st[k, 0] + crop[0],
                st[k, 0] + st[k, 2] + crop[0],
                st[k, 1] + crop[1],
                st[k, 1] + st[k, 3] + crop[1],
                st[k, 4],
            )
        )
    return np.array(out, float), b


if __name__ == "__main__":
    for r in range(int(sys.argv[1]), int(sys.argv[2])):
        t = time.time()
        o, b = find_spot(r, c0=20, c1=150)
        np.savez(FOLDER + f"trk/c{r:02d}.npz", o=o, b=b)
        print(r, round(time.time() - t, 1), flush=True)
