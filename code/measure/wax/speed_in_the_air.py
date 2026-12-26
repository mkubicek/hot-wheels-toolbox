# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Speed of the car in the air before the upper bend (jump 2), only from the picture, as a check of the launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/speed_in_the_air.py

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz, masks_before.npz, work/wax/f3/
Output  work/wax/air.npz: v = speed in pixels per real picture for every run. Takes about 2 minutes.

One outline of the car is moved freely over the picture. The road and the camera play no part in it.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.clip_reader import pictures
from wax.place_in_pictures import load_outlines

cv2.setNumThreads(1)

ck = np.load("wax/clock.npz")
real, clk = ck["real"], ck["clk"]
X0, Y0, X1, Y1 = 500, 430, 860, 660
R = {}
K = load_outlines("before")
q = int(np.abs(K["g"] - 1590).argmin())
x0, y0, x1, y1 = K["box"][q]
M = K["M"][K["off"][q] : K["off"][q + 1]].reshape(y1 - y0, x1 - x0).astype(np.float32)
M = cv2.GaussianBlur(M, (0, 0), 1.5)
tp = M - M.mean()
for j in range(34):
    f3 = np.load(f"wax/f3/{j:02d}.npz")
    kk = np.interp(1600, f3["s"][(f3["s"] > 1480) & (f3["s"] < 1800)], f3["k"][(f3["s"] > 1480) & (f3["s"] < 1800)])
    a = int(np.searchsorted(clk, kk - 9))
    v = pictures(a, 28, (X0, Y0, X1, Y1)).astype(np.int16)
    bg = np.median(pictures(max(0, a - 300), 200, (X0, Y0, X1, Y1))[::13], 0).astype(np.int16)
    o = []
    for i in range(len(v)):
        if not real[a + i]:
            continue
        D = np.minimum(np.abs(v[i] - bg).max(2), 70).astype(np.float32) / 70
        D[:, :] = cv2.GaussianBlur(D, (0, 0), 1.5)
        r = cv2.matchTemplate(D, tp, cv2.TM_CCORR)
        _, m, _, (u, h) = cv2.minMaxLoc(r)
        if 0 < u < r.shape[1] - 1 and 0 < h < r.shape[0] - 1:
            du = 0.5 * (r[h, u - 1] - r[h, u + 1]) / (r[h, u - 1] - 2 * r[h, u] + r[h, u + 1])
            dh = 0.5 * (r[h - 1, u] - r[h + 1, u]) / (r[h - 1, u] - 2 * r[h, u] + r[h + 1, u])
            o.append((clk[a + i], X0 + u + du + tp.shape[1] / 2, Y0 + h + dh + tp.shape[0] / 2, m / (tp**2).sum()))
    R[j] = np.array(o)

v = np.full(34, np.nan)
for j in range(34):
    o = R[j]
    m = (o[:, 1] > 575) & (o[:, 1] < 745) & (o[:, 3] > 0.35)
    if j == 11:  # the picture is less clear in this run: only the good matches count, but at every place
        m = o[:, 3] > 0.45
    if m.sum() >= 3:
        v[j] = np.polyfit(o[m, 0], o[m, 1], 1)[0]
np.savez("wax/air.npz", v=v)
print("pixels per real picture", np.round(v, 2).tolist())
