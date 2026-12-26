# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Brightness of the orange along lines on the green ramp. nose_on_ramp.py imports it.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/nose_brightness.py

Input   work/route/crops/ramp_<clip>_<launch>.npz (ramp_crops.py), par.json
Output  a printed example. RAMP_MM are the places along the ramp in mm, 0 is the edge.
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction.tracker import B, Tracker, car_shape

RAMP_MM = np.arange(-70, 40, 0.5)  # nose place d (0 = edge of the ramp)


def lines_on_ramp(l, h0=8.0, nlat=-9.0, hs=np.arange(-4.5, 4.6, 1.5)):
    q = car_shape()
    t = Tracker(l, q, np.ones((1, 1), bool))
    x, y, w, h = np.load(f"route/crops/ramp_{l}_00.npz")["box"]
    out = []
    for dh in hs:
        P = B.E + RAMP_MM[:, None] * B.tR + (3.0 + nlat) * B.n
        P = P.copy()
        P[:, 1] = (
            np.interp(RAMP_MM, [-95, -70, -45, -20, -10, 0, 200], [269.7, 268.6, 267.4, 266.9, 266.5, 266.3, 266.3])
            + h0
            + dh
        )
        p = t.c.px(P) + np.array([t.box[0] - x, t.box[1] - y])
        out.append(p)
    return np.array(out)


def brightness_of_launch(l, i, LN):
    z = np.load(f"route/crops/ramp_{l}_{i:02d}.npz")
    O = z["O"].astype(np.float32)
    bg = np.median(O[:3], 0)
    return np.array(
        [np.mean([map_coordinates(f - bg, [p[:, 1], p[:, 0]], order=1, mode="nearest") for p in LN], 0) for f in O]
    ), int(z["k0"])


if __name__ == "__main__":
    for nl in (-9.0, 9.0):
        LN = lines_on_ramp("B-E-4", nlat=nl)
        print("n offset", nl, "pixels per mm along the ramp (x,y):", np.round((LN[3][160] - LN[3][100]) / 30, 3))
    LN = lines_on_ramp("B-E-4")
    P, k0 = brightness_of_launch("B-E-4", 12, LN)
    print("k0", k0)
    for f in range(4, 14):
        print(k0 + f, " ".join("%3.0f" % v for v in P[f][::6]))
    print("  d ", " ".join("%3.0f" % v for v in RAMP_MM[::6]))
