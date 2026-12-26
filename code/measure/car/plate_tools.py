"""Tools for the calibration by the flat metal base of the car. Imported by the other scripts of this folder.

load() reads the maps of register_frames.py, warp() applies one to points, undistort() takes out the lens. PLATE are 16
places on the base, in pixels of the two reference pictures.
"""

import glob
import json

import numpy as np

np.set_printoptions(precision=3, suppress=True)
FOLDER = "car"
CENTRE = np.array([540.0, 960.0])
# barrel distortion of the phone lens in video mode
LENS = 0.0657


def load(n, mi=40):
    L = sum([json.load(open(f)) for f in sorted(glob.glob(f"{FOLDER}/reg_{n}_*.json"))], [])
    return [(o["i"], o["ok"], np.array(o["H"])) for o in L if o["H"] is not None and o["ok"] >= mi]


def warp(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


def undistort(uv, f, k=LENS):
    a = (uv - CENTRE) / f
    b = a.copy()
    for _ in range(6):
        b = a / (1 + k * (b**2).sum(-1, keepdims=True))
    return b


PLATE = dict(
    c1=np.array(
        [
            (500, 320),
            (640, 320),
            (500, 450),
            (655, 450),
            (590, 560),
            (735, 560),
            (530, 700),
            (735, 700),
            (520, 840),
            (735, 860),
            (480, 900),
            (650, 900),
            (480, 1005),
            (650, 1005),
            (565, 640),
            (620, 780),
        ],
        float,
    ),
    c2=np.array(
        [
            (460, 280),
            (615, 280),
            (465, 400),
            (630, 430),
            (540, 500),
            (710, 510),
            (510, 640),
            (710, 680),
            (500, 800),
            (710, 825),
            (450, 870),
            (630, 870),
            (450, 990),
            (630, 990),
            (560, 600),
            (600, 740),
        ],
        float,
    ),
)
