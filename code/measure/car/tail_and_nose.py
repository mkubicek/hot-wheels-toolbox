# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""RESULT: length of the car. Place and height of tail and nose from the parallax between the pictures from below.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/tail_and_nose.py

Input   underside_crops.py with its files
Output  work/car/tailtri3.pkl; for 13 lines along each car: place and height of the outermost point, in plate units
Time    about 20 seconds

A point above the base plate seems to move against the plate when the camera moves. The size of this movement gives its
height.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from car.underside_crops import CAMERA_AT, FOLDER, crops


def to_lab(im):
    return cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.0).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def outermost_edge(
    x, o, zz, z0, side, bgx, fr=0.5, wz=0.25, inn=(0.3, 1.2)
):  # outermost crossing; side -1 = tail (background at small x), +1 = nose
    m = np.abs(zz - z0) <= wz
    p = to_lab(o)[:, m].mean(1)
    bg = np.median(p[(x >= bgx[0]) & (x <= bgx[1])], 0)
    d = np.linalg.norm((p - bg) * [0.5, 1, 1], axis=1)
    order = np.arange(len(x)) if side < 0 else np.arange(len(x))[::-1]
    d = d[order]
    X = x[order]
    hi = np.percentile(d, 90)
    i = np.flatnonzero(d > 0.35 * hi)
    if len(i) == 0:
        return np.nan
    i = i[0]
    for _ in range(3):
        a, b = i + int(inn[0] / 0.05), i + int(inn[1] / 0.05)
        pl = np.median(d[a:b])
        q = np.flatnonzero(d > fr * pl)
        if len(q) == 0:
            return np.nan
        i = q[0]
    return X[i - 1] + (fr * pl - d[i - 1]) / (d[i] - d[i - 1]) * (X[i] - X[i - 1]) if i > 0 else np.nan


def place_and_height(xa, C, y0=2.3):
    ok = np.isfinite(xa)
    xa, C = xa[ok], C[ok]
    w = np.abs(xa - np.median(xa)) < max(3 * 1.4826 * np.median(np.abs(xa - np.median(xa))), 0.4)
    for _ in range(6):
        A = np.c_[np.ones(w.sum()), C[w, 0]]
        b = np.linalg.lstsq(A, xa[w], rcond=None)[0]
        r = xa - np.c_[np.ones(len(xa)), C[:, 0]] @ b
        sg = max(1.4826 * np.median(np.abs(r[w] - np.median(r[w]))), 0.03)
        w2 = np.abs(r - np.median(r[w])) < 3 * sg
        if (w2 == w).all() or w2.sum() < 8:
            break
        w = w2
    fn = lambda v: v[0] + (v[0] - C[w, 0]) * (y0 - v[1]) / (v[1] - C[w, 1]) - xa[w]
    s = least_squares(fn, [np.median(xa[w]), 3.0])
    r = fn(s.x)
    cov = np.linalg.inv(s.jac.T @ s.jac) * max((r**2).mean(), 0.03**2)
    return s.x, np.sqrt(np.diag(cov)), np.sqrt((r**2).mean()), w.sum(), ok.sum(), b, (xa[w], C[w])


if __name__ == "__main__":
    D = {}
    for q in (0, 1):
        x, zz, o = crops(q, (-20, -6), (-16, 16), 2.3)
        D[q, "tail"] = (x, zz, o)
        x, zz, o = crops(q, (50, 66), (-16, 16), 2.3)
        D[q, "nose"] = (x, zz, o)
    RESULTS = {}
    for part, side, bg in (("tail", -1, (-19.5, -16.5)), ("nose", 1, (62, 65.5))):
        for q in (0, 1):
            x, zz, o = D[q, part]
            js = sorted(o)
            for z0 in range(-12, 13, 2):
                xa = np.array([outermost_edge(x, o[j], zz, z0, side, bg) for j in js])
                C = CAMERA_AT[js]
                if np.isfinite(xa).sum() < 8:
                    continue
                v, sd, rms, n, no, b, raw = place_and_height(xa, C)
                RESULTS[part, q, z0] = (v, sd, rms, n, raw)
                print(
                    part,
                    "C%d" % (q + 1),
                    "z=%3d: apparent %.2f -> x %.2f+-%.2f, height above plate %.1f+-%.1f, rms %.3f, n %d of %d | "
                    "slope dx/dcam %.4f"
                    % (z0, np.nanmedian(xa), *[a for t in zip(v, sd) for a in t], rms, n, no, b[1]),
                )
    import pickle

    pickle.dump(RESULTS, open(FOLDER + "tailtri3.pkl", "wb"))
    for q in (0, 1):
        xa, C = RESULTS["nose", q, 0][4]
        o = np.argsort(C[:, 0])
        print(
            "nose C%d camera x, apparent x:" % (q + 1),
            " ".join("%.0f:%.2f" % (a, b) for a, b in zip(C[o, 0][::3], xa[o][::3])),
        )
