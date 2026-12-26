"""Cameras of the photos in the frame of jump 3. Imported by the other scripts of this folder.

Input   photos_A/, photos_B/ with shots.json (private), work/photos/cal_A.json, cal_B.json, T_B_to_A.npy

A place has three numbers in mm: d along the take-off direction, h the height, n sideways. The cameras of photos/ are
only the start here. match_points.py and bundle_adjustment.py find them again with own code.
"""

import json
import os

from private_data import photo_folder

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

cv2.setNumThreads(1)
from PIL import Image, ImageOps

FOLDER = "jump3_photos_second/"
# pixels, from the 26 mm lens of the phone, times a correction from the first fit
FOCAL_LENGTH = 26 / 43.2666 * 5040 * 1.0192
EDGE = np.array([-107.0, 0.0, -71.7])
FORWARD = np.array([-0.869, 0, 0.495])
FORWARD /= np.linalg.norm(FORWARD)
UP = np.array([0, 1.0, 0])
SIDEWAYS = np.array([-0.495, 0, -0.869])
SIDEWAYS /= np.linalg.norm(SIDEWAYS)
AXES = np.stack([FORWARD, UP, SIDEWAYS])  # rows: d,h,n axes;  local = AX@(X-ORG)
B_TO_A = np.load("photos/T_B_to_A.npy")
SBA = float(np.cbrt(np.linalg.det(B_TO_A[:3, :3])))
RBA = B_TO_A[:3, :3] / SBA
tBA = B_TO_A[:3, 3]


def to_local(X):
    return (np.asarray(X, float) - EDGE) @ AXES.T


def to_world(q):
    return np.asarray(q, float) @ AXES + EDGE


class Camera:
    """x_cam = R q + t, q=(d,h,n) in the common frame (A's mm)"""

    def __init__(s, tag, i, R, t, f, k, c, file):
        s.tag, s.id, s.R, s.t, s.f, s.k, s.c, s.file = tag, i, R, t, f, k, c, file
        s.C = -R.T @ t

    def px(s, q):
        q = np.asarray(q, float)
        X = q.reshape(-1, 3) @ s.R.T + s.t
        a = X[:, :2] / X[:, 2:3]
        r = (a * a).sum(1, keepdims=True)
        return (a * (1 + s.k[0] * r + s.k[1] * r * r) * s.f + s.c).reshape(q.shape[:-1] + (2,))

    def z(s, q):
        q = np.asarray(q, float)
        return (q.reshape(-1, 3) @ s.R.T + s.t)[:, 2].reshape(q.shape[:-1])

    def ray(s, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        b = (uv - s.c) / s.f
        a = b.copy()
        for _ in range(20):
            r = (a * a).sum(1, keepdims=True)
            a = b / (1 + s.k[0] * r + s.k[1] * r * r)
        v = np.c_[a, np.ones(len(a))] @ s.R
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def first_cameras(tag, cal=None):
    cal = json.load(open(cal or f"photos/cal_{tag}.json"))
    sh = {s["id"]: s for s in json.load(open(photo_folder(tag) + "shots.json"))["shots"]}
    out = {}
    for i, c in cal.items():
        T = np.array(c["T"])
        R, t = T[:, :3], T[:, 3]
        # photos of B: X_A = SBA RBA X_B + tBA, so x_cam * SBA = R RBA^T (X_A - tBA) + SBA t
        if tag == "B":
            t = SBA * t - R @ RBA.T @ tBA
            R = R @ RBA.T
        # to local coordinates: X_A = AX^T q + ORG
        out[i] = Camera(
            tag,
            i,
            R @ AXES.T,
            R @ EDGE + t,
            FOCAL_LENGTH * np.exp(c["g"]),
            np.array(c["k"]),
            np.array([1512.0, 2016.0]) + np.array(c["s"]),
            photo_folder(tag) + sh[i]["file"],
        )
        out[i].sharp = sh[i]["sharp"]
        out[i].n = c["n"]
        out[i].use = sh[i]["use"]
    return out


_photos = {}


def read_photo(c):
    if c.file not in _photos:
        if len(_photos) > 6:
            _photos.pop(next(iter(_photos)))
        im = np.asarray(ImageOps.exif_transpose(Image.open(c.file)).convert("RGB"))
        if im.shape[1] != 3024:
            im = cv2.resize(im, (3024, 4032), interpolation=cv2.INTER_AREA)
        _photos[c.file] = im
    return _photos[c.file]
