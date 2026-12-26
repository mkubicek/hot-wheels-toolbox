"""Pictures of jump 3 and the frame of the jump. Imported by the other scripts of this folder.

Input   work/jump3_clips/cache/<clip>_<launch>.mkv and .npz (cut_launches.py), work/clips/takeoff.json
        (clips/read_times.py)

A place on the jump has three numbers in mm: d along the take-off direction from the edge of the green ramp, h the
height, n sideways (minus is the side of the camera). Time counts in real pictures, 1/120 s each. 1 mm per picture is
0.12 m/s.
"""

import json

import cv2
import numpy as np

cv2.setNumThreads(1)
FOLDER = "jump3_clips/"
CACHE = FOLDER + "cache/"
launch_rows = json.load(open("clips/takeoff.json"))
LAUNCHES = {(r["clip"], r["i"]): r for r in launch_rows}
KEYS = [(r["clip"], r["i"]) for r in launch_rows]
EDGE = np.array([-107.0, 0, -71.7])
FORWARD = np.array([-0.869, 0, 0.495])
FORWARD /= np.linalg.norm(FORWARD)
SIDEWAYS = np.array([-FORWARD[2], 0, FORWARD[0]])
UP = np.array([0, 1.0, 0])


def point_at(d, h, b=0.0):
    d, h, b = np.broadcast_arrays(np.asarray(d, float), np.asarray(h, float), np.asarray(b, float))
    return EDGE + d[..., None] * FORWARD + b[..., None] * SIDEWAYS + h[..., None] * UP


def read_launch(l, i):
    """-> frames (n,H,W,3) BGR uint8, background BGR, k0 (number of the first frame on the on_ clock), window"""
    z = np.load(CACHE + f"{l}_{i:02d}.npz")
    X, Y, W, H = z["win"]
    cap = cv2.VideoCapture(CACHE + f"{l}_{i:02d}.mkv")
    v = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        v.append(f)
    v = np.array(v)
    bg = cv2.cvtColor(z["bg"].reshape(H * 3 // 2, W), cv2.COLOR_YUV2BGR_I420)
    return v, bg, int(z["k0"]), (int(X), int(Y), int(W), int(H))
