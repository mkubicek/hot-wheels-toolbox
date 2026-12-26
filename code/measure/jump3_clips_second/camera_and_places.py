"""Camera of the launch clips, places near jump 3, and a reader for the clips. Imported by the other scripts of this
folder.

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, work/photos/T_B_to_A.npy

A place has three numbers in mm: d along the take-off direction, h the height, n sideways (plus is the far side).
"""

import json
import subprocess

import cv2
import numpy as np

from private_data import clip_file

FOLDER = "jump3_clips_second/"
LAUNCH_SECONDS = {
    "A-D-1": "50.7 78.5 101.1 122.9 143.3 172.1 218.4 256.7 288.2 316.1 374.0 402.3 431.6 455.8 483.7 505.4 529.7 "
    "562.8 590.8 629.2 651.5",
    "A-E-2": "43.9 65.8 87.5 129.3 151.0 171.0 192.9 230.1 259.6 289.5 359.4 383.1 406.6 427.3 447.3 467.4 487.7 "
    "513.0 533.6 554.4 576.3",
    "B-D-3": "50.3 70.6 91.6 112.8 133.0 160.2 187.3 214.6 236.7 259.3 280.9 342.1 358.2 375.2 408.7 425.2 446.1 "
    "461.2 478.1 504.7 527.1 546.6",
    "B-E-4": "46.0 64.0 86.6 103.3 125.1 148.0 169.8 191.9 223.5 245.3 267.0 304.8 379.6 395.2 411.3 426.3 441.6 "
    "459.5 475.7 497.8 512.3 527.6 543.8 559.9 575.6",
}
LAUNCH_SECONDS = {k: [float(x) for x in v.split()] for k, v in LAUNCH_SECONDS.items()}
EDGE = np.array([-107.0, 0.0, -71.7])
FORWARD = np.array([-0.869, 0.0, 0.495])
SIDEWAYS = np.array([-0.495, 0.0, -0.869])
UP = np.array([0, 1.0, 0])


def world(d, h, n):
    d, h, n = np.broadcast_arrays(np.asarray(d, float), np.asarray(h, float), np.asarray(n, float))
    return EDGE + d[..., None] * FORWARD + n[..., None] * SIDEWAYS + h[..., None] * UP


B_TO_A = np.load("photos/T_B_to_A.npy")
A_TO_B = np.linalg.inv(B_TO_A)


class Camera:
    def __init__(s, clip, p=None):
        c = json.load(open(f"clips/cam2_{clip}.json"))
        s.clip = clip
        s.p = np.array(c["p"] if p is None else p, float)
        s.f = c["f"]
        s.k = c["k"]
        s.R = cv2.Rodrigues(s.p[:3])[0]
        s.t = s.p[3:]

    def own(s, P):  # track A frame -> frame of the clip's own track
        return P if s.clip[0] == "A" else P @ A_TO_B[:3, :3].T + A_TO_B[:3, 3]

    def px(s, P):  # points in A's frame -> pixel
        P = np.asarray(P, float)
        q = s.own(P.reshape(-1, 3)) @ s.R.T + s.t
        a = q[:, :2] / q[:, 2:]
        a = a * (1 + s.k * (a**2).sum(1))[:, None] * s.f + [960, 540]
        return a.reshape(P.shape[:-1] + (2,))

    def dhn(s, d, h, n):
        return s.px(world(d, h, n))


def read_clip(clip, t, dur, box):
    x, y, w, h = box
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-ss",
            f"{t:.3f}",
            "-i",
            clip_file(clip),
            "-t",
            f"{dur}",
            "-vf",
            f"crop={w}:{h}:{x}:{y}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        capture_output=True,
    ).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, h, w, 3)
