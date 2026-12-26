# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Reads the clips and turns places in mm into pixels. Nearly all scripts that work with the clips import it.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

camera_of(clip) gives a function that turns points of the toy (mm) into pixels of that clip. in_own_frame(clip, points)
moves points from the frame of A into the frame of the track in the clip. read_frames(clip, second, duration, box) reads
a part of the picture. Started by itself it draws a position-over-time picture of one launch:

    JFD12_PRIVATE=<folder> uv run code/measure/clips/clip_reader.py <clip> <second> <picture.png>

Input   the clip (private; ffmpeg reads it), work/clips/cam2_<clip>.json, work/photos/path.npz, T_B_to_A.npy
Time    about 2 seconds per picture
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()


def camera_of(l):
    c = json.load(open(f"clips/cam2_{l}.json"))
    p, f, k = np.array(c["p"]), c["f"], c["k"]
    R = Ro.from_rotvec(p[:3]).as_matrix()
    return lambda P: (lambda Y: (lambda a: a * (1 + k * (a**2).sum(1))[:, None] * f + [960, 540])(Y[:, :2] / Y[:, 2:]))(
        P @ R.T + p[3:]
    )


def in_own_frame(l, P):
    if l[0] == "A":
        return P
    T = np.linalg.inv(np.load("photos/T_B_to_A.npy"))
    return P @ T[:3, :3].T + T[:3, 3]


def read_frames(l, t0, dur, box):
    x, y, w, h = box
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{t0:.3f}",
            "-i",
            clip_file(l),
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
    v = np.frombuffer(r, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
    d = np.abs(np.diff(v, axis=0)).mean((1, 2, 3))
    return v, d


if __name__ == "__main__":
    l, t0, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    z = np.load("photos/path.npz")
    P = in_own_frame(l, z["P"])
    uv = camera_of(l)(P)
    x0, y0 = (uv.min(0) - [70, 60]).astype(int)
    x1, y1 = (uv.max(0) + [70, 60]).astype(int)
    box = (x0 // 2 * 2, y0 // 2 * 2, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)
    v, d = read_frames(l, t0, 7, box)
    # every fifth picture of the slow motion is a repeat of the one before
    med = np.median(d)
    uniq = np.r_[True, d > 0.35 * med]
    print(
        l,
        "box",
        box,
        len(v),
        "frames, unique",
        uniq.sum(),
        "typical change %.2f, repeats %.2f" % (med, np.percentile(d, 5)),
    )
    v = v[uniq]
    bg = np.median(v, 0)
    D = np.abs(v - bg).max(3)
    D = np.array([cv2.GaussianBlur(q, (0, 0), 1.5) for q in D])
    q = uv - [box[0], box[1]]
    S = np.array([map_coordinates(f, [q[:, 1], q[:, 0]], order=1) for f in D])
    I = np.uint8(np.clip(S * 4, 0, 255))
    I = cv2.resize(I, None, fx=3, fy=4, interpolation=cv2.INTER_NEAREST)
    I = cv2.cvtColor(I, cv2.COLOR_GRAY2BGR)
    for a in range(130, 424, 20):
        x = (a - 124) * 3
        cv2.line(I, (x, 0), (x, 8), (0, 255, 255), 1)
        cv2.putText(I, str(a), (x - 8, 20), 0, 0.38, (0, 255, 255), 1)
    for a in range(0, len(S), 10):
        cv2.putText(I, str(a), (2, a * 4 + 4), 0, 0.33, (0, 255, 0), 1)
    cv2.putText(I, f"{l} {t0}", (300, 40), 0, 0.6, (0, 200, 255), 2)
    cv2.imwrite(out, I)
