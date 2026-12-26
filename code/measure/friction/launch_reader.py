"""Reads the real pictures of one launch, cut out of the clip. Not a script of its own, other scripts import it.

read_launch(clip, launch, box) starts 0.6 seconds of video before the launch mark. It takes out the pictures that the
slow motion shows twice and gives back the real ones (120 per second).
"""

import subprocess

import cv2
import numpy as np

from clips.bend_strips import repeated_frames
from clips.launch_list import LAUNCH_SECONDS
from private_data import clip_file

cv2.setNumThreads(1)

LAUNCH_MARKS = {l: [float(t) for t in LAUNCH_SECONDS[l].replace("|", " ").split()] for l in LAUNCH_SECONDS}


def read_launch(l, i, box, dur=12.6, pre=0.6):
    x, y, w, h = box
    t0 = LAUNCH_MARKS[l][i]
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{t0 - pre:.3f}",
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
    v = np.frombuffer(r, np.uint8).reshape(-1, h, w, 3)
    d = np.array([np.abs(v[k + 1, ::2, ::2].astype(np.int16) - v[k, ::2, ::2]).mean() for k in range(len(v) - 1)])
    rep, q = repeated_frames(d)
    return v[~rep], rep, d
