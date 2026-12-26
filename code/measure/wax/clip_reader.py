"""Reads pictures of the wax clip and holds the start times of the runs. Imported by the other scripts of this folder.

Input   the clip of the wax test (private; ffmpeg reads it)
"""

import subprocess

import numpy as np

from private_data import private_file

PICTURES = 27081  # in the whole clip, 30 for each second of the video, about every fifth is a repeat
# Start of the 34 runs in seconds of the video, read by eye: 11 before the wax, 23 after it. The last one is not
# counted.
RUN_SECONDS = [
    30.3,
    44.8,
    59.1,
    73.5,
    87.9,
    102.4,
    116.9,
    131.5,
    146.9,
    162.3,
    176.7,
    504.1,
    528.0,
    543.5,
    560.0,
    588.1,
    603.5,
    618.2,
    633.8,
    648.7,
    663.7,
    679.0,
    694.3,
    709.4,
    724.3,
    739.4,
    753.9,
    767.8,
    782.5,
    797.0,
    811.5,
    825.7,
    840.3,
    854.7,
]


def pictures(a, n, crop=None, gray=False):
    """n pictures from number a on; crop = left, top, right, bottom"""
    x0, y0, x1, y1 = crop or (0, 0, 1080, 1920)
    w, h = x1 - x0, y1 - y0
    c = 1 if gray else 3
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{max(0, a - 0.5) / 30:.5f}",
            "-i",
            private_file("wax_clip"),
            "-frames:v",
            str(n),
            "-fps_mode",
            "passthrough",
            "-vf",
            f"crop={w}:{h}:{x0}:{y0}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray" if gray else "bgr24",
            "-",
        ],
        capture_output=True,
    ).stdout
    v = np.frombuffer(raw, np.uint8)
    return v.reshape(-1, h, w, c) if c == 3 else v.reshape(-1, h, w)
