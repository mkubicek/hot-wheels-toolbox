# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""How much every picture of the wax clip differs from the picture before it. A repeated picture shows almost no change.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/picture_changes.py

Input   the clip of the wax test (private; ffmpeg reads it)
Output  work/wax/picture_changes_0.npy, _1.npy, _2.npy (three thirds of the clip). Takes about 2 minutes.
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()

from wax.clip_reader import PICTURES

cv2.setNumThreads(1)
W, H = 270, 480

for part in range(3):
    first, last = PICTURES * part // 3, PICTURES * (part + 1) // 3
    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{max(0, first - 0.5) / 30:.5f}", "-i", private_file("wax_clip")]
        + [
            "-frames:v",
            str(last - first + 1),
            "-vf",
            f"scale={W}:{H}:flags=area",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        stdout=subprocess.PIPE,
        bufsize=W * H * 64,
    )
    before = None
    change = []
    while True:
        raw = reader.stdout.read(W * H)
        if len(raw) < W * H:
            break
        picture = np.frombuffer(raw, np.uint8).reshape(H, W)
        if before is not None:
            change.append(cv2.mean(cv2.absdiff(picture, before))[0])
        before = picture
    np.save(f"wax/picture_changes_{part}.npy", np.array(change, np.float32))
    print("part", part, len(change), "changes")
