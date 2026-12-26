# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Finds the pictures in which the car crosses the open place in front of the starter after a lap (clips of track B).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/return_frames.py

Input   clip3.*, clip4.* (private; ffmpeg reads them), clips/launch_list.py
Output  work/car/ret.pkl
Time    about 20 seconds with 4 processes
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor as PP
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS as LT
from clips.launch_list import SCORES as SC

cv2.setNumThreads(1)
# window of the picture: left, top, width, height
X0, Y0, WX, HY = 1130, 890, 330, 100


def pictures_of_launch(a):
    l, i, t0, o = a
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{t0 + 10:.3f}",
            "-i",
            clip_file(l),
            "-t",
            "8",
            "-vf",
            f"crop={WX}:{HY}:{X0}:{Y0}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        capture_output=True,
    ).stdout
    v = np.frombuffer(r, np.uint8).reshape(-1, HY, WX, 3)
    bg = np.median(v, 0)
    d = np.abs(v.astype(np.float32) - bg)[..., :2].mean(3)
    act = (d[:, 35:75] > 22).sum(1) > 5  # columns touched by the car
    out = []
    for n in range(len(v)):
        x = np.flatnonzero(act[n])
        if len(x) > 60 and x[-1] - x[0] < 150:
            out.append((n, X0 + x[0], X0 + x[-1]))
    return l, i, o, t0, out


if __name__ == "__main__":
    J = [
        (l, i, float(t), SC[l].replace(" ", "")[i])
        for l in ("B-D-3", "B-E-4")
        for i, t in enumerate(LT[l].replace("|", " ").split())
    ]
    J = [j for j in J if j[3] in "RY"]
    res = []
    with PP(4) as ex:
        for l, i, o, t0, out in ex.map(pictures_of_launch, J):
            print(
                l,
                i,
                o,
                "frames with a whole car:",
                " ".join("%.2f:%d-%d" % (t0 + 10 + n / 30, a, b) for n, a, b in out)[:420],
            )
            res.append((l, i, o, t0, out))
    import pickle

    pickle.dump(res, open("car/ret.pkl", "wb"))
