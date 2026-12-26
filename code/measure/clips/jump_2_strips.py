# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Flat strips along jump 2 and the upper bend, in which nose and tail of the car can be seen in every picture.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/jump_2_strips.py

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, work/photos/path.npz,
        p6_loop_end_Ax.json
Output  work/clips/ns_<clip>_<launch>.npz
Time    about 10 seconds with 9 processes
"""

import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from clips.bend_strips import driving_lines, repeated_frames
from clips.clip_reader import camera_of, in_own_frame
from clips.launch_list import LAUNCH_SECONDS

PRE = 0.6
LEN = 5.8
PLACES = np.arange(-45, 150, 1.0)
HEIGHTS_JUMP = np.arange(-26, 27, 2.0)
HEIGHTS_BEND = np.arange(-12, 31, 2.0)


def strips_of_one_launch(a):
    l, i, t0 = a
    c = camera_of(l)
    (u1, P1), (s2, P2), _ = driving_lines()
    PA = np.c_[[np.interp(PLACES, u1, P1[:, k]) for k in range(3)]].T
    sg = np.arange(0, s2[-1], 1.0)
    PB = np.c_[[np.interp(sg, s2, P2[:, k]) for k in range(3)]].T
    W = {
        k: np.array([c(in_own_frame(l, P + [0, h, 0])) for h in H])
        for k, P, H in (("air", PA, HEIGHTS_JUMP), ("bend", PB, HEIGHTS_BEND))
    }
    al = np.concatenate([w.reshape(-1, 2) for w in W.values()])
    x0, y0 = np.maximum((al.min(0) - 10).astype(int), 0)
    x1, y1 = np.minimum((al.max(0) + 10).astype(int), [1920, 1080])
    x, y, w, h = (int(x0 // 2 * 2), int(y0 // 2 * 2), int((x1 - x0) // 2 * 2), int((y1 - y0) // 2 * 2))
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{t0 - PRE:.3f}",
            "-i",
            clip_file(l),
            "-t",
            f"{LEN}",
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
    v = v[~rep]
    bg = np.median(v, 0).astype(np.float32)
    out = {k: [] for k in W}
    for f in v:
        D = np.abs(cv2.GaussianBlur(f.astype(np.float32) - bg, (0, 0), 0.7)).max(2)
        for k, m in W.items():
            out[k].append(
                cv2.remap(D, (m[..., 0] - x).astype(np.float32), (m[..., 1] - y).astype(np.float32), cv2.INTER_LINEAR)
                .clip(0, 255)
                .astype(np.uint8)
            )
    np.savez(f"clips/ns_{l}_{i:02d}.npz", **{k: np.array(o) for k, o in out.items()}, sg=sg)
    return q


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(9) as p:
        q = p.map(strips_of_one_launch, L, chunksize=2)
    print(len(q), "done, worst rhythm %.1f" % (1 / max(q)))
