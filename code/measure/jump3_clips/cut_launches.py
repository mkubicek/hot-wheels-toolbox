# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Cuts jump 3 and the landing of every launch out of the clips, without loss, and drops the repeated pictures.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/cut_launches.py <first> <last>

Run it for the launches 0 48 and 48 89, about half a minute each.

Input   the four launch clips (private; ffmpeg reads them), work/clips/takeoff.json
Output  work/jump3_clips/cache/<clip>_<launch>.mkv (14 pictures before to 72 after the nose passes the edge) and .npz
        (the empty picture before the launch, number of the first picture, place of the window)
"""

import json
import os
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
from clips.lower_road_strips import lower_line

cv2.setNumThreads(1)
PRE = 0.6
LEN = 8.4
HB = np.arange(-12, 27, 3.0)
HO = np.arange(-9, 28, 3.0)
HR = np.arange(3, 43, 3.0)
OUT = "jump3_clips/cache/"
os.makedirs(OUT, exist_ok=True)
R = {(r["clip"], r["i"]): r for r in json.load(open("clips/takeoff.json"))}
WINDOW = dict(A=(580, 460, 340, 220), B=(470, 468, 340, 220))


def cut_one_launch(a):
    l, i, t0 = a
    c = camera_of(l)
    s, P = lower_line()
    (u1, P1), (s2, P2), (u3, P3) = driving_lines()
    k = u3 <= 64
    W = dict(
        jump=np.array([c(in_own_frame(l, P1 + [0, h, 0])) for h in (-2, 4, 10)]),
        bend=np.array([c(in_own_frame(l, P2 + [0, h, 0])) for h in HB]),
        out=np.array([c(in_own_frame(l, P3[k] + [0, h, 0])) for h in HO]),
        road=np.array([c(in_own_frame(l, P[:91] + [0, h, 0])) for h in HR]),
    )
    al = np.concatenate([w.reshape(-1, 2) for w in W.values()])
    x0, y0 = np.maximum((al.min(0) - 10).astype(int), 0)
    x1, y1 = np.minimum((al.max(0) + 10).astype(int), [1920, 1080])
    x, y, w, h = (int(x0 // 2 * 2), int(y0 // 2 * 2), int((x1 - x0) // 2 * 2), int((y1 - y0) // 2 * 2))

    # one decode, two crops: the one that clips/long_strips.py used for the picture numbers, and jump 3
    def dec(box):
        X, Y, W_, H_ = box
        r = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "1",
                "-ss",
                f"{t0 - PRE:.3f}",
                "-i",
                clip_file(l),
                "-t",
                f"{LEN}",
                "-vf",
                f"crop={W_}:{H_}:{X}:{Y}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            capture_output=True,
        ).stdout
        return np.frombuffer(r, np.uint8).reshape(-1, H_, W_, 3)

    v = dec((x, y, w, h))
    d = np.array([np.abs(v[k_ + 1, ::2, ::2].astype(np.int16) - v[k_, ::2, ::2]).mean() for k_ in range(len(v) - 1)])
    rep, q = repeated_frames(d)
    n0 = len(v)
    del v
    X, Y, W_, H_ = WINDOW[l[0]]
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{t0 - PRE:.3f}",
            "-i",
            clip_file(l),
            "-t",
            f"{LEN}",
            "-vf",
            f"crop={W_}:{H_}:{X}:{Y}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ],
        capture_output=True,
    ).stdout
    v = np.frombuffer(r, np.uint8).reshape(-1, H_ * 3 // 2, W_)
    assert len(v) == n0, (len(v), n0)
    v = v[~rep]
    tn = R[(l, i)]["tn"]
    k0 = max(int(round(tn)) - 14, 0)
    k1 = min(int(round(tn)) + 72, len(v))
    bg = np.median(v[:57], 0).astype(np.uint8)
    f = OUT + f"{l}_{i:02d}.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            f"{W_}x{H_}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-preset",
            "medium",
            "-threads",
            "1",
            f,
        ],
        input=v[k0:k1].tobytes(),
        check=True,
    )
    np.savez_compressed(OUT + f"{l}_{i:02d}.npz", bg=bg, k0=k0, k1=k1, win=np.array(WINDOW[l[0]]), n=len(v))
    return l, i, len(v), q, k0, k1


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    a, b = int(sys.argv[1]), int(sys.argv[2])
    L = L[a:b]
    with Pool(4) as p:
        for r in p.imap_unordered(cut_one_launch, L):
            print(*r[:3], "%.2f" % r[3], *r[4:], flush=True)
