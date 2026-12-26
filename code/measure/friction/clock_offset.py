# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Offset between the two clocks of the clip work: long_strips.py and bend_strips.py start at different moments.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/clock_offset.py

Input   the four launch clips (private; ffmpeg reads them), work/route/crops/
Output  work/friction/clock.json: offset in real pictures for every launch, counted, not calculated
Time    about 2 minutes
"""

import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from clips.bend_strips import driving_lines, repeated_frames
from clips.clip_reader import camera_of, in_own_frame
from clips.launch_list import LAUNCH_SECONDS


def read_part(l, t0, dur, box):
    x, y, w, h = box
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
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
    return np.frombuffer(r, np.uint8).reshape(-1, h, w, 3)


def offset_of_one_launch(a):
    l, i, t0 = a
    (u1, P1), (s2, P2), (u3, P3) = driving_lines()
    c = camera_of(l)
    al = np.concatenate([c(in_own_frame(l, P)) for P in (P1, P2, P3)])
    x0, y0 = (al.min(0) - [60, 50]).astype(int)
    x1, y1 = (al.max(0) + [60, 50]).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    b1 = (int(x0 // 2 * 2), int(y0 // 2 * 2), int((x1 - x0) // 2 * 2), int((y1 - y0) // 2 * 2))
    v = read_part(l, t0, 7, b1).astype(np.float32)
    d = np.abs(np.diff(v, axis=0)).mean((1, 2, 3))
    r1, _ = repeated_frames(d)
    b = np.load(f"route/crops/{l}_{i:02d}.npz")["box"]
    b2 = tuple(int(q) for q in b)
    w = read_part(l, t0 - 0.6, 12.6, b2)
    d2 = np.array([np.abs(w[k + 1, ::2, ::2].astype(np.int16) - w[k, ::2, ::2]).mean() for k in range(len(w) - 1)])
    r2, _ = repeated_frames(d2)
    # shift in clip frames between both windows: compare the overlap of both boxes
    X0, Y0, X1, Y1 = (
        max(b1[0], b2[0]),
        max(b1[1], b2[1]),
        min(b1[0] + b1[2], b2[0] + b2[2]),
        min(b1[1] + b1[3], b2[1] + b2[3]),
    )
    A = v[60:100, Y0 - b1[1] : Y1 - b1[1] : 3, X0 - b1[0] : X1 - b1[0] : 3]
    sc = [
        (
            float(
                np.abs(
                    A - w[60 + k : 100 + k, Y0 - b2[1] : Y1 - b2[1] : 3, X0 - b2[0] : X1 - b2[0] : 3].astype(np.float32)
                ).mean()
            ),
            k,
        )
        for k in range(15, 22)
    ]
    k = min(sc)[1]
    i1, i2 = np.where(~r1)[0], np.where(~r2)[0]
    off = [int(np.searchsorted(i2, a + k)) - n for n, a in enumerate(i1[20:90], 20)]
    return l, i, k, int(np.median(off)), float(np.std(off))


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(8) as p:
        R = p.map(offset_of_one_launch, L, chunksize=2)
    json.dump({f"{l}_{i}": o for l, i, k, o, s in R}, open("friction/clock.json", "w"))
    print(
        len(R),
        "clip shift",
        np.unique([r[2] for r in R], return_counts=True),
        "offset",
        np.unique([r[3] for r in R], return_counts=True),
        "wobble max %.2f" % max(r[4] for r in R),
    )
