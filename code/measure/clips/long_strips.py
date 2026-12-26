# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""One long position-over-time picture per launch, from jump 2 to the lower bend, on one clock.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/long_strips.py

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, the driving lines
Output  work/clips/on_<clip>_<launch>.npz with the parts jump, bend, out (green ramp and jump 3) and road (lower road),
        each with the change against the empty track and the change towards orange, the colour of the cars
Time    about 20 seconds with 10 processes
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
from clips.lower_road_strips import lower_line

PRE = 0.6
LEN = 8.4
HB = np.arange(-12, 27, 3.0)
HO = np.arange(-9, 28, 3.0)
HR = np.arange(3, 43, 3.0)


def strips_of_one_launch(a):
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
    d = np.array([np.abs(v[k_ + 1, ::2, ::2].astype(np.int16) - v[k_, ::2, ::2]).mean() for k_ in range(len(v) - 1)])
    rep, q = repeated_frames(d)
    v = v[~rep]
    bg = np.median(v[: int(2.4 * 24)], 0).astype(np.float32)
    M = {k_: ((m[..., 0] - x).astype(np.float32), (m[..., 1] - y).astype(np.float32)) for k_, m in W.items()}
    out = {k_: [] for k_ in W}
    for f in v:
        f = f.astype(np.float32)
        D = np.abs(f - bg).max(2)
        O = np.clip((f[..., 2] - f[..., 0]) - (bg[..., 2] - bg[..., 0]), 0, 255)
        for k_, (mx, my) in M.items():
            out[k_].append(
                np.array([cv2.remap(g, mx, my, cv2.INTER_LINEAR) for g in (D, O)]).clip(0, 255).astype(np.uint8)
            )
    np.savez(f"clips/on_{l}_{i:02d}.npz", **{k_: np.array(o) for k_, o in out.items()})
    return q, len(v)


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(10) as p:
        q = p.map(strips_of_one_launch, L, chunksize=2)
    print(len(q), "done; worst rhythm %.1f" % (1 / max(a for a, _ in q)), "frames", set(b for _, b in q))
