# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Position-over-time pictures of all launches from the launch ramp through the loop to jump 2.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/launch_strips.py

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, work/photos/ramp.npy,
        loop.npz, path.npz, p6_loop_end_Ax.json
Output  work/clips/up_<clip>_<launch>.npz with the parts ramp, loop and jump
Time    about 20 seconds with 9 processes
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
from clips.loop_line import loop_points

RAMP = np.load("photos/ramp.npy")
# seconds of video before the launch mark, and length of the part that is read
PRE = 2.0
LEN = 4.6


def strips_of_one_launch(a):
    l, i, t0 = a
    c = camera_of(l)
    (u1, P1), _, _ = driving_lines()
    W = dict(
        ramp=[c(in_own_frame(l, RAMP + [0, h, 0])) for h in (4, 9, 14)],
        loop=[c(in_own_frame(l, loop_points(h))) for h in (6, 11, 16)],
        jump=[c(in_own_frame(l, P1 + [0, h, 0])) for h in (-2, 3, 8)],
    )
    al = np.concatenate([w for v in W.values() for w in v])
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
    out = {k: [] for k in W}
    for f in v:
        g = cv2.GaussianBlur(f, (0, 0), 1.0)
        for k, ws in W.items():
            out[k].append(
                np.mean(
                    [
                        cv2.remap(
                            g,
                            (q_[:, 0] - x).astype(np.float32)[None],
                            (q_[:, 1] - y).astype(np.float32)[None],
                            cv2.INTER_LINEAR,
                        )[0].astype(np.float32)
                        for q_ in ws
                    ],
                    0,
                )
            )
    np.savez(f"clips/up_{l}_{i:02d}.npz", **{k: np.array(o).astype(np.uint8) for k, o in out.items()})
    return q


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(9) as p:
        q = p.map(strips_of_one_launch, L, chunksize=2)
    print(len(q), "done, worst rhythm %.1f" % (1 / max(q)))
