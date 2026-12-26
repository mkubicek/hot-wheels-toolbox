# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Marks the repeated pictures of every launch with the rule of the first analysis.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/repeated_pictures.py

Input   the four launch clips (private; ffmpeg reads them), work/photos and work/clips as for clips/long_strips.py
Output  work/jump3_clips_second/theirrep.npz: repeated or not, and the change from picture to picture. Takes 2 to 3
        minutes.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips_second.camera_and_places import FOLDER, LAUNCH_SECONDS, read_clip


def check_one_launch(a):
    from clips.bend_strips import driving_lines, repeated_frames
    from clips.clip_reader import camera_of, in_own_frame
    from clips.lower_road_strips import lower_line

    l, i = a
    t0 = LAUNCH_SECONDS[l][i]
    PRE = 0.6
    LEN = 8.4
    HB = np.arange(-12, 27, 3.0)
    HO = np.arange(-9, 28, 3.0)
    HR = np.arange(3, 43, 3.0)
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
    v = read_clip(l, t0 - PRE, LEN, (x, y, w, h))
    d = np.array([np.abs(v[k_ + 1, ::2, ::2].astype(np.int16) - v[k_, ::2, ::2]).mean() for k_ in range(len(v) - 1)])
    rep, q = repeated_frames(d)
    return l, i, rep, d


if __name__ == "__main__":
    L = [(c, i) for c in LAUNCH_SECONDS for i in range(len(LAUNCH_SECONDS[c]))]
    out = {}
    with ProcessPoolExecutor(4) as ex:
        for l, i, rep, d in ex.map(check_one_launch, L):
            out[f"{l}_{i:02d}"] = rep
            out[f"{l}_{i:02d}_d"] = d.astype(np.float32)
    np.savez(FOLDER + "theirrep.npz", **out)
    print(len(L))
