# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Position-over-time pictures of all 89 launches: jump 2, upper bend, jump 3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/bend_strips.py

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, work/photos/path.npz,
        p6_loop_end_Ax.json, p6_green_end_Ax.json (edges of the road at the two jumps, road_pieces.py)
Output  work/clips/st_<clip>_<launch>.npz: one row per real picture (1/120 s), one column per place on the driving line
Time    about 20 seconds with 10 processes

How: the change against the empty track is read along the driving line. repeated_frames() finds the pictures that the
slow motion shows twice: about every fifth one, chosen as the chain with the smallest changes. They are taken out.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.clip_reader import camera_of, in_own_frame, read_frames
from clips.launch_list import LAUNCH_SECONDS


def driving_lines():
    z = np.load("photos/path.npz")
    J = [json.load(open(f"photos/p6_{n}_Ax.json")) for n in ("loop_end", "green_end")]
    out = []
    # after an edge the line follows a free fall; 2050 and 1500 mm/s are typical speeds at jump 2 and 3
    for j, v, L in ((J[0], 2050.0, 150), (J[1], 1500.0, 130)):
        O, F = np.array(j["O"]), np.array(j["F"])
        u = np.arange(-45, L, 2.0)
        t = F[:, 0]
        P = O + 10 * F[:, 2] + u[:, None] * t
        P[:, 1] -= np.where(u > 0, 9810 * u**2 / (2 * v**2), 0)
        out.append((u, P))
    return out[0], (z["s"], z["P"]), out[1]


def repeated_frames(d):
    """which frames are repeats: the clip holds 24 real frames per 30, so a repeat every 4-6 frames; best chain through
    the smallest changes
    """
    n = len(d) + 1
    c = np.r_[9, d / np.median(d)]
    c = np.minimum(c, 2.0)
    best = np.full(n + 7, 1e9)
    prev = np.full(n + 7, -1)
    best[:6] = c[:6]
    for i in range(1, n):
        for g, pen in ((5, 0.0), (4, 0.6), (6, 0.6)):
            if i - g >= 0 and best[i - g] + c[i] - 1.0 + pen < best[i]:
                best[i] = best[i - g] + c[i] - 1.0 + pen
                prev[i] = i - g
    k = n - 6 + int(np.argmin(best[n - 6 : n]))
    rep = np.zeros(n, bool)
    while k > 0:
        rep[k] = True
        k = prev[k]
    return rep, float(np.median(d[rep[1:]]) / np.median(d[~rep[1:]]))


def strips_of_one_launch(a):
    l, i, t0 = a
    (u1, P1), (s2, P2), (u3, P3) = driving_lines()
    c = camera_of(l)
    U = [c(in_own_frame(l, P)) for P in (P1, P2, P3)]
    al = np.concatenate(U)
    x0, y0 = (al.min(0) - [60, 50]).astype(int)
    x1, y1 = (al.max(0) + [60, 50]).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    box = (int(x0 // 2 * 2), int(y0 // 2 * 2), int((x1 - x0) // 2 * 2), int((y1 - y0) // 2 * 2))
    v, d = read_frames(l, t0, 7, box)
    rep, q = repeated_frames(d)
    v = v[~rep]
    bg = np.median(v, 0)
    D = np.array([cv2.GaussianBlur(np.abs(f - bg).max(2), (0, 0), 1.3) for f in v])
    S = [
        np.array([map_coordinates(f, [w[:, 1] - box[1], w[:, 0] - box[0]], order=1) for f in D]).astype(np.float32)
        for w in U
    ]
    np.savez(f"clips/st_{l}_{i:02d}.npz", S1=S[0], S2=S[1], S3=S[2], u1=u1, s2=s2, u3=u3)
    return l, i, q, len(v)


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(10) as p:
        R = p.map(strips_of_one_launch, L, chunksize=2)
    q = np.array([r[2] for r in R])
    print(
        len(R),
        "launches; repeated frames stand out by factor %.2f (median), worst %.2f" % (1 / np.median(q), 1 / q.max()),
        "| frames",
        set(r[3] for r in R),
    )
