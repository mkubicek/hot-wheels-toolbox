# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Position-over-time pictures of all launches from jump 3 along the lower bend.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/lower_road_strips.py

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, work/photos/lowroad.npz,
        path.npz, p6_green_end_Ax.json
Output  work/clips/lo_<clip>_<launch>.npz. lower_line() gives the driving line on the lower road to other scripts.
Time    about 30 seconds with 9 processes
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
LEN = 12.6
HH = np.arange(6, 43, 4.0)


def lower_line():
    z = np.load("photos/lowroad.npz")
    S, c, A, off = z["S"], z["c"], z["A"], z["off"]
    k = np.abs(off) < 14
    g = np.abs(np.gradient(A, 1.5, axis=1))
    Q = np.where((g < 0.25) & (A < 236), A, np.nan)[:, k]
    h = np.array([np.nanmedian(q) if np.isfinite(q).sum() > 4 else np.nan for q in Q])
    ok = np.isfinite(h) & (S < 640)
    p = np.polyfit(S[ok], h[ok], 5)
    for _ in range(4):
        r = h - np.polyval(p, S)
        ok2 = ok & (np.abs(r) < 3)
        p = np.polyfit(S[ok2], h[ok2], 5)
    s = np.arange(0, 641, 2.0)
    return s, np.c_[np.interp(s, S, c[:, 0]), np.polyval(p, s), np.interp(s, S, c[:, 1])]


def strips_of_one_launch(a):
    l, i, t0 = a
    c = camera_of(l)
    s, P = lower_line()
    _, _, (u3, P3) = driving_lines()
    k = u3 <= 62
    W = dict(
        road=np.array([c(in_own_frame(l, P + [0, h, 0])) for h in HH]),
        out=np.array([c(in_own_frame(l, P3[k] + [0, h, 0])) for h in (-6, 0, 6, 12, 18)]),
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
    out = {k_: [] for k_ in W}
    for f in v:
        f = f.astype(np.float32)
        D = np.abs(f - bg).max(2)
        O = np.clip((f[..., 2] - f[..., 0]) - (bg[..., 2] - bg[..., 0]), 0, 255)  # O: gets more orange
        for k_, m in W.items():
            out[k_].append(
                np.array(
                    [
                        cv2.remap(
                            g, (m[..., 0] - x).astype(np.float32), (m[..., 1] - y).astype(np.float32), cv2.INTER_LINEAR
                        )
                        for g in (D, O)
                    ]
                )
                .clip(0, 255)
                .astype(np.uint8)
            )
    np.savez(
        f"clips/lo_{l}_{i:02d}.npz", road=np.array([o for o in out["road"]]), out=np.array([o for o in out["out"]]), s=s
    )
    return q, len(v)


if __name__ == "__main__":
    s, P = lower_line()
    print("road height at 0,100..600 mm:", P[::50, 1].round(1))
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(9) as p:
        q = p.map(strips_of_one_launch, L, chunksize=2)
    print(len(q), "done; worst rhythm %.1f" % (1 / max(a for a, _ in q)), "frames", set(b for _, b in q))
