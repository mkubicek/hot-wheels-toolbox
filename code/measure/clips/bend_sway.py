# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""How far the upper bend sways while the car runs through. Makes "2.4 to 3.0 mm" in docs/RESULTS.md, chapter 1.8.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/bend_sway.py

Input   the four launch clips (private; ffmpeg reads them), work/clips/cam2_<clip>.json, takeoff.json
Output  a table of the movement over time, and one line per track and car: standard deviation and whole swing in mm
Time    12 seconds with 10 processes

How: up to 60 corners on the outer face of the bend are followed from picture to picture (optical flow), forwards and
backwards; corners that do not come back to their place are dropped. The median movement is turned into mm.
"""

import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from clips.bend_strips import repeated_frames
from clips.clip_reader import camera_of, in_own_frame
from clips.launch_list import LAUNCH_SECONDS

PRE = 0.6
LEN = 7.0


def points_on_bend(l, angs, r, y):
    a = np.radians(angs)
    return camera_of(l)(in_own_frame(l, np.c_[-100 + r * np.cos(a), y, -250 + r * np.sin(a)]))


def part_of_picture(l):
    p = np.concatenate([points_on_bend(l, np.arange(132, 206, 4.0), 124, np.full(19, y)) for y in (262, 300)])
    x0, y0 = (p.min(0) - 6).astype(int)
    x1, y1 = (p.max(0) + 6).astype(int)
    return x0 // 2 * 2, y0 // 2 * 2, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2


def movement_in_one_launch(a):
    l, i, t0 = a
    x, y, w, h = part_of_picture(l)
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
            f"crop={w + 80}:{h + 80}:{x - 40}:{y - 40}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        capture_output=True,
    ).stdout
    v = np.frombuffer(r, np.uint8).reshape(-1, h + 80, w + 80, 3)
    d = np.array([np.abs(v[k + 1].astype(np.int16) - v[k]).mean() for k in range(len(v) - 1)])
    rep, q = repeated_frames(d)
    v = v[~rep]
    g = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in v])
    ref = np.median(g[:14], 0).astype(np.uint8)
    m = np.zeros_like(ref)
    m[34:-34, 34:-34] = 255
    c = cv2.goodFeaturesToTrack(ref, 60, 0.02, 5, mask=m)
    out = []
    for f in g:
        p, st, er = cv2.calcOpticalFlowPyrLK(ref, f, c, None, winSize=(15, 15), maxLevel=2, criteria=(3, 40, 0.005))
        b, st2, _ = cv2.calcOpticalFlowPyrLK(f, ref, p, None, winSize=(15, 15), maxLevel=2, criteria=(3, 40, 0.005))
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(b - c, axis=2)[:, 0] < 0.15)
        d_ = (p - c)[:, 0]
        out.append(np.median(d_[ok], 0) if ok.sum() > 5 else [np.nan, np.nan])
    return l, i, np.array(out), len(c)


if __name__ == "__main__":
    L = [(l, i, float(t)) for l in LAUNCH_SECONDS for i, t in enumerate(LAUNCH_SECONDS[l].replace("|", " ").split())]
    with Pool(10) as p:
        R = p.map(movement_in_one_launch, L, chunksize=2)
    T = {(r["clip"], r["i"]): r for r in json.load(open("clips/takeoff.json"))}
    S = {}
    for l, i, o, n in R:
        t = T[(l, i)]
        t0 = t["t246"] if t["t246"] == t["t246"] else 75
        k0 = int(round(t0))
        S.setdefault((l[0], t["car"]), []).append(
            np.array([o[k] if 0 <= k < len(o) else [np.nan] * 2 for k in range(k0 - 45, k0 + 60)])
        )
    PIXELS_PER_MM = [
        np.linalg.norm(np.diff(points_on_bend(l, np.array([160.0, 160.0]), 124, np.array([262.0, 300.0])), axis=0)) / 38
        for l in ("A-E-2", "B-E-4")
    ]
    print(
        "picture scale at the bend: %.2f and %.2f px per mm; corners used" % tuple(PIXELS_PER_MM),
        sorted(set(n for *_, n in R))[:3],
    )
    print(
        "movement of the outer face of the upper bend, mm (sideways, up-down), frames counted from the car passing "
        "246 deg"
    )
    print("frame".ljust(8), "   ".join(f"{a}{b}".ljust(14) for a, b in S))
    M = {k: np.nanmedian(np.array(v), 0) for k, v in S.items()}
    for f in range(0, 105, 5):
        print(
            str(f - 45).ljust(8),
            "   ".join(
                ("%+.2f %+.2f" % tuple(m[f] / (PIXELS_PER_MM[0] if k[0] == "A" else PIXELS_PER_MM[1]))).ljust(14)
                for k, m in M.items()
            ),
        )
    for k, v in S.items():
        a = np.array(v) / (PIXELS_PER_MM[0] if k[0] == "A" else PIXELS_PER_MM[1])
        sp = np.array([[np.nanstd(q[25:70], 0)] for q in a])[:, 0]
        print(
            k,
            "shaking while the car is in the bend (std, mm): sideways %.3f, up-down %.3f; whole swing %.2f / %.2f"
            % (*np.nanmedian(sp, 0), *np.nanmedian([np.nanmax(q[25:70], 0) - np.nanmin(q[25:70], 0) for q in a], 0)),
        )
