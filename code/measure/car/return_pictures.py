# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Mean picture of the car at fixed places in front of the starter, from about 20 returns, on a three times finer grid.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/return_pictures.py 1240 1235 1225 1218

The arguments are places of the left end of the car in pixels.

Input   clip3.*, clip4.* (private; ffmpeg reads them), work/car/ret.pkl (return_frames.py)
Output  work/car/rm_<place>.npy. Wheels and ends of the car were read off these pictures by eye, see size_in_clips.py.
Time    1 to 2 minutes
"""

import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor as PP
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from car.return_frames import HY, WX, X0, Y0

cv2.setNumThreads(1)
FINER = 3
RETURNS = pickle.load(open("car/ret.pkl", "rb"))


def read_pictures(l, t0, ns):  # frames n (index in the window starting at t0+10)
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
    return {n: v[n].astype(np.float32) for n in ns}


def smooth(f):
    return cv2.GaussianBlur(f[..., 1] * 0.6 + f[..., 0] * 0.4, (0, 0), 0.9)


def mean_picture(a):
    XL, clips = a
    F = []
    for l, i, o, t0, out in RETURNS:
        if not out or l not in clips:
            continue
        c = [(abs((x0 + x1) / 2 - (XL + 53)), n, x0, x1) for n, x0, x1 in out if x1 < 1455]
        c.sort()
        c = [q for q in c if q[0] < 6][:2]
        if not c:
            continue
        g = read_pictures(l, t0, [q[1] for q in c])
        last = None
        for q in c:
            f = g[q[1]]
            if last is not None and np.abs(f - last).mean() < 0.6:
                continue
            F.append((f, (q[2] + q[3]) / 2 - X0, f"{l}_{i}", q[1]))
            last = f
    cx = np.median([q[1] for q in F])
    T = smooth(min(F, key=lambda q: abs(q[1] - cx))[0])
    c0 = min(F, key=lambda q: abs(q[1] - cx))[1]
    x0, x1 = int(c0 - 60), int(c0 + 60)
    mask = np.zeros((HY, WX), np.uint8)
    mask[28:80, max(0, x0) : x1] = 1
    W_ = [np.float32([[1, 0, q[1] - c0], [0, 1, 0]]) for q in F]
    for it in range(3):
        cc = []
        for n, q in enumerate(F):
            try:
                e, W_[n] = cv2.findTransformECC(
                    T, smooth(q[0]), W_[n].copy(), cv2.MOTION_AFFINE, (3, 150, 1e-6), mask, 5
                )
                cc.append(e)
            except cv2.error:
                cc.append(0)
        cc = np.array(cc)
        ok = cc > np.median(cc) - 0.03
        A = np.mean([np.vstack([w, [0, 0, 1]]) for w, k in zip(W_, ok) if k], 0)
        Ai = np.linalg.inv(A)  # template -> mean frame; use the mean frame as new template coordinates
        W_ = [(np.vstack([w, [0, 0, 1]]) @ Ai)[:2].astype(np.float32) for w in W_]
        T = smooth(
            np.mean(
                [
                    cv2.warpAffine(q[0], w, (WX, HY), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
                    for q, w, k in zip(F, W_, ok)
                    if k
                ],
                0,
            )
        )
    hi = [
        cv2.warpAffine(
            q[0],
            (
                np.vstack([w, [0, 0, 1]])
                @ np.array([[1 / FINER, 0, (1 / FINER - 1) / 2], [0, 1 / FINER, (1 / FINER - 1) / 2], [0, 0, 1]])
            )[:2].astype(np.float32),
            (WX * FINER, HY * FINER),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        )
        for q, w, k in zip(F, W_, ok)
        if k
    ]
    M = np.mean(hi, 0)
    sd = np.std([[w[0, 0], w[0, 1], w[1, 0], w[1, 1]] for w, k in zip(W_, ok) if k], 0)
    return XL, clips, M, int(ok.sum()), len(F), sd, np.array(hi)[:, ::1].std(0).mean(2)


if __name__ == "__main__":
    J = [(x, ("B-D-3", "B-E-4")) for x in map(int, sys.argv[1:])]
    with PP(4) as ex:
        for XL, cl, M, n, N, sd, _ in ex.map(mean_picture, J):
            np.save(f"car/rm_{XL}.npy", M.astype(np.float32))
            print(XL, cl, "used", n, "of", N, "frames; spread of the affine terms", sd.round(3))
