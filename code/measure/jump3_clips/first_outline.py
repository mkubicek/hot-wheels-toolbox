# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Fits the simple car outline to 176 flight pictures of 16 launches at once.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/first_outline.py '{"yaw":0,"b":0}' shape_a.json

Input   work/jump3_clips/cache/, bgshift.json
Output  work/jump3_clips/shape_a.json. Takes about 20 s.

How: Gauss-Newton on the 19 numbers of the outline. The pose of every picture is fitted on the way and taken out.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER, LAUNCHES, read_launch
from jump3_clips.simple_car import (
    FIRST_SHAPE,
    LAUNCH_SHIFT,
    WINDOW,
    camera_shake,
    car_mask,
    difference,
    fit_pose,
    hidden_by_walls,
    place_points,
    simple_car_parts,
    to_pixels,
)

NAMES = [
    "L",
    "hw",
    "zb",
    "zn",
    "zh",
    "sh",
    "zr",
    "r1",
    "r2",
    "zt",
    "yr",
    "zs",
    "nl",
    "te",
    "yt",
    "yawA",
    "yawB",
    "bA",
    "bB",
]
STEPS = np.array([0.8, 0.02, 0.5, 0.5, 0.5, 1.0, 0.5, 1.0, 1.0, 0.5, 0.7, 0.6, 0.8, 0.8, 0.8, 0.02, 0.02, 0.8, 0.8])
PRIOR_WIDTH = np.array(
    [3.0, 0.10, 1.0, 2.0, 2.0, 4.0, 2.5, 5.0, 6.0, 3.0, 2.0, 2.0, 3.0, 2.0, 3.0, 0.02, 0.02, 1.0, 1.0]
)
FIRST_SHAPE.update(te=1.0, yt=11.0, yawA=0.0, yawB=0.0, bA=-1.7, bB=0.0)
FREE = dict(yaw=1, b=1)
if len(sys.argv) > 1 and sys.argv[1] != "-":
    FREE = json.loads(sys.argv[1])
if not FREE["yaw"]:
    PRIOR_WIDTH[15:17] = 1e-4
if not FREE["b"]:
    PRIOR_WIDTH[17:19] = 1e-3
# launches with a clear view of the flight
USED_LAUNCHES = (
    [("A-E-2", i) for i in (11, 13, 15, 17, 19)]
    + [("B-E-4", i) for i in (13, 15, 17, 20, 22)]
    + [("B-D-3", i) for i in (12, 15, 18)]
    + [("A-D-1", i) for i in (12, 15, 19)]
)


def side_of_clip(l, q):
    return q["b" + l[0]]


def masks_of_launch(a):
    l, i = a
    v, bg, k0, win = read_launch(l, i)
    n0 = int(round(LAUNCHES[(l, i)]["tn"]))
    sh = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    vis = (~hidden_by_walls(l, sh, 1)).astype(np.float32)
    out = []
    for k in range(4, 15):
        f = v[n0 + k - k0]
        dd, _ = camera_shake(bg, f)
        al, D = car_mask(f, bg, dd)
        out.append((l, i, k, al, vis, sh + dd))
    return out


def fit_one_picture(a):
    """one frame: best pose for this shape, residual and derivative against the shape with the pose taken out"""
    (l, i, k, al, vis, s2), q, p0, grad = a
    Q = simple_car_parts(q)
    p, c, se, ar = fit_pose(l, Q, q, al, vis, s2, p0, side_of_clip(l, q), it=6)
    if not grad:
        return p, c, None, None
    W = WINDOW[l[0]]
    u = (
        to_pixels(l, place_points(np.concatenate(Q), q, p[0], p[1], p[2], side_of_clip(l, q), q["yaw" + l[0]]))
        + s2
        - [W[0], W[1]]
    )
    a0 = np.floor(u.min(0) - 12).astype(int)
    e = np.ceil(u.max(0) + 12).astype(int)
    x0, y0 = max(a0[0], 0), max(a0[1], 0)
    B = (x0, y0, min(e[0], W[2]) - x0, min(e[1], W[3]) - y0)
    A = al[y0 : y0 + B[3], x0 : x0 + B[2]]
    V = vis[y0 : y0 + B[3], x0 : x0 + B[2]]
    r = difference(p, l, Q, q, A, V, s2, B, side_of_clip(l, q))
    st = np.array([0.6, 0.45, 0.02])
    Jp = np.stack(
        [
            (
                difference(p + np.eye(3)[j] * st[j], l, Q, q, A, V, s2, B, side_of_clip(l, q))
                - difference(p - np.eye(3)[j] * st[j], l, Q, q, A, V, s2, B, side_of_clip(l, q))
            )
            / (2 * st[j])
            for j in range(3)
        ],
        1,
    )
    Js = []
    for n, d in zip(NAMES, STEPS):
        q1 = dict(q)
        q1[n] += d
        q2 = dict(q)
        q2[n] -= d
        Js.append(
            (
                difference(p, l, simple_car_parts(q1), q1, A, V, s2, B, side_of_clip(l, q1))
                - difference(p, l, simple_car_parts(q2), q2, A, V, s2, B, side_of_clip(l, q2))
            )
            / (2 * d)
        )
    Js = np.stack(Js, 1)
    N = np.linalg.inv(Jp.T @ Jp + 1e-6 * np.eye(3))
    Jr = Js - Jp @ (N @ (Jp.T @ Js))
    rr = r - Jp @ (N @ (Jp.T @ r))
    return p, c, Jr.T @ Jr, Jr.T @ rr


if __name__ == "__main__":
    q = dict(FIRST_SHAPE)
    with Pool(4) as pool:
        F = [x for y in pool.map(masks_of_launch, USED_LAUNCHES, chunksize=2) for x in y]
        print(len(F), "frames")
        P = [np.array([-16.0 + 7.3 * (x[2] - 4), 275.0 - 0.12 * (x[2] - 4) ** 2, 0.05 + 0.07 * (x[2] - 4)]) for x in F]
        lam = 1e-2
        best = None
        for it in range(14):
            R = pool.map(fit_one_picture, [(x, q, p, True) for x, p in zip(F, P)], chunksize=4)
            c = sum(r[1] for r in R)
            x = np.array([q[n] for n in NAMES])
            pr = (((x - np.array([FIRST_SHAPE[n] for n in NAMES])) / PRIOR_WIDTH) ** 2).sum() * 2.0
            # width against length as measured on the underside pictures (car/)
            wl = (q["hw"] - 0.0139 * q["L"]) / 0.04
            pr += 2 * wl**2
            print(it, "cost %.0f + prior %.0f" % (c, pr), {n: round(q[n], 2) for n in NAMES}, flush=True)
            P = [r[0] for r in R]
            if best is not None and c + pr > best[0] - 1:
                if c + pr > best[0]:
                    q = best[1]
                    lam *= 10
                if lam > 10 or abs(c + pr - best[0]) <= 1:
                    break
                continue
            best = (c + pr, dict(q))
            lam = max(lam * 0.3, 1e-4)
            wv = np.zeros(len(NAMES))
            wv[0] = -0.0139 / 0.04
            wv[1] = 1 / 0.04
            N = sum(r[2] for r in R) + np.diag(2.0 / PRIOR_WIDTH**2) + 2 * np.outer(wv, wv)
            g = (
                sum(r[3] for r in R)
                + 2.0 * (x - np.array([FIRST_SHAPE[n] for n in NAMES])) / PRIOR_WIDTH**2
                + 2 * wl * wv
            )
            dl = -np.linalg.solve(N + lam * np.diag(np.diag(N)), g)
            dl = np.clip(dl, -3 * STEPS, 3 * STEPS)
            q = {**q, **{n: float(v) for n, v in zip(NAMES, x + dl)}}
        print(
            "per clip/frame cost",
            {(k): round(float(np.mean([r[1] for r, f in zip(R, F) if f[2] == k])), 1) for k in range(4, 15)},
        )
        json.dump(best[1], open(FOLDER + (sys.argv[2] if len(sys.argv) > 2 else "shape2.json"), "w"))
        print(best)
