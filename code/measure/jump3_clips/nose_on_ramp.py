# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Place of the nose on the green ramp in every picture, against one mean picture of the nose per clip.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/nose_on_ramp.py

Input   work/jump3_clips/trk3/ (track_start.py), cache/, car_outline_first.json
Output  work/jump3_clips/nosetmp.npz: picture, place x and y in pixels, misfit, share of the nose that is visible.
        Takes about 15 s.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.car_model import read_outline
from jump3_clips.launch_reader import FOLDER, KEYS, LAUNCHES, read_launch
from jump3_clips.ramp_tools import orange_share, pose_on_ramp
from jump3_clips.simple_car import LAUNCH_SHIFT, WINDOW, camera_shake, hidden_by_walls, place_points, to_pixels

CAR = read_outline("car_outline_first.json")
yy, xx = np.mgrid[-9:9.1, -7:14.1]
MIDDLE_PLACE = -36.0


def noses_of_launch(key):
    l, i = key
    v, bg, k0, win = read_launch(l, i)
    n0 = int(round(LAUNCHES[key]["tn"]))
    sh = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    z = np.load(FOLDER + f"trk3/{l}_{i:02d}.npz")
    m = z["P"][:, 0] < 12
    m[5:] = False
    a4 = np.polyfit(z["k"][m], z["P"][m, 0], 1)
    V = (~hidden_by_walls(l, sh, 2)).astype(np.float32)
    O = {}
    for k in range(-8, 8):
        if not (0 <= n0 + k - k0 < len(v)):
            continue
        d = a4[0] * k + a4[1]
        if d < -64 or d > -4:
            continue
        f = v[n0 + k - k0]
        dd, _ = camera_shake(bg, f)
        O[k] = (np.clip((orange_share(f) - 0.4) / 0.6, 0, 1), dd, d)
    return key, O, V, sh


def expected_place(l, sh):
    W = WINDOW[l[0]]
    b0 = dict(A=-1.9, B=0.0)[l[0]]
    h, th = pose_on_ramp(l[0], MIDDLE_PLACE)
    return to_pixels(l, place_points(np.array([[0.0, 0.0, 8.0]]), CAR, MIDDLE_PLACE, h, th, b0))[0] + sh - [W[0], W[1]]


def cut_out(im, c):
    return cv2.remap(im, (xx + c[0]).astype(np.float32), (yy + c[1]).astype(np.float32), cv2.INTER_CUBIC)


def fit_place(O, V, c, T, TW, s0):
    def r(p):
        w = TW * np.clip(cut_out(V, c + p), 0, 1)
        return ((cut_out(O, c + p) - T) * w).ravel() / np.sqrt(max(w.sum(), 30.0))

    best = None
    # five starts, so that the fit does not stop in a wrong place
    for s in (-6, -3, 0, 3, 6):
        z = least_squares(r, [s0[0] + s, s0[1] - 0.29 * s], diff_step=0.02, x_scale=1.0)
        if best is None or z.cost < best.cost:
            best = z
    w = TW * np.clip(cut_out(V, c + best.x), 0, 1)
    return best.x, np.sqrt(2 * best.cost), w.sum() / TW.sum()


def fit_place_(a):
    return fit_place(*a)


if __name__ == "__main__":
    R = {}
    with Pool(4) as pool:
        for t in ("A-D-1", "A-E-2", "B-D-3", "B-E-4"):
            P = pool.map(noses_of_launch, [k for k in KEYS if k[0] == t and k != ("A-D-1", 11)])
            T = TW = None
            # start template: launch whose frame is nearest to DREF
            for it in range(3):
                ims = []
                vs = []
                for key, O, V, sh in P:
                    k = min(O, key=lambda q: abs(O[q][2] - MIDDLE_PLACE))
                    c = expected_place(t, sh) + O[k][1]
                    if T is None:
                        p = np.array([-0.8, 0.2]) * (O[k][2] - MIDDLE_PLACE)
                    else:
                        p, _, _ = fit_place(O[k][0], V, c, T, TW, np.array([-0.8, 0.2]) * (O[k][2] - MIDDLE_PLACE))
                    ims.append(cut_out(O[k][0], c + p))
                    vs.append(np.clip(cut_out(V, c + p), 0, 1))
                ims, vs = np.array(ims), np.array(vs)
                T = (ims * vs).sum(0) / np.maximum(vs.sum(0), 1e-3)
                TW = np.clip(vs.mean(0), 0, 1)
            jobs = []
            idx = []
            for key, O, V, sh in P:
                for k in sorted(O):
                    c = expected_place(t, sh) + O[k][1]
                    jobs.append((O[k][0], V, c, T, TW, np.array([-0.8, 0.24]) * (O[k][2] - MIDDLE_PLACE)))
                    idx.append((key, k, O[k][2]))
            for (key, k, d), (p, rs, w) in zip(idx, pool.map(fit_place_, jobs, chunksize=16)):
                R.setdefault(f"{key[0]}_{key[1]:02d}", []).append((k, p[0], p[1], rs, w, d))
            np.save(FOLDER + f"nosetmp_{t}.npy", T)
            print(t, len(P), "template mean", T.mean().round(3), flush=True)
    np.savez_compressed(FOLDER + "nosetmp.npz", **{k: np.array(v) for k, v in R.items()})
