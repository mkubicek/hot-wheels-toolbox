# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Learns the colours of both cars from the pictures, one set for a steep and one for a level car.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/car_colours.py

Input   work/jump3_clips/scal.pkl (launch_numbers.py), trk6/, cache/
Output  work/jump3_clips/atlas.npz
Time    about 6 seconds
"""

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER, read_launch
from jump3_clips.painted_car import ANGLES, DEGREE, SLICES, box_of_car, camera_rays, colour_place, rays_on_car
from jump3_clips.simple_car import LAUNCH_SHIFT, hidden_by_walls

LAUNCH_NUMBERS = pickle.load(open(FOLDER + "scal.pkl", "rb"))


def learn_colours(a):
    g, mode = a
    S = np.zeros((SLICES + 1, ANGLES, 3))
    W0 = np.zeros((SLICES + 1, ANGLES))
    n = 0
    for o in LAUNCH_NUMBERS:
        if (g[0], g[1:]) != (o["track"], o["car"]) or o["key"] in (("A-D-1", 11), ("B-D-3", 5)):
            continue
        l, i = o["key"]
        v, bg, k0, win = read_launch(l, i)
        n0 = o["n0"]
        z = np.load(FOLDER + f"trk6/{l}_{i:02d}.npz")
        tc = (o["t_contact"] if np.isfinite(o["t_contact"]) else o["t_height"]) + o["t0"]
        hv = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
        hd = hidden_by_walls(l, hv, 1)
        for k, p, sh, ar in zip(z["k"], z["P"], z["shift"], z["area"]):
            if mode == "steep" and not (k <= tc + 0.7 and p[0] > -12):
                continue
            if mode == "level" and not (o["sc"] == "B" and k > tc + 22 and abs(p[2]) < 4 * DEGREE and ar > 90):
                continue
            if mode == "level" and k % 2:
                continue
            f = v[n0 + k - k0].astype(np.float32)
            p6 = np.r_[p, 0.0]
            b = box_of_car(l, p6, sh, 1)
            x0, y0, w, h = b
            oo, D = camera_rays(l, sh, b, 1)
            j, X, c = rays_on_car(oo, D, p6)
            m = np.zeros(w * h, np.uint8)
            m[j] = 1
            m = cv2.erode(m.reshape(h, w), np.ones((3, 3), np.uint8)) > 0
            ok = (m & ~hd[y0 : y0 + h, x0 : x0 + w]).ravel()[j] & (c > 0.12)
            j, X, c = j[ok], X[ok], c[ok]
            col = f[y0 : y0 + h, x0 : x0 + w].reshape(-1, 3)[j]
            s, ph = colour_place(X)
            a = s.astype(int)
            q = ph.astype(int) % ANGLES
            u = s - a
            vv = ph - ph.astype(int)
            for da, db, ww in ((0, 0, (1 - u) * (1 - vv)), (1, 0, u * (1 - vv)), (0, 1, (1 - u) * vv), (1, 1, u * vv)):
                np.add.at(S, (a + da, (q + db) % ANGLES), (ww * c)[:, None] * col)
                np.add.at(W0, (a + da, (q + db) % ANGLES), ww * c)
            n += 1
    return f"{g}_{mode}", S, W0, n


if __name__ == "__main__":
    R = {}
    with Pool(4) as pool:
        for nm, S, W0, n in pool.imap_unordered(
            learn_colours, [(g, m) for g in ("AC2", "BC2", "BC1", "AC1") for m in ("steep", "level")]
        ):
            R[nm + "_S"], R[nm + "_W"] = S, W0
            print(nm, n, "frames, filled cells", (W0 > 0.5).sum(), flush=True)
    np.savez_compressed(FOLDER + "atlas.npz", **R)
