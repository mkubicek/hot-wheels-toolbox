# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Places of the 14 cars that stop in sight, from the mean of their last pictures.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/standing_cars.py

Input   work/jump3_clips/trk6/, trk8/ (track_roll.py), atlas.npz
Output  work/jump3_clips/rest.pkl. Takes about 3 minutes.

How: the painted car is fitted from 12 starts. The wheels may not cut into the road nor into its edge.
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

from jump3_clips.colour_tables import colours_of_car, mix_colours
from jump3_clips.launch_reader import FOLDER, read_launch
from jump3_clips.painted_car import DEGREE, box_of_car, camera_rays, colour_at, rays_on_car
from jump3_clips.road_contact import LANDING_EDGE, WHEEL_RADIUS
from jump3_clips.simple_car import LAUNCH_SHIFT, hidden_by_walls, move_picture
from jump3_clips.track_roll import COLOUR_NOISE, LAUNCH_NUMBERS, road_surface, wheel_cut_penalty, wheel_places


def edge_cut_penalty(t, p):
    c, _ = wheel_places(p)
    L0 = LANDING_EDGE[t][0]
    e = []
    for a in c:
        h = road_surface(t, L0, a[2])
        if a[0] >= L0:
            e.append(0.0)
        elif a[1] >= h:
            e.append(max(0.0, WHEEL_RADIUS - np.hypot(a[0] - L0, a[1] - h)))
        else:
            e.append(max(0.0, a[0] + WHEEL_RADIUS - L0))
    return np.clip(np.array(e), 0, 6) / 0.7


def still_picture(key, n=10):
    l, i = key
    o_ = LAUNCH_NUMBERS[key]
    v, bg, k0, win = read_launch(l, i)
    n0 = o_["n0"]
    z = np.load(FOLDER + f"trk6/{l}_{i:02d}.npz")
    ks = z["k"].astype(int)
    ks = ks[-n:]
    s0 = np.median(z["shift"][-n:], 0)
    F = [
        move_picture(v[n0 + k - k0].astype(np.float32), s0 - z["shift"][list(z["k"].astype(int)).index(k)]) for k in ks
    ]
    F = np.array(F)
    return F.mean(0), F[:3].mean(0), F[-3:].mean(0), bg.astype(np.float32), s0, ks


def fit_standing_car(key):
    l, i = key
    t = l[0]
    g = t + LAUNCH_NUMBERS[key]["car"]
    f, fa, fb, bg, sh, ks = still_picture(key)
    z8 = np.load(FOLDER + f"trk8/{l}_{i:02d}.npz")
    p0 = np.median(z8["P"][-5:], 0)
    hv = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    hd = ~hidden_by_walls(l, hv, 1)
    bx = box_of_car(l, p0, sh, 18)
    x0, y0, w, h = bx
    mv = float(np.abs(fb - fa)[y0 : y0 + h, x0 : x0 + w].mean())
    f = cv2.GaussianBlur(f, (0, 0), 0.5)[y0 : y0 + h, x0 : x0 + w]
    B = cv2.GaussianBlur(move_picture(bg, sh - hv), (0, 0), 0.5)[y0 : y0 + h, x0 : x0 + w]
    m = hd[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    o, D = camera_rays(l, sh, bx, 1)
    TX = mix_colours(colours_of_car(g), 0.0)

    def res(p):
        q, X, _ = rays_on_car(o, D, p)
        C = np.zeros((h * w, 4), np.float32)
        C[q, :3] = colour_at(TX, X)
        C[q, 3] = 1
        C = cv2.GaussianBlur(C.reshape(h, w, 4), (0, 0), 0.8)
        r = (C[..., :3] + (1 - C[..., 3:]) * B - f) * m[..., None]
        return (r / np.sqrt(1 + (r / 70.0) ** 2) / COLOUR_NOISE).ravel()

    def pr(p):
        c, low = wheel_places(p)
        a = np.array([y[1] - road_surface(t, y[0], y[2]) if x[0] > LANDING_EDGE[t][0] else 0.0 for x, y in zip(c, low)])
        return np.r_[
            (p[4] - (-4.0)) / 5.0,
            p[2] / (9 * DEGREE),
            p[5] / (15 * DEGREE),
            p[3] / (30 * DEGREE),
            wheel_cut_penalty(t, p),
            edge_cut_penalty(t, p),
            np.clip(a - 1.0, 0, 9) / 2.0,
        ]

    F = lambda p: np.r_[res(p), pr(p)]
    hs = np.array([0.5, 0.4, 0.015, 0.03, 0.7, 0.03])
    H2 = np.array([0.05, 0.05, 0.002, 0.002, 0.05, 0.002])
    R = []
    for dd in (-10.0, -2.0, 7.0):
        for yw in (4.0, 20.0):
            for rl in (0.0, 10.0):
                p = p0.copy()
                p[0] += dd
                p[3] = yw * DEGREE
                p[5] = rl * DEGREE
                p[2] = (-4.0 if rl else 0.0) * DEGREE
                r = F(p)
                T = r @ r
                lam = 1e-2
                for _ in range(25):
                    Jr = np.stack(
                        [
                            (res(p + np.eye(6)[a] * hs[a]) - res(p - np.eye(6)[a] * hs[a])) / (2 * hs[a])
                            for a in range(6)
                        ],
                        1,
                    )
                    Jp = np.stack(
                        [(pr(p + np.eye(6)[a] * H2[a]) - pr(p - np.eye(6)[a] * H2[a])) / (2 * H2[a]) for a in range(6)],
                        1,
                    )
                    Jm = np.r_[Jr, Jp]
                    N = Jm.T @ Jm
                    g_ = Jm.T @ r
                    ok = False
                    for _ in range(6):
                        dl = np.clip(
                            -np.linalg.solve(N + lam * np.diag(np.diag(N)), g_),
                            [-4, -3, -0.12, -0.12, -2, -0.15],
                            [4, 3, 0.12, 0.12, 2, 0.15],
                        )
                        r1 = F(p + dl)
                        T1 = r1 @ r1
                        if T1 < T:
                            ok = True
                            break
                        lam = max(lam * 8, 1e-3)
                    if not ok:
                        break
                    d_ = T - T1
                    p = p + dl
                    r = r1
                    T = T1
                    lam *= 0.3
                    if d_ < 0.05:
                        break
                R.append((T, p, np.sqrt(np.diag(np.linalg.inv(N)))))
    R.sort(key=lambda a: a[0])
    return key, R, mv, ks


if __name__ == "__main__":
    K = [
        ("A-D-1", 13),
        ("A-D-1", 14),
        ("A-D-1", 15),
        ("A-D-1", 17),
        ("A-D-1", 19),
        ("A-E-2", 13),
        ("A-E-2", 14),
        ("A-E-2", 15),
        ("A-E-2", 16),
        ("A-E-2", 20),
        ("B-D-3", 1),
        ("B-D-3", 2),
        ("B-D-3", 6),
        ("B-E-4", 5),
    ]
    D = {}
    with Pool(4) as pool:
        for key, R, mv, ks in pool.imap_unordered(fit_standing_car, K):
            T0 = R[0][0]
            near = [a for a in R if a[0] < T0 * 1.03 + 3]
            D[key] = dict(p=R[0][1], se=R[0][2], T=T0, all=[(a[0], a[1]) for a in R], mv=mv, ks=ks)
            c, low = wheel_places(R[0][1])
            t = key[0][0]
            air = [y[1] - road_surface(t, y[0], y[2]) for y in low]
            q = np.array([a[1] for a in near]) * [1, 1, 1 / DEGREE, 1 / DEGREE, 1, 1 / DEGREE]
            print(
                f"{key[0]}_{key[1]:02d} change over the window {mv:.1f} | cost",
                " ".join("%.0f" % a[0] for a in R[:6]),
                "| best d %.1f h %.1f p %.1f y %.1f side %.1f roll %.1f"
                % tuple(R[0][1] * [1, 1, 1 / DEGREE, 1 / DEGREE, 1, 1 / DEGREE]),
                "| starts within 3%%: %d, spread d %.1f yaw %.1f roll %.1f"
                % (len(near), np.ptp(q[:, 0]), np.ptp(q[:, 3]), np.ptp(q[:, 5])),
                "| wheels d-lip",
                (c[:, 0] - LANDING_EDGE[t][0]).round(0),
                "bottom over road",
                np.round(air, 1),
                flush=True,
            )
    pickle.dump(D, open(FOLDER + "rest.pkl", "wb"))
