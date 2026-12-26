# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Track of the landing with roll: the painted car against the pictures, all pictures of a launch together.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/track_roll.py trk7 all A-D-1,A-E-2,B-D-3,B-E-4
    NF=36 ST=14 JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/track_roll.py trk8 stall A-D-1,A-E-2,B-D-3,B-E-4

The first call takes 2 to 10 minutes per clip and makes the first 17 pictures after the touch for all launches, the
second one 36 pictures for the cars that stop. SIDE=0.5 (tighter prior for the side of the car) was used as a check.

Input   work/jump3_clips/trk6/ (track_outline.py), scal.pkl (launch_numbers.py), atlas.npz (car_colours.py)
Output  work/jump3_clips/trk7/ and trk8/<clip>_<launch>.npz: d, h, pitch, yaw, side, roll and their errors

How: Gauss-Newton with two starts for the roll (0 and 14 degrees). Wheels and nose may not cut into the road.
"""

import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.colour_tables import colours_of_car, mix_colours
from jump3_clips.launch_reader import FOLDER, KEYS, read_launch
from jump3_clips.painted_car import DEGREE, LENGTH, box_of_car, camera_rays, colour_at, rays_on_car, rotation
from jump3_clips.road_contact import FRONT_AXLE, LANDING_EDGE, REAR_AXLE, WHEEL_RADIUS, road_height
from jump3_clips.simple_car import LAUNCH_SHIFT, MIDDLE_HEIGHT, hidden_by_walls, move_picture

COLOUR_NOISE = 55.0
FINE_RAYS = 1
STEPS = np.array([0.6, 0.5, 0.02, 0.03, 0.8, 0.05])
SIDE_TILT = dict(A=(0.0, -0.03), B=(-0.027, -0.045))  # slope of the lower road sideways at the lip and from d=115 on
WHEELS = np.array(
    [
        [LENGTH / 2 - sx, sg * yy, WHEEL_RADIUS - MIDDLE_HEIGHT]
        for sx, yy in ((FRONT_AXLE, 12.45), (REAR_AXLE, 12.75))
        for sg in (-1, 1)
    ]
)
CHIN = np.array(
    [
        [LENGTH / 2 - 1.0, -9.0, 4.0 - MIDDLE_HEIGHT],
        [LENGTH / 2 - 1.0, 9.0, 4.0 - MIDDLE_HEIGHT],
        [LENGTH / 2 - 4.5, -13.0, 3.7 - MIDDLE_HEIGHT],
        [LENGTH / 2 - 4.5, 13.0, 3.7 - MIDDLE_HEIGHT],
    ]
)


def road_surface(t, d, n):
    a, b = SIDE_TILT[t]
    return road_height(t, np.maximum(d, LANDING_EDGE[t][0])) + (a + (b - a) * np.clip((d - 57.0) / 58.0, 0, 1)) * n


def wheel_places(p):
    """places (d,h,n) of the 4 wheel centres (near front, far front, near rear, far rear) and of the lowest point of
    each
    """
    M = rotation(p)
    c = WHEELS @ M.T + [p[0], p[4], p[1]]
    ax = M[:, 1]
    dr = -(np.array([0, 0, 1.0]) - ax[2] * ax)
    dr /= np.linalg.norm(dr)
    low = c + WHEEL_RADIUS * dr - np.sign(ax[2]) * 2.65 * ax
    return c[:, [0, 2, 1]], low[:, [0, 2, 1]]


def wheel_cut_penalty(t, p):
    c, low = wheel_places(p)
    g = np.where(c[:, 0] > LANDING_EDGE[t][0] - 0.5, road_surface(t, low[:, 0], low[:, 2]) - low[:, 1], -9.0)
    q = CHIN @ rotation(p).T + [p[0], p[4], p[1]]
    e = np.where(q[:, 0] > LANDING_EDGE[t][0], road_surface(t, q[:, 0], q[:, 1]) - q[:, 2], -9.0)
    return np.clip(np.r_[g, e], 0, 6) / 0.7


def track_launch(a):
    key, out, kw = a
    l, i = key
    t = l[0]
    o_ = LAUNCH_NUMBERS[key]
    g = t + o_["car"]
    A2 = colours_of_car(g)
    v, bg, k0, win = read_launch(l, i)
    n0 = o_["n0"]
    z = np.load(FOLDER + f"trk6/{l}_{i:02d}.npz")
    tc = (o_["t_contact"] if np.isfinite(o_["t_contact"]) else o_["t_height"]) + o_["t0"]
    hv = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    hd = ~hidden_by_walls(l, hv, 1)
    D0 = {int(k): j for j, k in enumerate(z["k"])}
    ks = np.array(
        [k for k in range(int(np.ceil(tc)) - 4, int(tc) + kw.get("n", 17)) if k in D0 and z["area"][D0[k]] > 90]
    )
    n = len(ks)
    X0 = np.array([np.r_[z["P"][D0[k]], 0.0] for k in ks])
    F = []
    bgs = bg.astype(np.float32)
    b0 = dict(A=-1.9, B=0.0)[t]
    for x, k in zip(X0, ks):
        sh = z["shift"][D0[k]]
        f = cv2.GaussianBlur(v[n0 + k - k0].astype(np.float32), (0, 0), 0.5)
        bx = box_of_car(l, x, sh, 11)
        x0, y0, w, h = bx
        bgf = move_picture(bgs, sh - hv)
        F.append(
            (
                bx,
                camera_rays(l, sh, bx, FINE_RAYS),
                cv2.GaussianBlur(bgf, (0, 0), 0.5)[y0 : y0 + h, x0 : x0 + w],
                f[y0 : y0 + h, x0 : x0 + w],
                hd[y0 : y0 + h, x0 : x0 + w].astype(np.float32),
            )
        )
    TX = [mix_colours(A2, x[2]) for x in X0]

    def res(j, p):
        bx, (o, D), B, f, m = F[j]
        w, h = bx[2], bx[3]
        q, X, _ = rays_on_car(o, D, p)
        C = np.zeros((h * FINE_RAYS * w * FINE_RAYS, 4), np.float32)
        C[q, :3] = colour_at(TX[j], X)
        C[q, 3] = 1
        C = C.reshape(h * FINE_RAYS, w * FINE_RAYS, 4)
        C = cv2.resize(C, (w, h), interpolation=cv2.INTER_AREA) if FINE_RAYS > 1 else C
        C = cv2.GaussianBlur(C, (0, 0), 1.0)
        r = (C[..., :3] + (1 - C[..., 3:]) * B - f) * m[..., None]
        return (r / np.sqrt(1 + (r / 70.0) ** 2) / COLOUR_NOISE).ravel()

    def pri(k, p):
        g = np.clip((k - tc) / 6.0, 0, 1)
        bl = b0 - 0.028 * (np.clip(p[0], -60, 75) + 36.0)
        mu = np.array([p[0], 243.0, 0, 0.3 * DEGREE, bl, 0.0])
        sd = np.array(
            [
                1.0,
                1e3,
                9.0,
                (1.2 + 5.0 * g) * DEGREE,
                0.3 + float(os.environ.get("SIDE", "1.7")) * g,
                (5.0 + 25 * g) * DEGREE,
            ]
        )
        return mu, sd

    S2 = np.array([2.0, 1.8, 5.0 * DEGREE, 1.8 * DEGREE, 0.7, 4.0 * DEGREE])

    def total(X):
        c = 0.0
        for j, k in enumerate(ks):
            r = res(j, X[j])
            mu, sd = pri(k, X[j])
            c += r @ r + (((X[j] - mu) / sd) ** 2).sum() + (wheel_cut_penalty(t, X[j]) ** 2).sum()
        return c + ((np.diff(X, 2, axis=0) / S2) ** 2).sum()

    def opt(X, it=14):
        T = total(X)
        lam = 1e-3
        for _ in range(it):
            N = np.zeros((6 * n, 6 * n))
            g = np.zeros(6 * n)
            for j, k in enumerate(ks):
                p = X[j]
                r = res(j, p)
                Jm = np.stack(
                    [
                        (res(j, p + np.eye(6)[a] * STEPS[a]) - res(j, p - np.eye(6)[a] * STEPS[a])) / (2 * STEPS[a])
                        for a in range(6)
                    ],
                    1,
                )
                mu, sd = pri(k, p)
                s = slice(6 * j, 6 * j + 6)
                N[s, s] += Jm.T @ Jm + np.diag(1 / sd**2)
                g[s] += Jm.T @ r + (p - mu) / sd**2
                e = wheel_cut_penalty(t, p)
                if e.any():
                    hs = np.array([0.05, 0.05, 0.002, 0.002, 0.05, 0.002])
                    Je = np.stack(
                        [
                            (
                                wheel_cut_penalty(t, p + np.eye(6)[a] * hs[a])
                                - wheel_cut_penalty(t, p - np.eye(6)[a] * hs[a])
                            )
                            / (2 * hs[a])
                            for a in range(6)
                        ],
                        1,
                    )
                    N[s, s] += Je.T @ Je
                    g[s] += Je.T @ e
            for j in range(1, n - 1):
                e = (X[j + 1] - 2 * X[j] + X[j - 1]) / S2
                for a in range(6):
                    ix = [6 * (j - 1) + a, 6 * j + a, 6 * (j + 1) + a]
                    c = np.array([1, -2, 1.0]) / S2[a]
                    N[np.ix_(ix, ix)] += np.outer(c, c)
                    g[ix] += c * e[a]
            ok = False
            for _ in range(6):
                dl = -np.linalg.solve(N + lam * np.diag(np.diag(N)), g).reshape(n, 6)
                dl = np.clip(dl, [-4, -3, -0.12, -0.08, -2, -0.15], [4, 3, 0.12, 0.08, 2, 0.15])
                T1 = total(X + dl)
                if T1 < T:
                    ok = True
                    break
                lam = max(lam * 8, 1e-3)
            if not ok:
                break
            X = X + dl
            dT = T - T1
            T = T1
            lam *= 0.3
            if dT < 0.3:
                break
        return X, T, N

    best = None
    Ts = []
    for a in kw.get("starts", (0.0, 14.0)):
        X = X0.copy()
        u = a * DEGREE * np.clip((ks - tc - 1.0) / 4.0, 0, 1)
        X[:, 5] = u
        X[:, 0] -= 0.4 * u / DEGREE
        z1 = opt(X)
        Ts.append(z1[1])
        if best is None or z1[1] < best[1]:
            best = z1
    X, T, N = best
    se = np.sqrt(np.diag(np.linalg.inv(N))).reshape(n, 6)
    cost = np.array([float(res(j, X[j]) @ res(j, X[j])) for j in range(n)])
    cost0 = np.array([float(res(j, X0[j]) @ res(j, X0[j])) for j in range(n)])
    os.makedirs(FOLDER + out, exist_ok=True)
    np.savez_compressed(
        FOLDER + out + f"/{l}_{i:02d}.npz",
        k=ks,
        P=X,
        se=se,
        cost=cost,
        cost0=cost0,
        tc=tc,
        Ts=Ts,
        shift=np.array([z["shift"][D0[k]] for k in ks]),
    )
    return key, n, Ts, X, ks, tc, cost.sum(), cost0.sum()


LAUNCH_NUMBERS = {o["key"]: o for o in pickle.load(open(FOLDER + "scal.pkl", "rb"))}
if __name__ == "__main__":
    out = sys.argv[1]
    K = (
        [
            k
            for k in KEYS
            if LAUNCH_NUMBERS[k]["sc"] == "B"
            and k not in (("A-D-1", 11), ("B-D-3", 5))
            and k[0] in sys.argv[3].split(",")
        ]
        if sys.argv[2] == "stall"
        else [
            k
            for k in KEYS
            if LAUNCH_NUMBERS[k]["sc"] != "M"
            and k not in (("A-D-1", 11), ("B-D-3", 5))
            and k[0] in sys.argv[3].split(",")
        ]
        if sys.argv[2] == "land"
        else [(s.split("_")[0], int(s.split("_")[1])) for s in sys.argv[2].split(",")]
        if sys.argv[2] != "all"
        else [k for k in KEYS if k not in (("A-D-1", 11), ("B-D-3", 5)) and k[0] in sys.argv[3].split(",")]
    )
    t0 = time.time()
    with Pool(int(os.environ.get("NP", "4"))) as pool:
        for key, n, Ts, X, ks, tc, c, c0 in pool.imap_unordered(
            track_launch,
            [
                (
                    k,
                    out,
                    dict(
                        n=int(os.environ.get("NF", "17")),
                        starts=tuple(float(x) for x in os.environ.get("ST", "0,14").split(",")),
                    ),
                )
                for k in K
            ],
        ):
            print(
                f"{key[0]}_{key[1]:02d} {LAUNCH_NUMBERS[key]['sc']} n{n} totals",
                " ".join("%.0f" % a for a in Ts),
                "| cost %.0f (roll 0: %.0f) | roll by frame after contact:" % (c, c0),
                " ".join("%.0f:%.0f" % (k - tc, a) for k, a in zip(ks, X[:, 5] / DEGREE)),
                "| %.0fs" % (time.time() - t0),
                flush=True,
            )
