# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Main track of the car without roll: outline of the car model against the mask, all pictures of a launch together.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/track_outline.py car_outline.json trk6 <clip> [<launches>]

Run it for the clips A-D-1, A-E-2, B-D-3 and B-E-4, about 40 s each.

Input   work/jump3_clips/raw/ (track_single.py), cache/, wall.npz (road_kick.py), car_outline.json
Output  work/jump3_clips/trk6/<clip>_<launch>.npz: pose (d, h, pitch, yaw, side) and its error for every picture
Time    about 1 minute per clip

How: first picture after picture, then all together with a weak prior on smooth motion. Extra terms keep the car out of
the road, and let the front touch the road when the wall jolts (road_kick.py).
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.car_model import (
    COST_SCALE,
    POSE_STEPS,
    box_around_car,
    car_parts,
    clean_mask,
    fit_pose_5,
    picture_difference,
    read_outline,
)
from jump3_clips.launch_reader import FOLDER, KEYS, LAUNCHES, read_launch
from jump3_clips.road_contact import cut_penalty, first_touch, road_height
from jump3_clips.simple_car import LAUNCH_SHIFT, camera_shake, hidden_by_walls

DEGREE = np.pi / 180


def setup(key):
    l, i = key
    v, bg, k0, win = read_launch(l, i)
    tn = LAUNCHES[key]["tn"]
    n0 = int(round(tn))
    sh = np.array(LAUNCH_SHIFT[f"{l}_{i:02d}"])
    H = hidden_by_walls(l, sh, 1)
    vis = (~H).astype(np.float32)
    return l, i, v, bg, k0, tn, n0, sh, vis, H


GOT_PAST = False


def priors(k, l, q, kc, fall, d=None):
    """Mean and width of the prior of (d, h, pitch, yaw, side) for picture k; kc = picture of the first touch.
    Side: until the touch on one line for all launches, then freer.
    """
    b0 = dict(A=-1.9, B=0.0)[l[0]]
    dd = 7.0 * (k - 1) - 36.0 if d is None else d
    bl = b0 - 0.028 * (min(max(dd, -60), 75.0) + 36.0)
    if k <= kc:
        return np.array([0, 250, 0.3, 0.3 * DEGREE, bl]), np.array([1e3, 1e3, 9.0, 1.2 * DEGREE, 0.3])
    g = min((k - kc) / 8.0, 1.0)
    if GOT_PAST:
        return np.array(
            [0, (road_height(l[0], min(d, 170.0)) + 9.0) if d is not None else 243.0, 1.0 * DEGREE, 0.3 * DEGREE, bl]
        ), np.array([1e3, 3.0 + 12 * (1 - g), (4 + 32 * (1 - g)) * DEGREE, (1.3 + 2.2 * g) * DEGREE, 0.3 + 1.2 * g])
    return np.array([0, 243.0, 0.0, 0.3 * DEGREE, bl]), np.array(
        [
            1e3,
            3.0 + (60 if fall else 12 * (1 - g)),
            (6 + 30 * (1 - g)) * DEGREE if not fall else 9.0,
            (1.3 + 4 * g) * DEGREE,
            0.3 + (2.7 if not fall else 4.0) * g,
        ]
    )


def track_launch(a):
    global GOT_PAST
    key, shp, out = a
    GOT_PAST = LAUNCHES[key]["sc"] in "RXY-"
    q = read_outline(shp)
    Q = car_parts(q)
    C = np.concatenate(Q)
    l, i, v, bg, k0, tn, n0, sh, vis, H = setup(key)
    fall = LAUNCHES[key]["sc"] == "M"
    raw = {int(r[0]): r for r in np.load(FOLDER + f"raw/{l}_{i:02d}.npz")["R"]}
    tc, amp, k1 = first_touch(key)
    kc = int(np.floor(tc)) if tc is not None and k1 is not None else 12
    near = 1 if amp is not None and amp > 0.3 else 0
    dive = fall and (near == 0)
    F = {}
    P = {}
    p = None
    vel = np.array([7.0, -1.0, 0.06, 0, 0])
    kmax = min(k0 + len(v) - 1 - n0, 71)
    kst = 4 - max(0, int(round((raw[4][1] + 14) / 7.0))) if raw[4][1] > -9 else 4
    for k in range(kst, kmax + 1):
        f = v[n0 + k - k0]
        dd, fr = camera_shake(bg, f)
        al, D = clean_mask(f, bg, dd, H)
        s2 = sh + dd
        vis_area = float(((al > 0.5) * vis * (f[..., 2].astype(int) - bg[..., 2].astype(int) > 25)).sum())
        mu, sd = priors(k, l, q, kc, fall, None if p is None else p[0] + vel[0])
        r = raw.get(k)
        st = []
        if r is not None:
            st.append(np.array([r[1] - 3, r[2], r[3], mu[3], mu[4]]))
        if p is not None:
            st += [p + vel, p + 0.4 * vel, p]
        best = None
        for p0 in st:
            p0 = p0.copy()
            p0[3:] = np.clip(p0[3:], mu[3:] - 2 * sd[3:], mu[3:] + 2 * sd[3:])
            m2, s2_ = mu.copy(), sd.copy()
            if p is not None:
                m2[:3] = (p + vel)[:3]
                s2_[:3] = np.minimum(s2_[:3], [14, 10, 0.5])
            z = fit_pose_5(l, Q, q, al, vis, s2, p0, m2, s2_, it=8)
            z = (z[0], z[1], z[2] + (cut_penalty(l[0], z[0], 0) ** 2).sum(), z[3])
            if best is None or z[2] < best[2] - 1e-3:
                best = z
        pn = best[0]
        if p is not None:
            vel = 0.5 * vel + 0.5 * np.clip(pn - p, [-4, -8, -0.3, 0, 0], [13, 5, 0.3, 0, 0])
            vel[3:] = 0
        p = pn
        F[k] = (al, s2, vis_area, best[1])
        P[k] = p
        if vis_area < 120 and k > 20:
            break
    ks = np.array(sorted(P))
    X = np.array([P[k] for k in ks])
    n = len(ks)
    SD2 = np.array([1.6, 1.6, 4.0 * DEGREE, 1.2 * DEGREE, 0.6])
    # second-difference prior; looser around the landing for pitch and height
    lam = 1e-3

    def pri(X):
        r = []
        rows = []
        for t in range(1, n - 1):
            s = SD2 * (np.array([1.6, 1.8, 2.2, 1.5, 1.5]) if kc - 1 <= ks[t] <= kc + 10 else np.ones(5))
            s = s * np.array([0.22, 1, 1, 1, 1]) if GOT_PAST and ks[t] >= kc + 8 else s
            e = (X[t + 1] - 2 * X[t] + X[t - 1]) / s
            r.append(e)
            rows.append((t, 1 / s))
        return np.array(r), rows

    def kindof(k):
        return 1 if (kc + 1 <= k <= kc + 4 and not dive and near) else 0

    def total(X):
        c = 0
        ci = []
        for t, k in enumerate(ks):
            al, s2, va, _ = F[k]
            B = box_around_car(l, C, q, X[t], s2)
            r = picture_difference(l, Q, q, X[t], al, vis, s2, B)
            w = 1.0 if va > 250 else 0.15
            mu, sd = priors(k, l, q, kc, fall, X[t][0])
            ex = cut_penalty(l[0], X[t], kindof(k))
            c += w * (r @ r) / COST_SCALE + (((X[t] - mu) / sd) ** 2).sum() + (ex @ ex)
            ci.append(r @ r)
        e, _ = pri(X)
        return c + (e**2).sum(), np.array(ci)

    T0, ci = total(X)
    for it in range(14):
        N = np.zeros((5 * n, 5 * n))
        g = np.zeros(5 * n)
        for t, k in enumerate(ks):
            al, s2, va, _ = F[k]
            B = box_around_car(l, C, q, X[t], s2)
            r = picture_difference(l, Q, q, X[t], al, vis, s2, B)
            w = (1.0 if va > 250 else 0.15) / COST_SCALE
            Jp = np.stack(
                [
                    (
                        picture_difference(l, Q, q, X[t] + np.eye(5)[j] * POSE_STEPS[j], al, vis, s2, B)
                        - picture_difference(l, Q, q, X[t] - np.eye(5)[j] * POSE_STEPS[j], al, vis, s2, B)
                    )
                    / (2 * POSE_STEPS[j])
                    for j in range(5)
                ],
                1,
            )
            mu, sd = priors(k, l, q, kc, fall, X[t][0])
            s = slice(5 * t, 5 * t + 5)
            N[s, s] += w * Jp.T @ Jp + np.diag(1 / sd**2)
            g[s] += w * Jp.T @ r + (X[t] - mu) / sd**2
            ex = cut_penalty(l[0], X[t], kindof(k))
            hs = np.array([0.05, 0.05, 0.002, 1, 1])
            Je = np.stack(
                [
                    (
                        cut_penalty(l[0], X[t] + np.eye(5)[j] * hs[j], kindof(k))
                        - cut_penalty(l[0], X[t] - np.eye(5)[j] * hs[j], kindof(k))
                    )
                    / (2 * hs[j])
                    if j < 3
                    else np.zeros(len(ex))
                    for j in range(5)
                ],
                1,
            )
            N[s, s] += Je.T @ Je
            g[s] += Je.T @ ex
        e, rows = pri(X)
        for (t, w), ee in zip(rows, e):
            for j in range(5):
                ix = [5 * (t - 1) + j, 5 * t + j, 5 * (t + 1) + j]
                c = np.array([1, -2, 1.0]) * w[j]
                N[np.ix_(ix, ix)] += np.outer(c, c)
                g[ix] += c * ee[j]
        ok = False
        for _ in range(5):
            dl = -np.linalg.solve(N + lam * np.diag(np.diag(N)), g).reshape(n, 5)
            dl = np.clip(dl, [-6, -5, -0.2, -0.06, -3], [6, 5, 0.2, 0.06, 3])
            T1, ci1 = total(X + dl)
            if T1 < T0:
                ok = True
                break
            lam = max(lam * 8, 1e-3)
        if not ok:
            break
        X = X + dl
        dT = T0 - T1
        T0 = T1
        ci = ci1
        lam *= 0.3
        if dT < 0.5:
            break
    cov = np.linalg.inv(N)
    se = np.sqrt(np.diag(cov)).reshape(n, 5)
    np.savez_compressed(
        FOLDER + out + f"/{l}_{i:02d}.npz",
        k=ks,
        P=X,
        se=se,
        cost=ci,
        area=np.array([F[k][2] for k in ks]),
        shift=np.array([F[k][1] for k in ks]),
        tn=tn,
        n0=n0,
        tc=np.nan if tc is None else tc,
        amp=np.nan if amp is None else amp,
    )
    return key, n, T0


if __name__ == "__main__":
    shp, out = sys.argv[1:3]
    os.makedirs(FOLDER + out, exist_ok=True)
    K = [k for k in KEYS if len(sys.argv) < 4 or k[0] in sys.argv[3].split(",")]
    if len(sys.argv) > 4:
        K = [k for k in K if k[1] in [int(x) for x in sys.argv[4].split(",")]]
    with Pool(4) as pool:
        for r in pool.imap_unordered(track_launch, [(k, shp, out) for k in K]):
            print(r[0], r[1], "%.0f" % r[2], flush=True)
