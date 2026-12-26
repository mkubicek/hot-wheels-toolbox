# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Calibrates both underside clips together: one plate for both cars, one focal length, a pose for every picture.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/joint_calibration.py [pictures per clip]

Input   work/car/reg_*.json (register_frames.py), H12.npy (align_cars.py)
Output  work/car/joint.npz; the plate lengths from four versions of the calibration
Time    about 15 seconds
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from car.plate_tools import CENTRE, LENS, PLATE, load, undistort, warp

FOLDER = "car/"


def pick_pictures(n, m):
    L = load(n)
    L.sort(key=lambda a: a[0])
    sl = np.linspace(0, L[-1][0] + 1, m + 1)
    S = [max([a for a in L if sl[i] <= a[0] < sl[i + 1]], key=lambda a: a[1], default=None) for i in range(m)]
    return [a for a in S if a]


def calibrate(m=45, f0=1800.0, sf=150.0, cshift=False, verbose=True, seed=None, drop=()):
    H12 = np.load(FOLDER + "H12.npy")
    g = PLATE["c1"]
    S = [("c1",) + a for a in pick_pictures("c1", m)] + [("c2",) + a for a in pick_pictures("c2", m)]
    S = [s for s in S if (s[0], s[1]) not in drop]
    obs = np.array([warp(np.linalg.inv(s[3]), g if s[0] == "c1" else warp(H12, g)) for s in S])
    if seed is not None:
        r_ = np.random.default_rng(seed)
        obs = obs + r_.normal(size=obs.shape) * 0.4
    gr = undistort(g, f0)
    X0 = np.c_[gr * 140, np.zeros(len(g))]
    P = []
    for uv in obs:
        ok, r, t = cv2.solvePnP(X0, undistort(uv, f0), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        P.append(np.r_[r.ravel(), t.ravel()])
    P = np.array(P)
    clip = np.array([0 if s[0] == "c1" else 1 for s in S])

    def unp(v):
        f = v[0] * 1000
        k = v[1]
        tl = v[2:4]
        cs = v[4:8].reshape(2, 2) * 100
        nrm = np.array([tl[0], tl[1], 1.0])
        a = undistort(g - cs[0], f, k)
        d = np.c_[a, np.ones(len(a))]
        s = 140 / (d @ nrm)
        Q = d * s[:, None]
        R = Ro.align_vectors([[0, 0, 1.0]], [nrm / np.linalg.norm(nrm)])[0].as_matrix()
        return f, k, (Q - [0, 0, 140]) @ R.T, v[8:].reshape(-1, 6) * np.r_[1, 1, 1, 100, 100, 100], cs

    def res(v, full=False):
        f, k, Y, p, cs = unp(v)
        R = Ro.from_rotvec(p[:, :3]).as_matrix()
        Z = np.einsum("nij,mj->nmi", R, Y) + p[:, None, 3:]
        a = Z[..., :2] / Z[..., 2:]
        e = a * (1 + k * (a**2).sum(-1, keepdims=True)) * f + CENTRE + cs[clip][:, None] - obs
        if full:
            return e
        return np.r_[e.ravel(), (f - f0) / sf * 3, (k - LENS) / 0.02 * 3, (v[4:8] / (0.3 if cshift else 1e-4))]

    v0 = np.r_[f0 / 1000, LENS, 0, 0, np.zeros(4), (P / np.r_[1, 1, 1, 100, 100, 100]).ravel()]
    s = least_squares(res, v0, loss="soft_l1", f_scale=1.0, max_nfev=300, x_scale="jac")
    f, k, Y, p, cs = unp(s.x)
    e = res(s.x, True)
    cov = np.linalg.pinv(s.jac.T @ s.jac) * max(1, 2 * s.cost / len(s.fun))
    sd = np.sqrt(np.diag(cov))
    R = Ro.from_rotvec(p[:, :3]).as_matrix()
    nrm = R[:, :, 2]
    ang = np.degrees(np.arctan2(nrm[:, :2], nrm[:, 2:]))
    if verbose:
        print(
            "%d frames, f %.0f+-%.0f, k %.3f, rms %.2f px, principal point shifts %s"
            % (len(S), f, sd[0] * 1000, k, np.sqrt((e**2).mean()), cs.round(0).tolist())
        )
        print("  tilt of C1 ref: x %.2f y %.2f +- %.2f %.2f" % (*np.degrees(np.arctan(s.x[2:4])), *np.degrees(sd[2:4])))
        for q, n in enumerate(("C1", "C2")):
            a = ang[clip == q]
            print(
                "  %s tilt x %.1f..%.1f (median %.1f), y %.1f..%.1f (median %.1f), distance %.0f..%.0f, rms %.2f"
                % (
                    n,
                    a[:, 0].min(),
                    a[:, 0].max(),
                    np.median(a[:, 0]),
                    a[:, 1].min(),
                    a[:, 1].max(),
                    np.median(a[:, 1]),
                    p[clip == q, 5].min(),
                    p[clip == q, 5].max(),
                    np.sqrt((e[clip == q] ** 2).mean()),
                )
            )
        print(
            "  mean error per plate point (px), C1 then C2\n",
            e[clip == 0].mean(0).round(1).T,
            "\n",
            e[clip == 1].mean(0).round(1).T,
        )
    return dict(f=f, k=k, Y=Y, p=p, cs=cs, S=S, clip=clip, e=e, g=g, ang=ang)


if __name__ == "__main__":
    r = calibrate(int(sys.argv[1]) if len(sys.argv) > 1 else 45)
    r2 = calibrate(45, cshift=True)
    r3 = calibrate(45, f0=1900.0)
    r4 = calibrate(45, f0=1700.0)
    np.savez(FOLDER + "joint.npz", **{k: v for k, v in r.items() if k != "S"}, i=[s[1] for s in r["S"]])

    def wh(Y):
        return [np.linalg.norm(Y[a] - Y[b]) for a, b in ((0, 10), (1, 11), (10, 11), (5, 7), (4, 8))]

    for n, q in (("base", r), ("free centre", r2), ("f 1900", r3), ("f 1700", r4)):
        d = wh(q["Y"])
        print(n, "plate lengths", np.round(d, 2), "ratio length/width %.4f" % (d[0] / d[2]))
