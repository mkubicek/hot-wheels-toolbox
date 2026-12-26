# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""RESULT: size of the car in mm. Fits the wire model to the mean pictures of the car in front of the starter.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/size_in_clips.py

Input   work/clips/cam2_B-D-3.json, cam2_B-E-4.json (clips/clip_cameras.py). The places of wheels, nose and tail in the
        mean pictures of return_pictures.py were read by eye and are typed here.
Output  mm per plate unit: 0.947 +- 0.013. car_numbers.py uses 0.949 +- 0.012, the mean of three such estimates.
Time    about 10 seconds
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import car.wire_model as M

np.set_printoptions(precision=2, suppress=True, linewidth=200)


def clip_camera(l):
    c = json.load(open(f"clips/cam2_{l}.json"))
    p = np.array(c["p"])
    R = Ro.from_rotvec(p[:3]).as_matrix()
    return R, p[3:], c["f"], c["k"], -R.T @ p[3:]


def projection(l):
    R, t, f, k, C = clip_camera(l)

    def pr(X):
        Y = X @ R.T + t
        a = Y[..., :2] / Y[..., 2:]
        return a * (1 + k * (a**2).sum(-1, keepdims=True)) * f + [960, 540]

    return pr, C


CURVES = M.curves()
ROAD_ANGLE = np.arctan2(
    (M.FRONT_AXLE - M.FRONT_RADIUS) - (M.REAR_AXLE - M.REAR_RADIUS), M.WHEELBASE
)  # road line in the car frame rises towards the nose by this angle


# car frame -> frame of the track. The wheels stand on the plane y = h + slope.(x-px, z-pz). (px, pz) is
# the place on the road under the middle of the wheelbase, yaw the direction of the nose, atan2(z, x).
def place_car(X, s, yaw, px, pz, h, slope=(0.0, 0.0), roll=0.0):
    n = np.array([-slope[0], 1.0, -slope[1]])
    n /= np.linalg.norm(n)
    fw = np.array([np.cos(yaw), 0, np.sin(yaw)])
    fw -= n * (fw @ n)
    fw /= np.linalg.norm(fw)
    right = np.cross(fw, n)
    # car axes: rotate about 'right' so that the road line of the car coincides with the plane
    c, sn = np.cos(ROAD_ANGLE), np.sin(ROAD_ANGLE)
    ex = c * fw - sn * n
    ey = sn * fw + c * n  # car x axis points slightly down
    o = np.array([M.WHEELBASE / 2, (M.REAR_AXLE - M.REAR_RADIUS + M.FRONT_AXLE - M.FRONT_RADIUS) / 2, 0.0])
    Y = (np.asarray(X) - o) * s
    return Y[..., :1] * ex + Y[..., 1:2] * ey + Y[..., 2:] * right + np.array([px, h, pz])


project_clip3, _ = projection("B-D-3")
project_clip4, _ = projection("B-E-4")


def pr(X):
    return (project_clip3(X) * 1.0 + project_clip4(X) * 1.0) / 2


# pixels: front wheel, rear wheel, their lower edges, left end, right end
READINGS = {
    1240: (1257.2, 1327.25, 964.3, 965.1, 1239.0, 1345.0),
    1235: (1252.3, 1322.2, 964.2, 965.0, 1234.3, 1339.8),
    1230: (1246.7, 1316.3, 963.8, 964.9, 1229.0, 1334.2),
    1225: (1241.6, 1310.8, 963.7, 964.9, 1223.6, 1329.2),
}
READING_ERROR = np.array([0.8, 0.8, 0.8, 0.9, 1.6, 1.6])


def forecast(s, yaw, px_, pz, h, sl):
    P = {k: pr(place_car(CURVES[k], s, yaw, px_, pz, h, sl)) for k in ("FLo", "RLo", "nose", "tail", "lip")}
    f, r = P["FLo"], P["RLo"]
    return np.array(
        [
            (f[:, 0].max() + f[:, 0].min()) / 2,
            (r[:, 0].max() + r[:, 0].min()) / 2,
            f[:, 1].max(),
            r[:, 1].max(),
            min(P["nose"][:, 0].min(), P["lip"][:, 0].min()),
            P["tail"][:, 0].max(),
        ]
    )


def fit_size(travel=True, seed=None, use=(0, 1, 2, 3, 4, 5), ssl=0.03):
    K = list(READINGS)
    u = list(use)
    g = np.random.default_rng(seed) if seed is not None else None
    off = g.normal(size=6) * READING_ERROR if g is not None else np.zeros(6)
    pr0 = np.array([29.0, 0, 0])
    if g is not None:
        pr0 = pr0 + g.normal(size=3) * [1.0, ssl / 2, ssl / 2]

    def res(v):
        s, h, sx, sz = v[:4]
        w = v[4:].reshape(-1, 3)
        r = [
            ((forecast(s, a[0], a[1] * 100, a[2] * 100, h, (sx, sz)) - np.array(READINGS[k]) - off) / READING_ERROR)[u]
            for a, k in zip(w, K)
        ]
        r = np.concatenate(r) / np.sqrt(len(K))
        e = [(h - pr0[0]) / 1.0, (sx - pr0[1]) / ssl, (sz - pr0[2]) / ssl]
        if travel:
            tr = np.arctan2(w[0, 2] - w[-1, 2], w[0, 1] - w[-1, 1]) % (2 * np.pi) + np.pi
            e.append((w[:, 0].mean() - tr) / np.radians(2.5))
        return np.r_[r, e]

    v0 = np.r_[
        0.95, 29.0, 0.0, 0.0, np.ravel([[np.radians(214), 1.40 - 0.03 * i, 2.75 - 0.03 * i] for i in range(len(K))])
    ]
    s = least_squares(res, v0, x_scale=np.r_[0.05, 1.0, 0.03, 0.03, np.tile([0.1, 0.1, 0.1], len(K))])
    return s, res


if __name__ == "__main__":
    for nm, kw in (
        ("all, yaw = direction of travel", {}),
        ("all, yaw free", dict(travel=False)),
        ("no nose", dict(use=(0, 1, 2, 3, 5))),
        ("wheels only", dict(use=(0, 1, 2, 3))),
        ("ends + wheel x", dict(use=(0, 1, 4, 5))),
    ):
        s, res = fit_size(**kw)
        v = s.x
        sd = np.sqrt(np.diag(np.linalg.pinv(s.jac.T @ s.jac)))
        w = v[4:].reshape(-1, 3)
        r = np.mean(
            [
                forecast(v[0], a[0], a[1] * 100, a[2] * 100, v[1], (v[2], v[3])) - np.array(READINGS[k])
                for a, k in zip(w, READINGS)
            ],
            0,
        )
        print(
            "%-32s scale %.4f+-%.4f height %.1f slope %.3f %.3f yaw %.1f cost %.2f residuals px"
            % (nm, v[0], sd[0], v[1], v[2], v[3], np.degrees(w[:, 0].mean()), s.cost),
            r.round(1),
        )
    a = np.array([fit_size(seed=q)[0].x[0] for q in range(24)])
    print("24 trials with disturbed readings: scale %.4f+-%.4f" % (a.mean(), a.std()))
