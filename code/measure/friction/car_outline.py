# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""A simple solid car that can be placed on the driving line and drawn into the clips as an outline.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/car_outline.py

Other scripts import it. Started by itself it prints the line: length, places of some angles, heading.

Input   work/route/geo.npz (car_line.py), work/clips/cam2_<clip>.json, work/photos/T_B_to_A.npy and the driving lines
Time    less than 1 second
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.bend_strips import driving_lines

WHEEL_BASE = 43.0  # wheel base, mm


def car_solids(p):
    """p: L,W,n (plan), hF,hR (hood, trunk height), H roof, xc0,xc1 (cabin foot), xr0,xr1 (roof). Points of two convex
    solids, car frame x forward, y up from the road, z right
    """
    L, W, n, hF, hR, H, xc0, xc1, xr0, xr1 = p
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / n) * L / 2
    z = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / n) * W / 2
    top = hF + (hR - hF) * (0.5 - x / L)
    body = np.r_[
        np.c_[x * 0.98, np.full(40, 2.5), z * 0.95],
        np.c_[x, np.full(40, 6.0), z],
        np.c_[x * 0.985, top - 1.5, z * 0.97],
        np.c_[x * 0.95, top, z * 0.88],
    ]
    w1, w2 = W * 0.44, W * 0.35
    cab = np.array(
        [
            [x_, y_, s * w]
            for x_, y_, w in ((xc0, min(hF, hR) - 2, w1), (xc1, min(hF, hR) - 2, w1), (xr0, H, w2), (xr1, H, w2))
            for s in (-1, 1)
        ]
    )
    return body, cab


P0 = np.array([74.0, 30.0, 4.0, 13.0, 15.0, 22.0, -27.0, 14.0, -16.0, 2.0])


class Path:
    """polyline with arc length, road level, for the car: B = bend + green ramp (s=0 at 124 deg), J = straight flight
    after the loop end (s=0 at the edge)
    """

    def __init__(p, X):
        p.X = X
        p.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, [0, 2]], axis=0), axis=1))]

    def at(p, s):
        return np.array([np.interp(s, p.s, p.X[:, k]) for k in range(3)]).T


def make_lines():
    """driving line of the car's base centre (A's frame): banked bend (geo.npz) and the green ramp; B.bank = lean of
    the road in degrees (outer side up) along B.s; J = edge and direction of jump 2
    """
    (u1, P1), (s2, P2), (u3, P3) = driving_lines()
    g = np.load("route/geo.npz")
    th = g["th"]
    q = np.radians(th)
    tR = P3[5] - P3[0]
    tR[1] = 0
    tR /= np.linalg.norm(tR)
    n = np.array([-tR[2], 0, tR[0]])
    E = np.array([np.interp(0, u3, P3[:, 0]), 0, np.interp(0, u3, P3[:, 2])])
    d = np.arange(-76, 121, 1.0)
    G = E + d[:, None] * tR + 3.0 * n
    G[:, 1] = np.interp(d, [-95, -70, -45, -20, -10, 0, 200], [269.7, 268.6, 267.4, 266.9, 266.3, 265.5, 265.5])
    k = th <= 421
    X = np.c_[-100 + g["r"] * np.cos(q), g["h"], -250 + g["r"] * np.sin(q)]
    X = np.r_[X[k], G]
    bk = np.r_[g["bank"][k], np.interp(d, [-76, -50], [4.0, 0.0])]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, [0, 2]], axis=0), axis=1))]
    q = np.arange(0, s[-1], 1.0)
    Y = np.c_[[gaussian_filter1d(np.interp(q, s, X[:, k_]), v, mode="nearest") for k_, v in ((0, 5), (1, 5), (2, 5))]].T
    B = Path(Y)
    B.bank = gaussian_filter1d(np.interp(q, s, bk), 5, mode="nearest")
    ang = np.degrees(np.unwrap(np.arctan2(Y[:, 2] + 250, Y[:, 0] + 100)))
    ang += 360 * np.round((124 - ang[0]) / 360)
    B.ang = ang
    B.th = np.arange(124, 424.0)
    B.sth = np.interp(B.th, ang[:650], B.s[:650])
    D = (Y - E) @ tR
    i0 = int(np.argmin(np.abs(D - (-80)) + 1e3 * (B.s < 500)))
    B.sd = lambda u: np.interp(u, D[i0:], B.s[i0:])
    B.d = D
    B.E = E
    B.tR = tR
    B.n = n
    dJ = P1[60] - P1[0]
    dJ[1] = 0
    dJ /= np.linalg.norm(dJ)
    O = np.array([np.interp(0, u1, P1[:, k]) for k in range(3)])
    O[1] = 295.8
    return B, dict(O=O, t=dJ)


def lean_frame(F, a):
    c, s = np.cos(a), np.sin(a)
    f, u, r = F
    return np.array([f, c * u + s * r, c * r - s * u])


class ClipCamera:
    def __init__(s, l, box):
        c = json.load(open(f"clips/cam2_{l}.json"))
        p, s.f, s.k = np.array(c["p"]), c["f"], c["k"]
        s.R = Ro.from_rotvec(p[:3]).as_matrix()
        s.t = p[3:]
        s.l = l
        s.box = box
        s.C = -s.R.T @ s.t
        if l[0] == "B":
            T = np.linalg.inv(np.load("photos/T_B_to_A.npy"))
            s.A, s.b = T[:3, :3], T[:3, 3]
        else:
            s.A, s.b = np.eye(3), np.zeros(3)

    def px(s, P):
        """points in A's frame -> pixel in the crop"""
        Y = (P @ s.A.T + s.b) @ s.R.T + s.t
        a = Y[:, :2] / Y[:, 2:]
        return a * (1 + s.k * (a**2).sum(1))[:, None] * s.f + [960 - s.box[0], 540 - s.box[1]]

    def dist(s, P):
        return np.linalg.norm((P @ s.A.T + s.b) - s.C, axis=1)

    def rays(s):
        x, y, w, h = s.box
        g = np.stack(np.meshgrid(np.arange(w) + x - 960.0, np.arange(h) + y - 540.0), -1).reshape(-1, 2) / s.f
        a = g.copy()
        for _ in range(8):
            a = g / (1 + s.k * (a**2).sum(1))[:, None]
        d = np.c_[a, np.ones(len(a))] @ s.R
        return s.C, d / np.linalg.norm(d, axis=1, keepdims=True)


def car_pose(P, s, lat=0.0, roll=None, dh=0.0):
    """points car -> world for centre at arc s on path P (both axles on the line), leaning with the road; lat: sideways
    shift within the road plane (to the right = inwards), dh: lift along the road normal
    """
    a, b = P.at(np.array([s - WHEEL_BASE / 2, s + WHEEL_BASE / 2]))
    f = b - a
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    F = lean_frame(np.array([f, np.cross(r, f), r]), np.radians(np.interp(s, P.s, P.bank) if roll is None else roll))
    return (a + b) / 2 + lat * F[2] + dh * F[1], F


def outline_picture(cam, solids, C, F, shift=(0, 0), size=None):
    """anti-aliased outline picture (0..1) of the car: C centre on the road, F rows = forward, up, right"""
    w, h = size or (cam.box[2], cam.box[3])
    I = np.zeros((h, w), np.uint8)
    for S in solids:
        q = cam.px(C + S @ F) + shift
        H = cv2.convexHull(q.astype(np.float32))
        cv2.fillConvexPoly(I, np.round(H * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    return I


if __name__ == "__main__":
    B, J = make_lines()
    print(
        "bend+ramp line: length %.0f, 246 deg at %.1f, 360 deg at %.1f, ramp d=-60 at %.1f, edge at %.1f"
        % (B.s[-1], np.interp(246, B.th, B.sth), np.interp(360, B.th, B.sth), B.sd(-60), B.sd(0))
    )
    print("jump", J)
    dx = np.gradient(B.X[:, 0]), np.gradient(B.X[:, 2])
    psi = np.degrees(np.unwrap(np.arctan2(dx[1], dx[0])))
    print("heading every 30 mm", [(int(s), round(float(p), 0)) for s, p in zip(B.s[::30], psi[::30])])
