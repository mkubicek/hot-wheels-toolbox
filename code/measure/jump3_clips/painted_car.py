"""The car with its own colours: colour over length and angle around the long axis, drawn by rays from the camera.

Imported by car_colours.py and track_roll.py. A pose has six numbers here: d, h, pitch, yaw, side, roll (far side down
is plus).
"""

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from trimesh.ray.ray_pyembree import RayMeshIntersector

import jump3_clips.simple_car as _car
from jump3_clips.car_model import car_parts, read_outline
from jump3_clips.launch_reader import EDGE, FORWARD, SIDEWAYS, UP
from jump3_clips.simple_car import CAMERA_FIX, CLIP_FIX, MIDDLE_HEIGHT, WINDOW, to_pixels

CAR = read_outline("car_outline.json")
LENGTH = CAR["L"]
DEGREE = np.pi / 180
ANGLES = 72
SLICES = 71  # atlas: 1 mm x 5 deg


def car_mesh():
    V = []
    F = []
    n = 0
    for p in car_parts(CAR):
        x = np.c_[LENGTH / 2 - p[:, 0], p[:, 1], p[:, 2] - MIDDLE_HEIGHT]
        H = ConvexHull(x, qhull_options="QJ")
        f = H.simplices.copy()
        c = x[H.vertices].mean(0)
        for j, t in enumerate(f):
            a, b, d = x[t]
            if np.dot(np.cross(b - a, d - a), a - c) < 0:
                f[j] = t[::-1]
        V.append(x)
        F.append(f + n)
        n += len(x)
    return trimesh.Trimesh(np.concatenate(V), np.concatenate(F), process=False)


CAR_MESH = car_mesh()
RAYS = RayMeshIntersector(CAR_MESH)
NORMALS = CAR_MESH.face_normals
CORNERS = CAR_MESH.triangles[:, 0]
AXES = np.stack([FORWARD, SIDEWAYS, UP], 1)  # columns


def rotation(p):
    c, s = np.cos, np.sin
    r = -p[5]
    R1 = np.array([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]])
    t = p[2]
    R2 = np.array([[c(t), 0, s(t)], [0, 1, 0], [-s(t), 0, c(t)]])
    y = p[3]
    R3 = np.array([[c(y), -s(y), 0], [s(y), c(y), 0], [0, 0, 1]])
    return R3 @ R2 @ R1


def camera_rays(l, shift, box, ss=1):
    """origin and directions (A frame) for the pixel centres of the window box"""
    R, tr, f, k = camera_of_track(l)
    x0, y0, w, h = box
    W = WINDOW[l[0]]
    g = (np.arange(w * ss) + 0.5) / ss - 0.5
    gy = (np.arange(h * ss) + 0.5) / ss - 0.5
    U, V = np.meshgrid(g + x0 + W[0], gy + y0 + W[1])
    a = (np.stack([U.ravel(), V.ravel()], 1) - [960, 540] - CAMERA_FIX[l[0]][1] - CLIP_FIX[l] - shift) / f
    b = a.copy()
    for _ in range(4):
        b = a / (1 + k * (b**2).sum(1))[:, None]
    Ri = np.linalg.inv(R)
    D = np.c_[b, np.ones(len(b))] @ Ri.T
    return -Ri @ tr, D / np.linalg.norm(D, axis=1)[:, None]


def camera_of_track(l):
    return _car._cameras[l[0]]


def rays_on_car(o, D, p):
    """-> index of rays that meet the car, their place in the car frame, cos of incidence"""
    M = AXES @ rotation(p)
    t = EDGE + p[0] * FORWARD + p[4] * SIDEWAYS + p[1] * UP
    oc = (o - t) @ M
    Dc = D @ M
    tri = RAYS.intersects_first(np.broadcast_to(oc, Dc.shape), Dc)
    j = np.where(tri >= 0)[0]
    n = NORMALS[tri[j]]
    q = ((CORNERS[tri[j]] - oc) * n).sum(1) / ((Dc[j] * n).sum(1) - 1e-12)
    return j, oc + q[:, None] * Dc[j], -(Dc[j] * n).sum(1)


def colour_place(X):
    s = np.clip(LENGTH / 2 - X[:, 0], 0, SLICES - 1.001)
    ph = (np.arctan2(X[:, 2], X[:, 1]) / (2 * np.pi) * ANGLES) % ANGLES
    return s, ph


def colour_at(T, X):
    s, ph = colour_place(X)
    a = s.astype(int)
    b = ph.astype(int)
    u = (s - a)[:, None]
    v = (ph - b)[:, None]
    b2 = (b + 1) % ANGLES
    b = b % ANGLES
    return (1 - u) * (1 - v) * T[a, b] + u * (1 - v) * T[a + 1, b] + (1 - u) * v * T[a, b2] + u * v * T[a + 1, b2]


def box_of_car(l, p, shift, m=7):
    W = WINDOW[l[0]]
    M = AXES @ rotation(p)
    P = CAR_MESH.vertices @ M.T + EDGE + p[0] * FORWARD + p[4] * SIDEWAYS + p[1] * UP
    u = to_pixels(l, P) + shift - [W[0], W[1]]
    a = np.floor(u.min(0) - m).astype(int)
    e = np.ceil(u.max(0) + m).astype(int)
    x0, y0 = min(max(a[0], 0), W[2] - 9), min(max(a[1], 0), W[3] - 9)
    return x0, y0, max(min(e[0], W[2]), x0 + 8) - x0, max(min(e[1], W[3]), y0 + 8) - y0
