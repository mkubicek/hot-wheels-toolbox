"""First, simple model of the car, the camera near jump 3, the mask "car or not", and the fit of a pose to one picture.

Imported by the other scripts of this folder. Input: work/jump3_clips/bgshift.json (picture_shift.py),
work/photos/T_B_to_A.npy, work/clips/cam2_<clip>.json.

A pose is d, h (middle of the car), pitch (nose down is plus), and later yaw, side and roll.
"""

import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

from jump3_clips.launch_reader import EDGE, FOLDER, FORWARD, SIDEWAYS, UP
from jump3_clips.picture_shift import find_shift

LAUNCH_SHIFT = json.load(open(FOLDER + "bgshift.json"))
TBA = np.load("photos/T_B_to_A.npy")
TAB = np.linalg.inv(TBA)
# Read by hand from the edges of the track in one picture per clip, in pixels: the camera of clips/clip_cameras.py is
# off by about one pixel at jump 3.
CAMERA_FIX = {"A": ("A-E-2", np.array([1.0, -1.05])), "B": ("B-E-4", np.array([-0.2, -1.2]))}
CLIP_FIX = {
    "A-D-1": np.array([-1.60, -0.60]),
    "A-E-2": np.zeros(2),
    "B-D-3": np.array([-0.65, -0.38]),
    "B-E-4": np.zeros(2),
}
_cameras = {}
for t in "AB":
    c = json.load(open(f"clips/cam2_{CAMERA_FIX[t][0]}.json"))
    p = np.array(c["p"])
    R = Ro.from_rotvec(p[:3]).as_matrix()
    tr = p[3:]
    if t == "B":
        R2 = R @ TAB[:3, :3]
        tr = R @ TAB[:3, 3] + tr
        R = R2  # points are given in A's frame
    _cameras[t] = (R, tr, c["f"], c["k"])


def to_pixels(l, P):
    """A-frame points (n,3) -> pixels of the empty reference picture (still) of this clip, corrected locally"""
    R, tr, f, k = _cameras[l[0]]
    Y = P @ R.T + tr
    a = Y[:, :2] / Y[:, 2:]
    return a * (1 + k * (a**2).sum(1))[:, None] * f + [960, 540] + CAMERA_FIX[l[0]][1] + CLIP_FIX[l]


WINDOW = dict(A=(580, 460, 340, 220), B=(470, 468, 340, 220))
# what hides the car (window pixels of A-E-2 / B-E-4, edge based): near blue wall and the green post on the right
NEAR_WALL = dict(
    A=[
        (0, 147),
        (60, 145.6),
        (112.5, 145),
        (127.5, 142.2),
        (170, 136.2),
        (198.75, 131.2),
        (220, 126.5),
        (245, 122.6),
        (248.6, 124.5),
        (249.2, 152),
        (227.5, 157.9),
        (200, 163.3),
        (170, 171.2),
        (150, 175.6),
        (137, 178.2),
        (137, 183),
        (0, 187),
    ],
    B=[
        (0, 148.5),
        (60, 147.2),
        (112.5, 146),
        (122.5, 142.8),
        (170, 136.2),
        (200, 130),
        (220, 126.2),
        (238.7, 121.9),
        (245, 123),
        (246.5, 149.6),
        (225.6, 156.2),
        (200, 163.2),
        (167.5, 170.4),
        (135, 178),
        (135, 183),
        (0, 188),
    ],
)
POST = dict(
    A=[
        (278.6, 0),
        (278.6, 92.3),
        (269, 92.3),
        (267.2, 118.5),
        (256.2, 125.8),
        (256.2, 160.2),
        (243.6, 176.3),
        (247, 220),
        (340, 220),
        (340, 0),
    ],
    B=[
        (277.2, 0),
        (277.2, 91.3),
        (267.2, 91.3),
        (266.2, 120.8),
        (254.8, 126.8),
        (254.4, 160.2),
        (242.6, 176.4),
        (246, 220),
        (340, 220),
        (340, 0),
    ],
)


def hidden_by_walls(l, shift=(0, 0), grow=0.0):
    """1 where something in front hides the car"""
    m = np.zeros((220, 340), np.uint8)
    s = CLIP_FIX[l] + np.asarray(shift)
    for Q in (NEAR_WALL[l[0]], POST[l[0]]):
        cv2.fillPoly(m, [np.int32(np.round((np.array(Q) + s - 0.5) * 16))], 1, shift=4)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(grow) + 1,) * 2))
    return m > 0


# ---- shape: s = distance behind the nose tip, y half width, z above the ground plane (wheel bottoms)
FIRST_SHAPE = dict(
    L=72.0,
    hw=1.0,
    zb=3.0,
    zn=8.5,
    zh=12.5,
    sh=22.0,
    zr=21.0,
    r1=33.0,
    r2=45.0,
    zt=15.5,
    yr=10.5,
    zs=13.0,
    wr=6.7,
    oh=14.3,
    wb=46.4,
    nl=5.0,
)


def simple_car_parts(q):
    L, k = q["L"], q["hw"]
    f = L / 72.0
    pr = [(L - 7 * f, 14.8), (L - 3.5 * f, 13.0), (L - 1.0 * f, 8.5), (L, 4.0)]

    def ring(pts, z):
        return [(s, sg * y * k, z) for s, y in pts for sg in (-1, 1)]

    F = ring([(0, q["nl"]), (1.5, 10.0), (5.0, 14.3), (q["sh"], 15.0)], q["zb"]) + [
        (s, sg * y * k, z)
        for (s, y, z) in (
            (0.3, q["nl"], q["zn"]),
            (1.8, 9.6, q["zn"] + 0.4),
            (5.0, 13.6, q["zn"] + 1.2),
            (q["sh"], 14.6, q["zh"]),
        )
        for sg in (-1, 1)
    ]
    M = (
        ring([(q["sh"], 14.8), (L - 20 * f, 14.8)] + pr, q["zb"])
        + ring([(q["sh"], 14.6), (L - 20 * f, 14.6), (L - 7 * f, 14.6)], q["zs"])
        + [
            (s, sg * y * k, z)
            for s, y, z in ((L - 3.5 * f, 12.6, q["zt"] - 1.0), (L - 0.6 * f, 8.0, q["zt"] - 1.5))
            for sg in (-1, 1)
        ]
    )
    G = (
        ring([(q["sh"], 13.0), (L - 3.0 * f, 12.0)], q["zs"] - 1)
        + [(q["r1"], sg * q["yr"] * k, q["zr"]) for sg in (-1, 1)]
        + [(q["r2"], sg * q["yr"] * k, q["zr"]) for sg in (-1, 1)]
        + [
            (L - 2.0 * f + q.get("te", 0.0), sg * yy * k, q["zt"] - zz)
            for sg in (-1, 1)
            for yy, zz in ((q["yr"] * 0.95, 0.0), (q.get("yt", 11.0), 2.0))
        ]
    )
    W = []
    a = np.linspace(0, 2 * np.pi, 17)[:-1]
    r = q.get("kr", 0.0965) * L  # wheels: places and size as seen on the underside pictures
    for sx, yo in ((0.198 * L, 0.228 * L * q.get("kw", 1.0)), ((0.198 + 0.6448) * L, 0.2113 * L * q.get("kw", 1.0))):
        for sg in (-1, 1):
            W.append([(sx + r * np.cos(v), sg * y, r + r * np.sin(v)) for v in a for y in (yo, yo - 5.5)])
    return [np.array(p, float) for p in [F, M, G] + W]


MIDDLE_HEIGHT = 9.0


def place_points(P, q, d, h, th, b=0.0, yaw=0.0, roll=0.0):
    """car points (s,y,z) -> A frame. (d,h) = the car's middle: s=L/2, z=9 mm above the wheel bottoms; th nose-down
    (rad)
    """
    X = q["L"] / 2 - P[:, 0]
    Y = P[:, 1]
    Z = P[:, 2] - MIDDLE_HEIGHT
    if roll:
        Y, Z = Y * np.cos(roll) - Z * np.sin(roll), Y * np.sin(roll) + Z * np.cos(roll)
    dx, dz = X * np.cos(th) + Z * np.sin(th), -X * np.sin(th) + Z * np.cos(th)
    if yaw:
        dx, Y = dx * np.cos(yaw) - Y * np.sin(yaw), dx * np.sin(yaw) + Y * np.cos(yaw)
    return EDGE + (d + dx)[:, None] * FORWARD + (b + Y)[:, None] * SIDEWAYS + (h + dz)[:, None] * UP


FINE = 4


def silhouette(l, Q, q, pose, shift, box):
    """silhouette 0..1 on the window box (x0,y0,w,h)"""
    x0, y0, w, h = box
    W = WINDOW[l[0]]
    m = np.zeros((h * FINE, w * FINE), np.uint8)
    n = [len(p) for p in Q]
    u = to_pixels(l, place_points(np.concatenate(Q), q, *pose)) + shift - [W[0] + x0, W[1] + y0]
    u = (u + 0.5) * FINE - 0.5
    a = 0
    for k in n:
        H = cv2.convexHull(u[a : a + k].astype(np.float32))
        cv2.fillConvexPoly(m, np.int32(np.round(H * 16)), 255, shift=4)
        a += k
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def move_picture(bg, d):
    H, W = bg.shape[:2]
    return cv2.warpAffine(
        bg,
        np.float32([[1, 0, -d[0]], [0, 1, -d[1]]]),
        (W, H),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


_grey = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def camera_shake(bg, f):
    """how far this frame's picture is moved against the empty picture (shake), from everything that does not change"""
    D = np.abs(f.astype(np.int16) - bg.astype(np.int16)).max(2)
    m = cv2.dilate((cv2.blur(D.astype(np.float32), (5, 5)) > 35).astype(np.uint8), np.ones((13, 13), np.uint8)) == 0
    m[:6] = m[-6:] = False
    m[:, :6] = m[:, -6:] = False
    if m.mean() < 0.4:
        return np.zeros(2), 0.0
    return find_shift(_grey(bg), _grey(f), m, it=4), float(m.mean())


def car_mask(f, bg, d=None):
    """car or not, 0..1: difference to the empty picture (moved by d), scaled by the strongest difference within 2 px"""
    b = bg if d is None else move_picture(bg, d)
    D = np.abs(f.astype(np.float32) - b.astype(np.float32)).max(2)
    M = np.maximum(cv2.dilate(D, np.ones((5, 5), np.uint8)), 42.0)
    a = np.clip(D / M, 0, 1).astype(np.float32)
    a = np.where(D > 70, np.maximum(a, 0.9), a)
    c = cv2.morphologyEx(a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return c, D


def difference(p, l, Q, q, al, vis, shift, box, b):
    x0, y0, w, h = box
    r = silhouette(l, Q, q, (p[0], p[1], p[2], b, q.get("yaw" + l[0], 0.0), q.get("roll" + l[0], 0.0)), shift, box)
    r = cv2.GaussianBlur(r, (0, 0), 0.8)
    return ((r - al) * vis).ravel()


def fit_pose(l, Q, q, al, vis, shift, p0, b, it=12, box=None, fix=None, prior=None):
    """Gauss-Newton on (d,h,th) with numeric derivatives. al,vis: whole window"""
    p = np.array(p0, float)
    st = np.array([0.6, 0.45, 0.02])
    W = WINDOW[l[0]]
    lam = 1e-3

    def bx(p):
        u = (
            to_pixels(l, place_points(np.concatenate(Q), q, p[0], p[1], p[2], b, q.get("yaw" + l[0], 0.0)))
            + shift
            - [W[0], W[1]]
        )
        a = np.floor(u.min(0) - 12).astype(int)
        e = np.ceil(u.max(0) + 12).astype(int)
        x0, y0 = max(a[0], 0), max(a[1], 0)
        x1, y1 = min(e[0], W[2]), min(e[1], W[3])
        return (x0, y0, max(x1 - x0, 8), max(y1 - y0, 8))

    c = None
    for k in range(it):
        B = bx(p)
        x0, y0, w, h = B
        A = al[y0 : y0 + h, x0 : x0 + w]
        V = vis[y0 : y0 + h, x0 : x0 + w]
        f = lambda z: difference(z, l, Q, q, A, V, shift, B, b)
        r = f(p)
        c = float(r @ r)
        Jm = np.stack([(f(p + np.eye(3)[j] * st[j]) - f(p - np.eye(3)[j] * st[j])) / (2 * st[j]) for j in range(3)], 1)
        N = Jm.T @ Jm
        g = Jm.T @ r
        if prior is not None:
            N = N + np.diag(prior[1])
            g = g + prior[1] * (p - prior[0])
        N = N + np.diag(np.diag(N) * lam + 1e-6)
        dl = -np.linalg.solve(N, g)
        dl = np.clip(dl, [-6, -5, -0.2], [6, 5, 0.2])
        for _ in range(5):
            r2 = f(p + dl)
            c2 = float(r2 @ r2)
            e2 = c2 + (0 if prior is None else (prior[1] * (p + dl - prior[0]) ** 2).sum())
            e1 = c + (0 if prior is None else (prior[1] * (p - prior[0]) ** 2).sum())
            if e2 < e1:
                break
            dl *= 0.4
        else:
            break
        p = p + dl
        c = c2
        if np.abs(dl / [0.02, 0.02, 0.0008]).max() < 1:
            break
    s2 = c / max(V.sum() / 9.0, 10)
    C = np.linalg.inv(N) * s2
    return p, c, np.sqrt(np.diag(C)), float((A * V).sum())
