"""The finer car model: 15 cross-sections and four wheels, and the fit of a pose with five numbers.

Imported by the other scripts of this folder. The two outlines next to this file were fitted to the clips, too; the
scripts of that search are not in the repository (see README.md):

    car_outline_first.json   wheels at the usual places of the simple model
    car_outline.json         the same outline with the wheels measured on the underside pictures (car/): axles 12.1 and
                             56.1 mm behind the nose, radius 6.2 mm. This one made the results.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from jump3_clips.simple_car import WINDOW, car_mask, place_points, silhouette, to_pixels

SECTIONS = np.array([0, 2, 6, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 69.5, 72.0])
HALF_WIDTHS = np.array([5, 10, 14.3, 15.3, 15.3, 14.8, 14.4, 14.4, 14.5, 14.9, 15.2, 15.3, 14.8, 12.5, 5.0])
BOTTOM = np.array([5.0, 4, 3.4, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.3, 3.8, 5.0, 6.5])


def car_parts(q):
    f = q["L"] / 72.0
    s = SECTIONS * f
    w = HALF_WIDTHS * q["hw"]
    zb = BOTTOM + q["zb"]
    zs = np.maximum(q["zs"], zb + 0.5)
    zt = np.maximum(q["zt"], zs + 0.1)
    wt = np.clip(q["wt"], 1.0, w)
    out = []
    P = np.stack([np.stack([s, sg * ww, zz], 1) for ww, zz in ((w, zb), (w, zs), (wt, zt)) for sg in (-1, 1)], 1)
    for j in range(len(s) - 1):
        out.append(np.concatenate([P[j], P[j + 1]]))
    a = np.linspace(0, 2 * np.pi, 17)[:-1]
    r = q.get("rw", 0.0965 * q["L"])  # wheels: sf, sr = axles behind the nose, rw = radius, yf, yr = outer faces
    for sx, yo in (
        (q.get("sf", 0.198 * q["L"]), q.get("yf", 0.228 * q["L"])),
        (q.get("sr", 0.8428 * q["L"]), q.get("yr", 0.2113 * q["L"])),
    ):
        for sg in (-1, 1):
            out.append(np.array([(sx + r * np.cos(v), sg * y, r + r * np.sin(v)) for v in a for y in (yo, yo - 5.5)]))
    return out


EL5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def clean_mask(f, bg, d, H=None):
    """thin lines (edges that shake) are removed; hidden places (H) count as car while doing so, else the thin strip
    above the near wall would go too
    """
    al, D = car_mask(f, bg, d)
    if H is None:
        return cv2.morphologyEx(al, cv2.MORPH_OPEN, EL5), D
    return cv2.morphologyEx(np.maximum(al, H.astype(np.float32)), cv2.MORPH_OPEN, EL5), D


POSE_STEPS = np.array([0.6, 0.45, 0.02, 0.03, 0.8])  # steps d,h,pitch,yaw,side


def box_around_car(l, C, q, p, shift):
    W = WINDOW[l[0]]
    u = to_pixels(l, place_points(C, q, p[0], p[1], p[2], p[4], p[3])) + shift - [W[0], W[1]]
    a = np.floor(u.min(0) - 11).astype(int)
    e = np.ceil(u.max(0) + 11).astype(int)
    x0, y0 = min(max(a[0], 0), W[2] - 9), min(max(a[1], 0), W[3] - 9)
    x1, y1 = max(min(e[0], W[2]), x0 + 8), max(min(e[1], W[3]), y0 + 8)
    return x0, y0, x1 - x0, y1 - y0


def picture_difference(l, Q, q, p, al, vis, shift, B):
    x0, y0, w, h = B
    r = cv2.GaussianBlur(silhouette(l, Q, q, (p[0], p[1], p[2], p[4], p[3]), shift, B), (0, 0), 0.8)
    return ((r - al[y0 : y0 + h, x0 : x0 + w]) * vis[y0 : y0 + h, x0 : x0 + w]).ravel()


COST_SCALE = 0.9  # weight: cost of one frame / S2 ~ chi square (correlated pixels, imperfect shape)


def fit_pose_5(l, Q, q, al, vis, shift, p0, mu, sd, it=10):
    """d,h,pitch,yaw,side with gaussian priors (mu,sd). returns p, image cost, total, normal matrix"""
    p = np.array(p0, float)
    C = np.concatenate(Q)
    lam = 1e-3
    w = 1 / np.asarray(sd) ** 2
    tot = lambda c, p: c / COST_SCALE + (w * (p - mu) ** 2).sum()
    for k in range(it):
        B = box_around_car(l, C, q, p, shift)
        r = picture_difference(l, Q, q, p, al, vis, shift, B)
        c = r @ r
        Jm = np.stack(
            [
                (
                    picture_difference(l, Q, q, p + np.eye(5)[j] * POSE_STEPS[j], al, vis, shift, B)
                    - picture_difference(l, Q, q, p - np.eye(5)[j] * POSE_STEPS[j], al, vis, shift, B)
                )
                / (2 * POSE_STEPS[j])
                for j in range(5)
            ],
            1,
        )
        N = Jm.T @ Jm / COST_SCALE + np.diag(w)
        g = Jm.T @ r / COST_SCALE + w * (p - mu)
        dl = -np.linalg.solve(N + lam * np.diag(np.diag(N)), g)
        dl = np.clip(dl, [-6, -5, -0.2, -0.1, -4], [6, 5, 0.2, 0.1, 4])
        ok = False
        for _ in range(5):
            r2 = picture_difference(l, Q, q, p + dl, al, vis, shift, B)
            if tot(r2 @ r2, p + dl) < tot(c, p):
                ok = True
                break
            dl = dl * 0.35
        if not ok:
            break
        p = p + dl
        c = r2 @ r2
        if (np.abs(dl) / [0.03, 0.03, 0.001, 0.001, 0.03]).max() < 1:
            break
    return p, float(c), float(tot(c, p)), N


def read_outline(n):
    z = json.loads((Path(__file__).resolve().parent / n).read_text())
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in z.items()}
