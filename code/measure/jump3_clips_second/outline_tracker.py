"""Outline of the car model against the edges of the picture. Imported by the other scripts of this folder.

Input: work/car/result.json (the shape of the car, measured from the underside pictures and the photos in car/).

For about 34 directions in the picture the outermost point of the model is taken. The true edge is where the change
against the empty picture falls to half. A pose is d and h of the rear axle on the road, pitch (nose down is plus),
roll (far side down is plus), yaw, and the place sideways.
"""

import json

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

CAR = json.load(open("car/result.json"))["profile"]
SHAPE_FIX = dict(roof=-0.55, bon=-0.5, ntop=1.0)


def car_points(dn=0.0, dt=0.0, rz1=8.1, rz2=10.8, fend=1.2, roof=None, bon=None, ntop=None, wheels=True):
    roof = SHAPE_FIX["roof"] if roof is None else roof
    bon = SHAPE_FIX["bon"] if bon is None else bon
    ntop = SHAPE_FIX["ntop"] if ntop is None else ntop
    S = np.array(CAR["side_profile_centre_line_without_wheels"], float)
    i = int(np.argmax(S[:, 0] >= 56.0))
    low, up = S[: i + 1], S[i:]
    P = []
    zm = lambda x: np.interp(
        x,
        [-13.7, -13.0, -11.9, -10.2, -8.4, -7.1, 50.9, 54.0, 55.0, 55.7, 56.1],
        [0, 6.6, 9.5, 11.4, 13.3, 14.2, 14.2, 13.0, 9.5, 5.7, 0.0],
    )
    up = up.copy()
    up[:, 1] += np.interp(up[:, 0], [-13.7, -8, 0, 34, 38, 52, 55.5], [0, 0.0, roof, roof, bon, bon, 0])
    for x, y in up:  # roof / bonnet line: centre, edges of the flat part, shoulders
        rz = rz1 if -2 < x < 38 else rz2
        rz = min(rz, zm(x) * 0.97)
        ys = min(14.7, y - 0.4)
        P += [(x, y, 0.0), (x, y - 0.25, rz), (x, y - 0.25, -rz), (x, ys, zm(x)), (x, ys, -zm(x))]
    for x in (38, 42, 46, 50):
        for s in (-1, 1):
            P.append(
                (x, np.interp(x, up[::-1, 0], up[::-1, 1]) + fend * (1 - abs(x - 45) / 9), s * 12.3)
            )  # front wings, a little higher than the bonnet
    for x, y in low:
        w = min(zm(x), 9.0 if (x > 38 or x < 8) else 13.5)
        P += [(x, y, w), (x, y, -w)]
    for z, x in CAR["nose_in_plan_z_x"]:
        for s in (-1, 1):
            P += [(x + dn, 5.5, s * z), (x + dn, 8.35, s * z), (x + dn - 0.3, 8.35 + ntop, s * z)]
    for z, x in CAR["lower_lip_in_plan_z_x"]:
        for s in (-1, 1):
            P.append((x + dn, 3.9, s * z))
    for z, x, y in CAR["tail_rim_in_plan_z_x_y"]:
        for s in (-1, 1):
            P.append((x - dt, y, s * z))
    a = np.linspace(0, 2 * np.pi, 25)[:-1]
    for w in CAR["wheels"].values() if wheels else []:
        for z in (w["z_outer"], w["z_inner"]):
            P += [(w["x"] + w["r"] * np.cos(q), w["y"] + w["r"] * np.sin(q), z) for q in a]
    return np.array(P)


def rotation(th, ph, ps):
    f = np.array([np.cos(th) * np.cos(ps), -np.sin(th), np.cos(th) * np.sin(ps)])
    s0 = np.array([-np.sin(ps), 0, np.cos(ps)])
    u0 = np.array([np.sin(th) * np.cos(ps), np.cos(th), np.sin(th) * np.sin(ps)])
    s = np.cos(ph) * s0 - np.sin(ph) * u0
    u = np.cos(ph) * u0 + np.sin(ph) * s0
    return np.stack([f, u, s])  # rows: x (forward), y (up), z (right) in (d,h,n)


def place_points(M, p):  # p=(d,h,pitch,roll,yaw,n) of the point x=0,y=0,z=0 (angles in rad) -> (d,h,n)
    return np.array([p[0], p[1], p[5]]) + M @ rotation(p[2], p[3], p[4])


def to_pixels(cam, Q):
    return cam.dhn(Q[:, 0], Q[:, 1], Q[:, 2])


# Things in front of the car, read by hand from the empty pictures, in pixels: the wall of the ramp with the
# green post on the right, and the near blue wall below.
POST = dict(
    A=np.array(
        [(857.3, 470), (857.3, 549), (847.3, 551), (846.3, 580.5), (835.3, 587), (834.5, 700), (990, 700), (990, 470)]
    ),
    B=np.array(
        [
            (744.8, 470),
            (744.8, 558),
            (736.6, 560.5),
            (735.6, 588.5),
            (724.6, 595.5),
            (724.0, 700),
            (880, 700),
            (880, 470),
        ]
    ),
)
NEAR_WALL = dict(
    A=np.array(
        [
            (560, 612.5),
            (620, 605.0),
            (660, 604.0),
            (700, 602.0),
            (720, 599.7),
            (752, 594.8),
            (780, 590.3),
            (800, 587.2),
            (815, 584.7),
            (822, 583.4),
            (826.8, 584.2),
            (828.6, 588),
            (829.6, 612.5),
            (829.6, 700),
            (560, 700),
        ]
    ),
    B=np.array(
        [
            (450, 621),
            (508, 613.6),
            (548, 612.5),
            (588, 610.7),
            (608, 608.2),
            (640, 603.2),
            (668, 598.6),
            (688, 595.3),
            (700, 593.0),
            (709, 591.2),
            (713.8, 592),
            (715.6, 596),
            (717.2, 618.5),
            (717.2, 720),
            (450, 720),
        ]
    ),
)
CLIP_SHIFT = {
    "A-D-1": (-1.35, -0.55),
    "A-E-2": (0, 0),
    "B-D-3": (-1.25, -0.35),
    "B-E-4": (0, 0),
}  # small camera shifts between the two clips of a track


def hidden_part(clip, shape, box):
    m = np.zeros(shape, np.uint8)
    for P in (POST[clip[0]], NEAR_WALL[clip[0]]):
        q = P + np.array(CLIP_SHIFT[clip]) - np.array(box[:2])
        cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 1, shift=4)
    return m.astype(bool)


COLOUR_WEIGHTS = np.array([0.6, 0.9, 0.9])  # weights of B,G,R in the change


class Clip:
    """Pictures of one launch. track_launches.py fills it."""

    def diff(s, k):
        i = int(k - s.k[0])
        d = (s.v[i] - s.bg) * COLOUR_WEIGHTS
        return np.sqrt((d**2).sum(-1))


DIRECTIONS = np.radians(
    np.arange(-37.5, 211, 7.5)
)  # right, up, left; not downwards (clear wheels, base without contrast)


def find_edges(c, D, p2, phi=DIRECTIONS, r0=-13, r1=7, lvl=0.5, gap=1.6, vel=(-5.6, 1.2), want=None):
    """p2: model points in pixels. for each direction: outermost model point, then the picture edge near it. returns
    list (index of model point, direction, offset, weight).
    the inner level is taken close behind the edge (1.5-4 px), further inside where the edge is smeared by the
    motion (vel = picture motion per frame)"""
    st = 0.25
    r = np.arange(r0, r1 + 0.01, st)
    o = np.array([-1.5, -0.75, 0, 0.75, 1.5])
    e = np.stack([np.cos(phi), -np.sin(phi)], 1)
    j = np.argmax(p2 @ e.T, 0)
    q = p2[j]
    x = q - c.box[:2]
    ok = (x[:, 0] > 6) & (x[:, 0] < c.box[2] - 7) & (x[:, 1] > 6) & (x[:, 1] < c.box[3] - 7)
    xi = np.clip(np.round(x).astype(int), 0, [c.box[2] - 1, c.box[3] - 1])
    ok &= c.far[xi[:, 1], xi[:, 0]] >= gap
    I = np.nonzero(ok)[0]
    if len(I) == 0:
        return []
    e = e[I]
    q = q[I]
    j = j[I]
    f = phi[I]
    t = np.stack([-e[:, 1], e[:, 0]], 1)
    X = (
        (q - c.box[:2])[:, None, None]
        + r[None, None, :, None] * e[:, None, None]
        + o[None, :, None, None] * t[:, None, None]
    )  # (dir, across, along, 2)
    co = [X[..., 1], X[..., 0]]
    g = map_coordinates(D, co, order=1, mode="nearest")
    vis = map_coordinates(c.far, co, order=1, mode="nearest") > 0.8
    w = vis.sum(1)
    G = np.where(w >= 3, np.where(vis, g, 0).sum(1) / np.maximum(w, 1), np.nan)
    b_ = np.abs(e @ np.asarray(vel))
    out = []
    F = np.isfinite(G)
    G0 = np.where(F, G, 0.0)
    cs = np.concatenate([np.zeros((len(G), 1)), np.cumsum(G0, 1)], 1)
    cn = np.concatenate([np.zeros((len(G), 1)), np.cumsum(F, 1)], 1)
    n = len(r)
    for m in range(len(I)):
        o_ = G[m][r > 4.0 + 0.3 * b_[m]]
        o_ = o_[np.isfinite(o_)]
        if len(o_) < 4:
            continue
        b = float(np.median(o_))
        i = np.nonzero((r[:-1] >= -7) & F[m][:-1] & F[m][1:] & (G[m][:-1] > G[m][1:]))[0]
        if len(i) == 0:
            continue
        i0 = np.clip(np.ceil((r[i] - 3.5 - 0.75 * b_[m] - r0) / st).astype(int), 0, n)
        i1 = np.clip(np.ceil((r[i] - 1.2 - 0.45 * b_[m] - r0) / st).astype(int), 0, n)
        N_ = cn[m][i1] - cn[m][i0]
        L = np.where(N_ > 3, (cs[m][i1] - cs[m][i0]) / np.maximum(N_, 1), -1)
        h = b + lvl * (L - b)
        k = (L >= 26 + b) & (L >= 2.0 * b) & (G0[m][i] > h) & (G0[m][i + 1] <= h)
        best = None
        for a in np.nonzero(k)[0]:
            y = G0[m][i[a] + 1 : min(n, i[a] + 13)]
            if y.max() < h[a] + 0.12 * (L[a] - b) + 4:
                dl = r[i[a]] + st * (G0[m][i[a]] - h[a]) / (G0[m][i[a]] - G0[m][i[a] + 1])
                if best is None or abs(dl) < abs(best[0]):
                    best = (dl, L[a] - b)
        if best is not None:
            out.append((int(j[m]), float(f[m]), float(best[0]), min(1.0, best[1] / 90.0)))
    return out
