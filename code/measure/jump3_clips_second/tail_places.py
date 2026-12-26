"""Place of the car after the landing, from its tail end above the near blue wall. Imported by track_launches.py.

The end of the orange is read along four lines parallel to the upper edge of the wall. The car model, standing flat on
the road, turns it into the place of the rear axle. While the car still rolls, the result is 2 to 4 mm too far back.
"""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from jump3_clips_second.camera_and_places import Camera
from jump3_clips_second.landing_road import road_height
from jump3_clips_second.outline_tracker import CLIP_SHIFT, Clip, place_points, to_pixels
from jump3_clips_second.ramp_edge import edge_place


def flat_pose(t, d, x, L):
    n = x[3] + x[2] * (d - L)
    a = road_height(t, d, n)
    b = road_height(t, d + 44, n)
    cr = np.arctan((road_height(t, d + 22, n + 12) - road_height(t, d + 22, n - 12)) / 24)
    return np.array([d, a + x[5], np.arctan2(a - b, 44), -cr, np.arctan(x[2]), n])


# upper edge of the near blue wall, read by hand, in pixels
WALL_EDGE = dict(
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
        ]
    ),
)
LINES_ABOVE = (3.0, 4.5, 6.0, 7.5)


def line_above_wall(clip, u, up):
    e = WALL_EDGE[clip[0]] + np.array(CLIP_SHIFT[clip])
    return np.interp(u, e[:, 0], e[:, 1]) - up


def tail_in_picture(c, k, up):
    """right end of the orange along the line; returns u or nan, and the level"""
    i = int(k - c.k[0])
    f = c.v[i]
    b = c.bg
    x0, y0 = c.box[:2]
    e = WALL_EDGE[c.clip[0]] + np.array(CLIP_SHIFT[c.clip])
    u = np.arange(e[3, 0], e[-1, 0] - 1, 0.25)
    v = line_above_wall(c.clip, u, up)
    q = np.zeros(len(u))
    o = lambda im: im[..., 2] - 0.5 * im[..., 1] - 0.5 * im[..., 0]
    for dv in (-1.0, 0, 1.0):
        q += map_coordinates(o(f) - np.minimum(o(b), o(f) * 0 + 60), [v - y0 + dv, u - x0], order=1) / 3
    q = cv2.GaussianBlur(q[None].astype(np.float32), (0, 0), 2.0)[0]
    hi = q > 60
    if not hi.any():
        return np.nan, 0.0
    j = np.nonzero(hi)[0][-1]
    lev = np.median(q[max(0, j - 40) : j - 8]) if j > 12 else q[max(0, j - 10) : j + 1].max()
    h = lev * 0.5
    j2 = np.nonzero(q > h)[0]
    if len(j2) == 0 or j2[-1] >= len(u) - 2:
        return np.nan, lev
    j = j2[-1]
    return float(u[j] + 0.25 * (q[j] - h) / max(q[j] - q[j + 1], 1e-3)), float(lev)


_tables = {}


def tail_table(clip, x, up, M, pitch0=0.0, roll0=0.0):
    t = clip[0]
    L = edge_place(t, x[3])
    cam = Camera(clip)
    D_ = np.arange(25, 150, 1.0)
    o = []
    for d in D_:
        p = flat_pose(t, d, x, L)
        p[2] += pitch0
        p[3] += roll0
        H = cv2.convexHull(to_pixels(cam, place_points(M, p)).astype(np.float32))[:, 0]
        u = np.arange(H[:, 0].min(), H[:, 0].max() + 0.1, 0.25)
        top = np.full(len(u), 1e9)
        for a, b in zip(H, np.roll(H, -1, 0)):
            lo, hi = min(a[0], b[0]), max(a[0], b[0])
            m = (u >= lo) & (u <= hi)
            if hi - lo > 1e-6:
                y = a[1] + (u[m] - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
                top[m] = np.minimum(top[m], y)
        m = np.nonzero(top < line_above_wall(clip, u, up))[0]
        o.append(u[m[-1]] if len(m) else np.nan)
    return D_, np.array(o)


def tail_series(f, o, M, ups=LINES_ABOVE, pitch0=0.0, roll0=0.0):
    c = Clip(f)
    x = o["x"]
    kc = x[0] + o["tc"]
    K = np.arange(int(np.ceil(kc + 5)), int(c.k[-1]) + 1)
    Z = []
    for up in ups:
        D_, u = tail_table(c.clip, x, up, M, pitch0, roll0)
        g = np.isfinite(u)
        s = np.argsort(u[g])
        U = np.array([tail_in_picture(c, k, up)[0] for k in K])
        Z.append(np.interp(U, u[g][s], D_[g][s], left=np.nan, right=np.nan))
    return K - kc, np.array(Z), c
