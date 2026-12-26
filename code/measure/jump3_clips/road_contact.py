"""Heights of the ramp and of the lower road, how deep a pose cuts into them, and the time of the first touch.

Imported by the other scripts of this folder. Input: work/jump3_clips/wall.npz (road_kick.py), car_outline.json.
"""

import json
from pathlib import Path

import numpy as np

from jump3_clips.launch_reader import FOLDER

OUTLINE = json.loads((Path(__file__).resolve().parent / "car_outline.json").read_text())
CAR_LENGTH = OUTLINE["L"]
WHEEL_RADIUS = OUTLINE.get("rw", 0.0965 * CAR_LENGTH)
FRONT_AXLE, REAR_AXLE = OUTLINE.get("sf", 0.198 * CAR_LENGTH), OUTLINE.get("sr", 0.8428 * CAR_LENGTH)
UNDERSIDE = 3.3 + OUTLINE["zb"]
HEIGHT_FIX = dict(A=1.0, B=0.7)  # heights in the clips minus heights in the photos, from the rear wheels on the ramp
# The lines (place d, height h in mm) were typed in from the photo measurement in jump3_photos/, middle of the road.
RAMP_EDGE = dict(A=(-2.6, 264.9), B=(-4.1, 264.7))
LANDING_EDGE = dict(A=(57.5, 234.8), B=(57.3, 234.95))
ROAD_LINE = dict(
    A=([57.5, 81, 103, 117, 135, 153, 200], [234.8, 234.2, 233.6, 233.2, 232.8, 232.6, 232.6]),
    B=([57.3, 70, 81, 103, 117, 136, 200], [234.95, 233.9, 233.1, 232.2, 232.1, 231.8, 231.8]),
)
RAMP_LINE = dict(
    A=([-90, -60, -45, -30, -14, -2.6], [269.5, 268.2, 267.0, 266.2, 265.3, 264.9]),
    B=([-90, -60, -45, -30, -14, -4.1], [268.2, 266.9, 265.9, 265.3, 264.9, 264.7]),
)


def road_height(t, d):
    return np.interp(d, *ROAD_LINE[t]) + HEIGHT_FIX[t]


def ramp_height(t, d):
    return np.interp(d, *RAMP_LINE[t]) + HEIGHT_FIX[t]


def point_of_car(p, s, z):
    c, sn = np.cos(p[2]), np.sin(p[2])
    X = CAR_LENGTH / 2 - s
    Z = z - 9.0
    return p[0] + X * c + Z * sn, p[1] - X * sn + Z * c


def to_car(p, d, h):
    c, sn = np.cos(p[2]), np.sin(p[2])
    a, b = d - p[0], h - p[1]
    X = a * c - b * sn
    Z = a * sn + b * c
    return CAR_LENGTH / 2 - X, Z + 9.0


def cut_depths(t, p):
    """how deep (mm) are front wheel, rear wheel, nose lip, chin, tail in the lower road; belly on its front lip; belly
    on the green lip; rear wheel on the ramp
    """
    ld, lh = LANDING_EDGE[t][0], LANDING_EDGE[t][1] + HEIGHT_FIX[t]
    out = []
    for s in (FRONT_AXLE, REAR_AXLE):
        d, h = point_of_car(p, s, WHEEL_RADIUS)
        out.append(
            road_height(t, d) + WHEEL_RADIUS - h
            if d > ld
            else WHEEL_RADIUS - np.hypot(d - ld, h - lh)
            if h > lh - 3
            else 0.0
        )
    for s, z in ((1.0, 4.4), (4.0, 3.6), (CAR_LENGTH - 1.0, 6.0)):
        d, h = point_of_car(p, s, z)
        out.append(road_height(t, d) - h if d > ld else -9.0)
    for ed, eh in ((ld, lh), (RAMP_EDGE[t][0], RAMP_EDGE[t][1] + HEIGHT_FIX[t])):
        s, z = to_car(p, ed, eh)
        out.append(z - UNDERSIDE if 5 < s < CAR_LENGTH - 5 and z < 14 else -9.0)
    d, h = point_of_car(p, REAR_AXLE, WHEEL_RADIUS)
    out.append(ramp_height(t, d) + WHEEL_RADIUS - h if d < RAMP_EDGE[t][0] and h > 250 else -9.0)
    return np.array(out)


def cut_penalty(t, p, kind):
    """penalty residuals. kind 0: nothing may cut in; 1: also the front should touch the road;"""
    D = cut_depths(t, p)
    r = np.clip(D, 0, 7) / 0.6
    if kind == 1:
        f = max(D[0], D[2], D[3])
        r = np.r_[r, (f if f < 0 else 0.0) / 1.2 if f > -8 else -8 / 1.2]
    else:
        r = np.r_[r, 0.0]
    return r


W_ = np.load(FOLDER + "wall.npz")


def wall_signal(key):
    a = W_[f"{key[0]}_{key[1]:02d}"]
    m = a[:, 0] < 6
    base = np.median(a[m][:, 1:3] - a[m][:, 3:5], 0)
    return a[:, 0].astype(int), a[:, 1:3] - a[:, 3:5] - base


def first_touch(key, thr=0.15):
    """first touch of the lower road from the wall's jump, in frames after round(tn); fraction from how the jump splits
    over two frames
    """
    k, s = wall_signal(key)
    y = s[:, 1]
    for j in range(len(k) - 1):
        if 6 <= k[j] <= 16 and y[j] > thr and max(y[j], y[j + 1]) > 0.25:
            a, b = max(y[j], 0), max(y[j + 1], 0)
            return k[j] - a / (a + b), max(a, b), k[j]
    for j in range(len(k) - 1):
        if 6 <= k[j] <= 18 and y[j] > 0.10:
            return float(k[j]), float(y[j]), k[j]
    return None, None, None
