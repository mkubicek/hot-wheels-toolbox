"""Height of the lower road, its front edge, and the room between road and car. Imported by the other scripts.

Input: work/jump3_photos/geometry.json, work/car/result.json.
"""

import numpy as np

from jump3_clips_second.outline_tracker import CAR, place_points
from jump3_clips_second.ramp_edge import SHAPE


def road_height(t, d, n):
    c = SHAPE[t]["surface"]["road"]["coef"]
    u = (max(d, 57.0) - 115) / 58
    y = n / 10
    return c[0] + c[1] * u + c[2] * u * u + c[3] * u**3 + c[4] * y + c[5] * y * u + c[6] * y * u * u


def landing_edge(t, n):
    return float(np.interp(n, SHAPE[t]["lips"]["n"], SHAPE[t]["lips"]["blue_d"]))


# lowest front points of the car: lower lip, bumper, front wheels
FRONT_POINTS = (
    [(x, 3.9, z) for z, x in CAR["lower_lip_in_plan_z_x"]]
    + [(x, 3.9, -z) for z, x in CAR["lower_lip_in_plan_z_x"]]
    + [(53.3, 3.6, z) for z in (-9, -4, 0, 4, 9)]
    + [(x, 5.5, z) for z, x in CAR["nose_in_plan_z_x"]]
)
a = np.linspace(0, 2 * np.pi, 49)[:-1]
FRONT_WHEELS = [(44 + 6.2 * np.cos(q), 6.2 + 6.2 * np.sin(q), s * z) for q in a for s in (-1, 1) for z in (15.1, 9.8)]
FRONT_POINTS = np.array(FRONT_POINTS)
FRONT_WHEELS = np.array(FRONT_WHEELS)


def room_under_front(t, p, dh):
    """height of the lowest front point above the road; place of it; which"""
    best = None
    for nm, P in (("lip", FRONT_POINTS), ("wheel", FRONT_WHEELS)):
        q = place_points(P, p)
        r = np.array([y - dh - road_height(t, x, z) if x > landing_edge(t, z) else 9.0 for x, y, z in q])
        i = int(np.argmin(r))
        if best is None or r[i] < best[0]:
            best = (float(r[i]), float(q[i, 0] - landing_edge(t, q[i, 2])), nm)
    return best
