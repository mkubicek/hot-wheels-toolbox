"""Wire model of the car in plate units, from the measurements of this folder. Imported by size_in_clips.py,
car_numbers.py.

x forward from the rear axle, y up from the base plate, z to the right. One plate unit is about 0.95 mm.
"""

import numpy as np

WHEELBASE, FRONT_AXLE, REAR_AXLE, FRONT_RADIUS, REAR_RADIUS = 46.35, 3.37, 2.26, 6.62, 6.56
FRONT_OUTER, REAR_OUTER = 15.87, 16.25
FRONT_INNER, REAR_INNER = 10.31, 10.59
z = np.arange(-15.5, 15.6, 0.5)
a = np.abs(z)
NOSE_Z = np.array([0, 2, 4, 6, 8, 10, 12, 13.7, 15.6])
NOSE = np.array(
    [59.1, 59.05, 58.9, 58.7, 58.4, 58.0, 57.5, 56.9, 53.6]
)  # nose at the height of the chrome strip (y 4-7)
LIP = np.array([58.6, 58.5, 58.2, 57.9, 57.4, 56.8, 55.9, 54.5, 53.0])  # lower lip of the bumper, y about 1
TAIL_Z = np.array([0, 2, 4, 6, 7, 8, 10, 12, 14, 15.5])
TAIL = -np.array([14.4, 14.4, 14.25, 14.0, 13.7, 13.3, 12.5, 10.8, 8.8, 7.5])  # rim of the shell at the tail, y 8-12
TAIL_Y = np.array([8, 8.2, 8.6, 10, 10.5, 11, 12, 12.4, 12.5, 12.5])
t = np.linspace(0, 2 * np.pi, 73)


def ring(x, y, r, zz):
    return np.c_[x + r * np.cos(t), y + r * np.sin(t), np.full(73, zz)]


def curves():
    C = dict(
        nose=np.c_[np.interp(a, NOSE_Z, NOSE), np.full_like(z, 5.0), z],
        lip=np.c_[np.interp(a, NOSE_Z, LIP), np.full_like(z, 1.0), z],
        tail=np.c_[np.interp(a, TAIL_Z, TAIL), np.interp(a, TAIL_Z, TAIL_Y), z],
    )
    for n, x, y, r, zo, zi in (
        ("F", WHEELBASE, FRONT_AXLE, FRONT_RADIUS, FRONT_OUTER, FRONT_INNER),
        ("R", 0, REAR_AXLE, REAR_RADIUS, REAR_OUTER, REAR_INNER),
    ):
        for s, m in ((-1, "L"), (1, "R")):
            C[n + m + "o"] = ring(x, y, r, s * zo)
            C[n + m + "i"] = ring(x, y, r, s * zi)
    C["roof"] = np.array(
        [[47, 13.6, 0], [37.2, 15.8, 0], [33.7, 17, 0], [30.1, 18.2, 0], [26, 19, 0], [19, 19.4, 0], [11, 19.5, 0]]
    )
    C["hood"] = np.array(
        [[59.0, 6.5, 0], [58, 9.2, 0], [55, 10.8, 0], [53.6, 11.5, 0], [52, 12.2, 0], [50, 13.1, 0], [47, 13.7, 0]]
    )  # upper limits from the front views
    C["sillL"] = np.array([[34, 1.5, -14.6], [7.7, 1.8, -15.3]])
    C["sillR"] = C["sillL"] * [1, 1, -1]
    C["plate"] = np.array([[56.2, 0.9, 0], [52, 0, 0], [0, 0, 0], [-3, 0, 0]])
    return C
