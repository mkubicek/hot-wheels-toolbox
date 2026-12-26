# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Line of the road from the launch to jump 2 on A, in four pieces: launch, air1 (gap before the loop), loop, takeoff2.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/first_half_line.py

The points of the launch ramp were read by hand from the photo model. The first version also made the rest of the route,
for a 3D view. The fits do not use that part, so it is left out here.

Input   work/photos/loop.npz (clips/loop_shape.py)
Output  work/route/route.json
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


def even_steps(P, step=5.0):
    P = np.array(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]
    n = max(2, int(round(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(t, s, P[:, i]) for i in range(P.shape[1])]].T


def smooth_curve(K, step=5.0):
    K = np.array(K, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]
    t = np.linspace(0, s[-1], int(s[-1] / 2) + 2)
    return even_steps(CubicSpline(s, K, axis=0)(t), step)


z = np.load("photos/loop.npz")
o = z["o"]
C, e1, e2, ax = z["C"], z["e1"], z["e2"], z["ax"]
k = np.isfinite(o[:, 1]) & (np.abs(o[:, 2]) < 40)
ph = np.arange(218, -60, -2.0)
R = gaussian_filter1d(np.interp(ph, o[k, 0], o[k, 1]), 5)
side = np.interp(ph, [-60, -10, 30, 120, 206], [-24, -8, -1, -1, 0])
u = np.cos(np.radians(ph))[:, None] * e1 + np.sin(np.radians(ph))[:, None] * e2
# the car runs a little to the side in the loop: side is the shift along the axis in mm
loop = C + R[:, None] * u + side[:, None] * ax
# launch lane: rollers, ramp, up to the loop entry
E0 = np.array([-107.0, 0, -71.7])
tt = np.array([-0.869, 0, 0.495])
tt /= np.linalg.norm(tt)
nn0 = np.array([-tt[2], 0, tt[0]])
jump_3_point = lambda d, la, y: (E0 + d * tt + la * nn0 + np.array([0, y, 0])).tolist()  # jump-3 coordinates
roll = [[39, 31, 202], [14, 31, 160], [-9, 33.5, 121]]
up = [
    jump_3_point(17, -150, 56),
    jump_3_point(17.5, -130, 68.5),
    jump_3_point(17.5, -110, 84),
    jump_3_point(18.5, -90, 102),
    jump_3_point(20, -70, 121),
    jump_3_point(21.5, -50, 141),
    jump_3_point(23, -30, 165),
    jump_3_point(24, -10, 199),
]
launch_lane = smooth_curve(roll + up)
air = smooth_curve([up[-1], jump_3_point(25.5, 33, 290), jump_3_point(27, 70, 372)])
launch_lane = np.r_[launch_lane, air[1:]]
ramp_points = np.array(up)
G2 = np.array([-112.5, 296, -37.5])
green_piece = smooth_curve(
    loop[-3:].tolist() + [(loop[-1] * 0.45 + G2 * 0.55 + np.array([0, -3.5, 0])).tolist(), G2.tolist()]
)
loop = even_steps(loop)
i1 = int(np.argmin(np.linalg.norm(launch_lane - ramp_points[-1], axis=1))) + 1
out = []
for name, Q in [
    ("launch", launch_lane[:i1]),
    ("air1", launch_lane[i1 - 1 :]),
    ("loop", loop),
    ("takeoff2", green_piece),
]:
    out.append(dict(name=name, p=Q.round(3).tolist()))
    print(name, len(Q), "length %.0f" % np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(), Q[0].round(0), Q[-1].round(0))
json.dump(out, open("route/route.json", "w"))
