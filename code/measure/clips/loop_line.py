"""Driving line of the car through the big loop. Not a script of its own, launch_strips.py and others import it.

Input   work/photos/loop.npz (loop_shape.py)
loop_points(height) gives the points on the line at the angles LOOP_ANGLES. The height is measured from the floor of the
channel.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

z = np.load("photos/loop.npz")
o = z["o"]
k = np.isfinite(o[:, 1]) & (np.abs(o[:, 2]) < 12)
LOOP_ANGLES = np.arange(214, -73, -1.5)
RF = np.interp(LOOP_ANGLES, o[k, 0], o[k, 1])
e1, e2, ax, C0 = z["e1"], z["e2"], z["ax"], z["C"]

RF = gaussian_filter1d(RF, 4)


def loop_points(h):
    u = np.cos(np.radians(LOOP_ANGLES))[:, None] * e1 + np.sin(np.radians(LOOP_ANGLES))[:, None] * e2
    return C0 + (RF - h)[:, None] * u
