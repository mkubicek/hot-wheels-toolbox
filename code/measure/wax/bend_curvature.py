"""Curvature and slope of the route in the upper bend. Imported by friction_per_run.py.

Input   data/render/typical_run_B.csv
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from wax.model_and_route import typical_run

run = typical_run()
s0 = run["s"]
i = np.unique(s0, return_index=True)[1]
# mm along the route
place = np.arange(1690, 2420, 2.0)
p = np.stack([np.interp(place, s0[i], run["p"][i, q]) for q in range(3)], 1)
p = gaussian_filter1d(p, 8, axis=0, mode="nearest")
d = np.gradient(p, place, axis=0)
heading = np.unwrap(np.arctan2(d[:, 2], d[:, 0]))
# curvature in 1/mm, slope in mm per mm
curvature = np.abs(gaussian_filter1d(np.gradient(heading, place), 10, mode="nearest"))
slope = gaussian_filter1d(d[:, 1], 6, mode="nearest")
