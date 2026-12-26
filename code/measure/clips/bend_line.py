# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "embreex>=2.17",
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10",
#     "pillow>=10.4",
#     "scipy>=1.14",
#     "trimesh>=4.4",
# ]
# ///
"""Driving line of the car through the upper bend, from the photo model of A.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/bend_line.py

Input   work/photos/A_guide.npz
Output  work/photos/path.npz: points in mm (P), direction seen from the middle of the bend in degrees (th), length
        along the road in mm (s)
Time    about 2 seconds

How: every 2 degrees a row of rays looks down on the bend and finds the inner face of the outer wall and the road. The
middle of the car is taken 16 mm inside the wall and 10 mm above the road.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import UnivariateSpline
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from photos.photo_tools import mesh

rays = RayMeshIntersector(mesh("A"))
CENTRE = np.array([-100.0, -250.0])
th = np.radians(np.arange(122, 426, 2.0))
rr = np.arange(70, 178, 1.0)
out = []
for t in th:
    o = np.c_[CENTRE[0] + rr * np.cos(t), np.full(len(rr), 333.0), CENTRE[1] + rr * np.sin(t)]
    loc, ray, _ = rays.intersects_location(o, np.tile([0, -1.0, 0], (len(o), 1)), multiple_hits=False)
    h = np.full(len(rr), np.nan)
    h[ray] = loc[:, 1]
    road = np.nanmedian(h[(h > 262) & (h < 294)]) if ((h > 262) & (h < 294)).any() else np.nan
    w = np.where(h > road + 17)[0]
    w = w[rr[w] > 95]
    rw = rr[w[0]] if len(w) else np.nan
    k = (rr > rw - 26) & (rr < rw - 7)
    out.append((np.degrees(t), rw, np.nanmedian(h[k]) if k.any() else np.nan))
o = np.array(out)
ok = np.isfinite(o).all(1)
for _ in range(3):
    wall_radius = UnivariateSpline(o[ok, 0], o[ok, 1], k=3, s=ok.sum() * 1.5)
    e = np.abs(o[:, 1] - wall_radius(o[:, 0]))
    ok = np.isfinite(o).all(1) & (e < 4)
road_height = UnivariateSpline(o[ok, 0], o[ok, 2], k=3, s=ok.sum() * 1.0)
tt = np.arange(124, 424, 1.0)
r = wall_radius(tt) - 16
P = np.c_[CENTRE[0] + r * np.cos(np.radians(tt)), road_height(tt) + 10, CENTRE[1] + r * np.sin(np.radians(tt))]
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
np.savez("photos/path.npz", P=P, th=tt, s=s, r=r)
print("used", ok.sum(), "of", len(ok))
print("angle wallradius height | arc length")
for a in range(126, 424, 30):
    i = int(a - 124)
    print(a, round(float(wall_radius(a)), 1), round(float(road_height(a)), 1), "|", round(float(s[i]), 1))
