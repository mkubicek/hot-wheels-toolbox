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
"""Height of the lower blue road along its middle line on both tracks.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/lower_road.py

Input   work/photos/<track>_guide.npz, T_B_to_A.npy
Output  work/photos/lowroad.npz: middle line, sideways direction and the height grid of A and B; a picture of both
Time    about 1 second
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import splev, splprep
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from photos.photo_tools import mesh

T = np.load("photos/T_B_to_A.npy")
# points on the middle line seen from above, x and z in mm, read by hand
LINE = np.array(
    [
        (-160, -35),
        (-200, -10),
        (-250, 10),
        (-310, 22),
        (-370, 10),
        (-410, -25),
        (-432, -80),
        (-428, -130),
        (-400, -175),
        (-350, -205),
        (-290, -212),
        (-240, -195),
        (-200, -170),
        (-160, -145),
        (-130, -130),
    ],
    float,
)


def surface_below(m, P, y0=300.0):
    R = RayMeshIntersector(m)
    o = np.c_[P[:, 0], np.full(len(P), y0), P[:, 1]]
    loc, ray, _ = R.intersects_location(o, np.tile([0, -1.0, 0], (len(o), 1)), multiple_hits=True)
    return loc, ray


M = {}
for t in "AB":
    m = mesh(t)
    if t == "B":
        m.vertices = m.vertices @ T[:3, :3].T + T[:3, 3]
    M[t] = m
tck, _ = splprep(LINE.T, s=60, k=3)
q = np.linspace(0, 1, 2000)
c = np.array(splev(q, tck)).T
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
S = np.arange(0, s[-1], 5.0)
c = np.c_[np.interp(S, s, c[:, 0]), np.interp(S, s, c[:, 1])]
d = np.gradient(c, axis=0)
d /= np.linalg.norm(d, axis=1, keepdims=True)
n = np.c_[-d[:, 1], d[:, 0]]  # n: sideways
off = np.arange(-45, 46, 1.5)
G = (c[:, None] + off[None, :, None] * n[:, None]).reshape(-1, 2)
H = {}
for t in "AB":
    loc, ray = surface_below(M[t], G, 300.0)
    h = np.full(len(G), np.nan)
    # highest surface between 150 and 262 mm
    for y, r in zip(loc[:, 1], ray):
        if 150 < y < 262 and not (h[r] > y):
            h[r] = y
    H[t] = h.reshape(len(S), len(off))
np.savez("photos/lowroad.npz", S=S, c=c, n=n, off=off, A=H["A"], B=H["B"])

I = []
for t in "AB":
    v = H[t]
    J = cv2.applyColorMap(np.uint8(np.clip((np.nan_to_num(v, nan=0) - 175) / 80 * 255, 0, 255)), cv2.COLORMAP_TURBO)
    J[~np.isfinite(v)] = 0
    I.append(cv2.resize(J.transpose(1, 0, 2), None, fx=10, fy=6, interpolation=cv2.INTER_NEAREST))
cv2.imwrite("photos/lowroad.png", np.vstack([I[0], np.full((8, I[0].shape[1], 3), 255, np.uint8), I[1]]))
print(I[0].shape, len(S), S[-1])
