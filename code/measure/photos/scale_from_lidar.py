# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pillow>=10.4", "scipy>=1.14"]
# ///
"""Finds the size and the upright direction of the photo map of track A by laying it onto the phone scan.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/scale_from_lidar.py

Input   photos_A/model.npz: points and camera positions of all photos in units of their own, made by
        code/capture/tools/mapper.py; scan_A.glb, the phone scan (both private)
Output  work/photos/sim.npz: millimetres per unit (201.3 in our case), rotation and shift. All millimetres in this
        project come from here. Prints how well the two fit.
Time    about 1 minute

How: the cameras were held upright, so their sideways axes give the vertical direction. Then the map is laid onto the
coloured (toy) points of the scan from 72 start positions, 4 sizes times 18 turns, with an iterative closest point
fit. The start with most points within 12 mm wins and is refined.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, photo_folder

go_to_work_folder()

from photos.lidar_scan import read_scan

photo_map = np.load(photo_folder("A") + "model.npz")
X = photo_map["points"]
T = photo_map["poses"]
R, t = T[:, :, :3], T[:, :, 3]
C = -np.einsum("nji,nj->ni", R, t)
ax = R[:, 0]
w = np.ones(len(ax))
# robust: photos that were held askew count less
for _ in range(10):
    val, vec = np.linalg.eigh((ax * w[:, None]).T @ ax)
    upright = vec[:, 0]
    w = 1 / (1 + (np.abs(ax @ upright) / 0.05) ** 2)
upright *= np.sign((-R[:, 1] @ upright).sum())
L = R[:, 2]
A = np.eye(3) - L[:, :, None] * L[:, None]
# the point that all cameras look at
middle = np.linalg.solve(A.sum(0), np.einsum("nij,nj->i", A, C))
e1 = np.cross(upright, [1, 0, 0.3])
e1 /= np.linalg.norm(e1)
F = np.array([e1, upright, np.cross(e1, upright)])
Y = (X - middle) @ F.T
photo_distance = np.median(np.linalg.norm(C - middle, axis=1))
r = np.hypot(Y[:, 0], Y[:, 2])
q = r < 0.75 * photo_distance
h = np.histogram(Y[q, 1], bins=200)
k = h[0].argmax()
print(
    "densest height layer (table?) at %.2f units, camera heights %.2f..%.2f"
    % (h[1][k], *np.percentile((C - middle) @ upright, [2, 98]))
)
p, uv, f, samp = read_scan("A")
c = samp(uv).astype(int)
# strong colours belong to the toy, grey ones to the table and the room
sat = c.max(1) - c.min(1)
toyv = p[(sat > 95)]
print("scan toy vertices", len(toyv))
scan_points = toyv[
    (np.abs(toyv[:, 0] - np.median(toyv[:, 0])) < 600) & (np.abs(toyv[:, 2] - np.median(toyv[:, 2])) < 600)
]
scan_tree = cKDTree(scan_points[::3])
table_height = h[1][k]
map_points = Y[(r < 0.6 * photo_distance) & (Y[:, 1] > table_height + 0.12) & (Y[:, 1] < table_height + 3.6)]
map_points = map_points[np.random.default_rng(0).permutation(len(map_points))[:3000]]
print("photo-map points used", len(map_points))
vm = scan_points.mean(0)
starts = []


def turn_about_vertical(d):
    x = np.radians(d)
    return np.array([[np.cos(x), 0, np.sin(x)], [0, 1, 0], [-np.sin(x), 0, np.cos(x)]])


def best_shift_turn_size(a, b, w):
    ma, mb = (w[:, None] * a).sum(0) / w.sum(), (w[:, None] * b).sum(0) / w.sum()
    U, S, Vt = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = (S * np.diag(E)).sum() / (w[:, None] * (a - ma) ** 2).sum()
    return s, R, mb - s * R @ ma


def closest_point_fit(s, R, t, map_points, n, cap):
    for i in range(n):
        q = s * map_points @ R.T + t
        d, j = scan_tree.query(q, workers=4)
        g = max(cap * (1 - i / n), 12)
        w = (d < g * 2.5) / (1 + (d / g) ** 2)
        s, R, t = best_shift_turn_size(map_points, scan_tree.data[j], w)
    d, _ = scan_tree.query(s * map_points @ R.T + t, workers=4)
    return np.median(d), (d < 12).mean(), s, R, t


for s in (170, 200, 230, 260):
    for y in range(0, 360, 20):
        R_ = turn_about_vertical(y)
        starts.append(closest_point_fit(s, R_, vm - s * R_ @ map_points.mean(0), map_points[:700], 12, 120))
starts.sort(key=lambda b: -b[1])
print(
    "best starts (median mm, share within 12 mm, mm per unit):",
    [(round(b[0], 1), round(b[1], 2), round(b[2])) for b in starts[:6]],
)
b = closest_point_fit(*starts[0][2:], map_points, 40, 30)
s, R, t = b[2:]
print(
    "final: median distance %.1f mm, within 12 mm %.0f%%, 1 unit = %.1f mm, tilt of upright %.2f deg, photo distance "
    "%.0f cm" % (b[0], 100 * b[1], s, np.degrees(np.arccos(min(1, R[1, 1]))), photo_distance * s / 10)
)
np.savez("photos/sim.npz", s=s, R=R @ F, t=t - s * R @ F @ middle)
