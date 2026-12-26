# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Visible outline of the 3D car for every place on the route. Walls and supports in front of the car hide parts of it.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/car_outlines.py before
    JFD12_PRIVATE=<folder> uv run code/measure/wax/car_outlines.py after

Input   work/wax/cam_before.json or cam_after.json, models/jfd12_track_and_car.glb, data/render/typical_run_B.csv
Output  work/wax/masks_before.npz, masks_after.npz: one outline every 3 mm. Takes about 10 seconds each.
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Ro
from trimesh.ray.ray_pyembree import RayMeshIntersector as RI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.camera_from_edges import draw_model
from wax.model_and_route import car_triangles, typical_run

w = sys.argv[1]
c = json.load(open(f"wax/cam_{w}.json"))
cp, f, k = np.array(c["p"]), c["f"], c["k"]
_, Z, C, d = draw_model(cp, f, k, 1)
CAR = car_triangles()
print("car size", CAR.min(0).round(1), CAR.max(0).round(1))
RAYS = RI(trimesh.Trimesh(CAR, np.arange(len(CAR)).reshape(-1, 3), process=False))
run = typical_run()
s = np.array(run["s"], float)
i = np.unique(s, return_index=True)[1]
# launch ramp, upper bend with the jumps around it, return road
g = np.r_[np.arange(0, 560, 3.0), np.arange(1420, 2700, 3.0), np.arange(3250, 4220, 3.0)]
at = lambda n: np.stack([np.interp(g, s[i], np.array(run[n], float)[i, q]) for q in range(3)], 1)
p, fw, up = at("p"), at("f"), at("u")
R = Ro.from_rotvec(cp[:3]).as_matrix()


def to_pixels(P):
    Y = P @ R.T + cp[3:6]
    a = Y[:, :2] / Y[:, 2:]
    r = (a**2).sum(1)
    return a * (1 + k * r)[:, None] * f + [540, 960]


box = []
M = []
full = []  # pixels of the whole car, also the hidden ones
for j in range(len(g)):
    F = fw[j] / np.linalg.norm(fw[j])
    U = up[j] - F * (up[j] @ F)
    U /= np.linalg.norm(U)
    W = np.cross(F, U)
    A = np.stack([F, U, W])
    q = to_pixels(p[j] + CAR[::7] @ A)
    x0, y0 = np.floor(q.min(0)).astype(int) - 2
    x1, y1 = np.ceil(q.max(0)).astype(int) + 3
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(1080, x1), min(1560, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        box.append((0, 0, 0, 0))
        M.append(np.zeros(0, bool))
        full.append(0)
        continue
    D = d[y0:y1, x0:x1].reshape(-1, 3)
    o = np.tile((C - p[j]) @ A.T, (len(D), 1))
    dd = D @ A.T
    tri = RAYS.intersects_first(o, dd)
    h = tri >= 0
    t = np.full(len(D), 1e9)
    T = CAR.reshape(-1, 3, 3)[tri[h]]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    t[h] = ((T[:, 0] - o[h]) * N).sum(1) / ((dd[h] * N).sum(1) + 1e-12)
    # visible: the car is nearer than the track
    vis = h & (t < Z[y0:y1, x0:x1].ravel() + 0.3)
    box.append((x0, y0, x1, y1))
    M.append(vis)
    full.append(h.sum())
n = np.array([m.sum() for m in M])
np.savez_compressed(
    f"wax/masks_{w}.npz",
    g=g,
    box=np.array(box),
    off=np.r_[0, np.cumsum([len(m) for m in M])],
    M=np.concatenate(M),
    n=n,
    full=np.array(full),
)
print(
    w,
    "visible share at",
    [
        (int(x), round(float(n[np.abs(g - x).argmin()] / max(1, full[np.abs(g - x).argmin()])), 2))
        for x in (120, 300, 1480, 1600, 1700, 1900, 2050, 2150, 2250, 2320, 2400, 2480, 3300, 3600, 4000)
    ],
)
