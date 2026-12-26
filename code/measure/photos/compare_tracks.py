# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Lays the photo model of B onto the model of A and measures how every part of the toy sits on the two copies.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/compare_tracks.py A B

Input   work/photos/A_toy.npz, B_toy.npz
Output  work/photos/T_B_to_A.npy: 4 x 4 matrix from B to A. All other scripts use it to look at the same place on both.
        work/photos/compare_A_B.json and a printed table: shift and tilt of each part.
Time    about 6 seconds

How: point-to-plane fit with free size (this gives the size factor 1.0035 between the two models), then only the dark
blue base and posts, because these parts are screwed together and do not bend. After that every part on its own.
Part of docs/METHODS.md, chapter 1.
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


ta, tb = sys.argv[1:3]


def load(t):
    z = np.load(f"photos/{t}_toy.npz")
    return trimesh.Trimesh(z["v"].astype(float), z["f"], process=False), z["col"].astype(float)


def surface_points(m, c, n, seed=0):
    np.random.seed(seed)
    p, fi = trimesh.sample.sample_surface(m, n)
    return p, m.face_normals[fi], c[m.faces[fi]].mean(1)


(A, ca), (B, cb) = load(ta), load(tb)
points_a, normals_a, CA = surface_points(A, ca, 900000)
tree = cKDTree(points_a)


def point_to_plane_fit(p, n, T=None, it=40, reach=6.0, size=False):
    """robust point-to-plane: moves p (from B) onto A; with size=True the scale is free as well. Returns 4x4,
    residuals, share matched
    """
    T = np.eye(4) if T is None else T.copy()
    for i in range(it):
        s0 = np.cbrt(np.linalg.det(T[:3, :3]))
        q = p @ T[:3, :3].T + T[:3, 3]
        nn = n @ T[:3, :3].T / s0
        d, j = tree.query(q, distance_upper_bound=reach if i > 8 else reach * 2.5, workers=5)
        ok = np.where(np.isfinite(d))[0]
        g = (nn[ok] * normals_a[j[ok]]).sum(1) > 0.75
        ok = ok[g]
        jj = j[ok]
        r = ((q[ok] - points_a[jj]) * normals_a[jj]).sum(1)
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.12)
        w = 1 / (1 + (r / (2 * s)) ** 2)
        c = q[ok].mean(0)
        J = np.c_[np.cross(q[ok] - c, normals_a[jj]), normals_a[jj]]
        if size:
            J = np.c_[J, ((q[ok] - c) * normals_a[jj]).sum(1)]
        x = -np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(J.shape[1]), (J * w[:, None]).T @ r)
        D = np.eye(4)
        D[:3, :3] = Ro.from_rotvec(x[:3]).as_matrix() * (1 + (x[6] if size else 0))
        D[:3, 3] = c + x[3:6] - D[:3, :3] @ c
        T = D @ T
        if np.abs(x[:3]).max() < 2e-6 and np.abs(x[3:6]).max() < 2e-4 and i > 10:
            break
    return T, r, len(ok) / len(p)


by_colour = lambda c: dict(
    dark=((c[:, 0] - c[:, 2]) < -15) & (c.max(1) < 135),
    blue=((c[:, 0] - c[:, 2]) < -25) & (c.max(1) >= 120),
    orange=((c[:, 0] - c[:, 2]) > 40) & ((c[:, 1] - c[:, 0]) < 0),
    green=((c[:, 1] - c[:, 0]) > 10) & ((c[:, 0] - c[:, 2]) > 10),
)
p, n, c = surface_points(B, cb, 70000, 1)
T0, r0, s0 = point_to_plane_fit(p, n, size=True)
print(
    "whole toy: %.0f%% matched, typical distance %.2f mm (90%% below %.2f), size factor %.4f"
    % (100 * s0, np.median(np.abs(r0)), np.percentile(np.abs(r0), 90), np.cbrt(np.linalg.det(T0[:3, :3])))
)
pb, nb, c2 = surface_points(B, cb, 700000, 2)
kind = by_colour(c2)
moved_by = lambda T: pb @ T[:3, :3].T + T[:3, 3]
q = moved_by(T0)
some_of = lambda k, n=60000: (lambda i: i[np.random.default_rng(0).permutation(len(i))[:n]])(np.where(k)[0])
low = kind["dark"] & (q[:, 1] < 200)
i = some_of(low)
Tb, rb, sb = point_to_plane_fit(pb[i], nb[i], T0, reach=4.0)
D = Tb @ np.linalg.inv(T0)
print(
    "dark blue base and posts: %d points, %.0f%% matched, typical %.2f mm; moved %.2f mm against the whole-toy fit"
    % (low.sum(), 100 * sb, np.median(np.abs(rb)), np.linalg.norm(moved_by(Tb)[i].mean(0) - q[i].mean(0)))
)
np.save(f"photos/T_{tb}_to_{ta}.npy", Tb)
x, y, z = q.T
# direction seen from the middle of the upper bend, it tells the four pieces apart
ang = np.degrees(np.arctan2(z + 250, x + 100))
upper_bend = kind["blue"] & (y > 250) & (y < 345) & (x > -275) & (x < 85) & (z < -85)
parts = {
    "base left (batteries)": kind["dark"] & (y < 110) & (x < -60),
    "base right": kind["dark"] & (y < 110) & (x >= -60),
    "posts": kind["dark"] & (y >= 110),
    "loop": kind["orange"] & (y > 150),
    "upper bend: all": upper_bend,
    "  piece 1 (entry)": upper_bend & (ang > 120) & (ang <= 170),
    "  piece 2": upper_bend & ((ang < -53) | (ang > 174)),
    "  piece 3": upper_bend & (ang > -47) & (ang < 9),
    "  piece 4 (exit)": upper_bend & (ang > 14) & (ang < 62),
    "green after the bend": kind["green"] & (y > 200) & (x > -130) & (x < 20) & (z > -150) & (z < -20),
    "lower bend": kind["blue"] & (y > 170) & (y < 275) & (x < -150) & ~upper_bend,
    "lower orange ramps": kind["orange"] & (y < 110),
}
print("\nhow each part of B sits compared with A, both standing on the same base (mm, degrees)")
res = {}
for name, k in parts.items():
    if k.sum() < 1500:
        print(f"{name:24s} too few points ({k.sum()})")
        continue
    i = some_of(k, 50000)
    T, r, s = point_to_plane_fit(pb[i], nb[i], Tb, reach=5.0)
    D = T @ np.linalg.inv(Tb)
    m = (pb[i] @ Tb[:3, :3].T + Tb[:3, 3]).mean(0)
    mv = -(D[:3, :3] @ m + D[:3, 3] - m)
    rv = -np.degrees(Ro.from_matrix(D[:3, :3]).as_rotvec())
    res[name.strip()] = dict(
        move=mv.round(3).tolist(), turn=rv.round(3).tolist(), fit=float(np.median(np.abs(r))), n=int(k.sum())
    )
    print(
        f"{name:24s} x {mv[0]:+.2f}  up {mv[1]:+.2f}  z {mv[2]:+.2f} | tilt about x {rv[0]:+.2f} y {rv[1]:+.2f} z "
        f"{rv[2]:+.2f} | left over {np.median(np.abs(r)):.2f} mm ({k.sum()} pts, {100 * s:.0f}%)"
    )
json.dump(res, open(f"photos/compare_{ta}_{tb}.json", "w"))
