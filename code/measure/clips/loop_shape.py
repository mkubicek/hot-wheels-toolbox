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
"""Shape of the big loop from the photo model: circle, axis and sideways drift of the channel.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/loop_shape.py

Input   work/photos/A_toy.npz, A_guide.npz
Output  work/photos/loop.npz
Time    about 1 second

How: a circle is fitted to all orange points above the bend. Then rays from its axis find the floor of the channel.
"""

import sys
from pathlib import Path

import numpy as np
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from photos.photo_tools import mesh

z = np.load("photos/A_toy.npz")
v = z["v"].astype(float)
c = z["col"].astype(float)
o = (c[:, 0] - c[:, 2] > 60) & (c[:, 1] < c[:, 0] * 0.62) & (v[:, 1] > 345)
orange = v[o]
print("orange points", o.sum(), "box", orange.min(0).round(0), orange.max(0).round(0))
m = orange.mean(0)
U, S, Vt = np.linalg.svd((orange - m)[:: max(1, len(orange) // 40000)], full_matrices=False)
ax = Vt[2]
ax *= np.sign(ax[2]) if abs(ax[2]) > 0.3 else 1
for _ in range(20):
    e2 = np.array([0, 1.0, 0]) - ax * ax[1]
    e2 /= np.linalg.norm(e2)
    e1 = np.cross(e2, ax)
    q = np.c_[(orange - m) @ e1, (orange - m) @ e2]
    A = np.c_[2 * q, np.ones(len(q))]
    w = np.ones(len(q))
    for _ in range(20):
        s = np.linalg.lstsq(A * w[:, None], (q**2).sum(1) * w, rcond=None)[0]
        r = np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)
        d = np.hypot(q[:, 0] - s[0], q[:, 1] - s[1]) - r
        w = 1 / (1 + (d / 8) ** 2)
    k = np.abs(d) < 22
    ph = np.arctan2(q[:, 1] - s[1], q[:, 0] - s[0])
    h = (orange - m) @ ax
    B = np.c_[np.ones(k.sum()), np.cos(ph[k]), np.sin(ph[k])]
    f = np.linalg.lstsq(B, h[k], rcond=None)[0]
    n = ax - (f[1] * e1 + f[2] * e2) / r * 0.5
    n /= np.linalg.norm(n)
    if np.abs(n - ax).max() < 1e-4:
        break
    ax = n
centre = m + s[0] * e1 + s[1] * e2
print("centre", centre.round(1), "radius (mean of the orange)", round(r, 1), "axis", ax.round(3))
rays = RayMeshIntersector(mesh("A"))
out = []
# channel floor seen from the axis, at every angle and sideways offset
off = np.arange(-60, 61, 3.0)
phi = np.radians(np.arange(-90, 270, 4.0))
for a in phi:
    u = np.cos(a) * e1 + np.sin(a) * e2
    O = centre + off[:, None] * ax
    loc, ray, _ = rays.intersects_location(O, np.tile(u, (len(off), 1)), multiple_hits=False)
    d = np.full(len(off), np.nan)
    d[ray] = np.linalg.norm(loc - O[ray], axis=1)
    ok = (d > r - 30) & (d < r + 30)
    if ok.sum() < 4:
        out.append((np.degrees(a), np.nan, np.nan))
        continue
    dm = np.nanmax(d[ok])
    fl = ok & (d > dm - 5)
    out.append((np.degrees(a), float(np.median(d[fl])), float(off[fl].mean())))
o = np.array(out)
np.savez("photos/loop.npz", o=o, C=centre, e1=e1, e2=e2, ax=ax, r=r)
print("angle floor-radius sideways")
print("\n".join(" ".join(f"{x:7.1f}" for x in q) for q in o[::6]))
