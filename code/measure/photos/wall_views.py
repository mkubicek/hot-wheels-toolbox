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
"""Flattens every photo of the outer wall of the upper bend at one joint.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/wall_views.py "<joint>" <A or B>

Set CAL_A and CAL_B as for joint_heights.py; SFX=1 or 2 for the halves of the photos.

Input   work/photos/joints.json, A_toy.npz, T_B_to_A.npy, gray/, the photo list and the cameras
Output  work/photos/wall_<joint>_<track>.npz, for wall_seams.py
Time    some seconds per joint
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import photos.joint_views as stack
from photos.joint_views import flat
from photos.photo_tools import mesh, proj, shots

name, tag = sys.argv[1:3]
key = name.replace(" ", "_")
K = 10.0
stack.K = K
J = json.load(open("photos/joints.json"))[name]
T = np.load("photos/T_B_to_A.npy")
# radius of the outer wall in mm
R0 = 125.0
z = np.load("photos/A_toy.npz")
m = trimesh.Trimesh(z["v"].astype(float), z["f"], process=False)
o = np.array(J["at"], float)
t = np.array([J["dir"][0], 0, J["dir"][1]])
t /= np.linalg.norm(t)
up = np.array([0, 1.0, 0])
s = np.cross(up, t)
c = m.triangles_center
sub = m.submesh([np.where(np.linalg.norm(c - o, axis=1) < 60)[0]], append=True)
np.random.seed(0)
P, fi = trimesh.sample.sample_surface(sub, 300000)
N = sub.face_normals[fi]
d = P - o
a, x, h = d @ t, d @ s, d[:, 1]
k = (np.abs(a) < 14) & (x > 0) & (x < 45) & (N @ s < -0.75)
lo = np.percentile(h[k], 3)
hi = np.percentile(h[k], 97)
k &= (h > lo + 4) & (h < hi - 4)
X = np.c_[np.ones(k.sum()), a[k], h[k]]
y = x[k] + a[k] ** 2 / (2 * R0)
w = np.ones(k.sum())
for _ in range(40):
    cf = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
    e = y - X @ cf
    sg = max(1.4826 * np.median(np.abs(e)), 0.1)
    w = 1 / (1 + (e / (2 * sg)) ** 2)
n = -s + cf[2] * up + cf[1] * t
n /= np.linalg.norm(n)
u = up + cf[2] * s
u /= np.linalg.norm(u)
tt = np.cross(u, n)
tt *= np.sign(tt @ t)
hm = 0.0
O = o + cf[0] * s
if tag == "B":
    Ti = np.linalg.inv(T)
    L3 = Ti[:3, :3] / np.cbrt(np.linalg.det(Ti[:3, :3]))
    O = Ti[:3, :3] @ O + Ti[:3, 3]
    n, u, tt = L3 @ n, L3 @ u, L3 @ tt
A0, A1, B0, B1 = -16.0, 16.0, float(np.floor(lo - 6)), float(np.ceil(hi + 8))
aa = (np.arange(int((A1 - A0) * K)) + 0.5) / K + A0
bb = (np.arange(int((B1 - B0) * K)) + 0.5) / K + B0
AA, BB = np.meshgrid(aa, bb, indexing="ij")
S = O + AA[..., None] * tt + BB[..., None] * u + (AA**2 / (2 * R0))[..., None] * n
R = RayMeshIntersector(mesh(tag))
L = []
mid = (lo + hi) / 2
for q in shots(tag):
    C = -q["T"][:, :3].T @ q["T"][:, 3]
    pts = np.array([O + i * tt + j * u for i in (-7, 0, 7) for j in (lo + 4, mid, hi - 4)])
    uv, zz = proj(q, pts)
    dd = C - pts
    r = np.linalg.norm(dd, axis=1)
    dd /= r[:, None]
    if (
        zz.min() < 60
        or uv.min() < 20
        or uv[:, 0].max() > 3004
        or uv[:, 1].max() > 4012
        or dd[4] @ n < 0.28
        or 3087 / r[4] < 2.2
    ):
        continue
    loc, ray, _ = R.intersects_location(
        pts + (4 if tag == "A" else 9) * dd + (0 if tag == "A" else 3) * n, dd, multiple_hits=False
    )
    if len(set(ray.tolist())) > 3:
        continue
    L.append(dict(q, C=C, d=dd[4], res=3087 / r[4]))
im = np.array([flat(p, S) for p in L]) if L else np.zeros((0, len(aa), len(bb)))
w = np.array([min(p["res"], 8) * min(1, p["sharp"] / 0.15) for p in L])
Cc = np.array([[(p["C"] - O) @ tt, (p["C"] - O) @ u, (p["C"] - O) @ n] for p in L])
sfx = os.environ.get("SFX", "")
np.savez(
    f"photos/wall_{key}_{tag}{sfx}.npz",
    im=im,
    C=Cc,
    w=w,
    ids=np.array([p["id"] for p in L]),
    res=np.array([p["res"] for p in L]),
    a=aa,
    b=bb,
    lo=lo,
    hi=hi,
    lean=cf[2],
    fit=sg,
)
tau = Cc[:, 0] / Cc[:, 2] if len(L) else np.zeros(1)
print(
    f"{tag} {name}: {len(L)} photos, wall from {lo:.0f} to {hi:.0f} mm above the road joint, leans "
    f"{np.degrees(np.arctan(cf[2])):+.0f} deg, mesh scatter {sg:.2f}, viewing directions {tau.min():+.1f} to "
    f"{tau.max():+.1f}, best px/mm {np.sort([p['res'] for p in L])[::-1][:4].round(1)}"
)
