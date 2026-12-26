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
"""Flattens every photo of one road joint onto the plane of the road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

joint_heights.py, road_pieces.py and wall_views.py import it. Started by itself it draws the five best views per track:

    JFD12_PRIVATE=<folder> uv run code/measure/photos/joint_views.py "1st blue"

Input   work/photos/joints.json, <track>_toy.npz, gray/, the photos and their cameras (photo_tools.py)
Output  work/photos/stack_<joint>.png
Time    about 7 seconds per joint

In the flat pictures rows run along the road in the driving direction and columns across it.
frame() gives the middle of the joint, its directions and one plane before and one after it; photos() the photos that
show the joint well and unhidden; flat() one flattened photo.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from photos.photo_tools import mesh, proj, shots

K = 8.0
LA, LS = 18.0, 20.0  # px per mm; half length along, half width across (mm)


def frame(j, tag, M=None):
    """seam centre, directions and a plane for each side, from this track's own model"""
    z = np.load(f"photos/{tag}_toy.npz")
    V = z["v"].astype(float)
    o = np.array(j["at"], float)
    t = np.array([j["dir"][0], 0, j["dir"][1]], float)
    t /= np.linalg.norm(t)
    s = np.cross([0, 1, 0], t)
    m = trimesh.Trimesh(V, z["f"], process=False)
    np.random.seed(0)
    c = m.triangles_center
    near = np.linalg.norm(c - o, axis=1) < 45
    sub = m.submesh([np.where(near)[0]], append=True)
    P, fi = trimesh.sample.sample_surface(sub, 150000)
    N = sub.face_normals[fi]
    d = P - o
    a, b = d @ t, d @ s
    k = (np.abs(a) < LA) & (np.abs(b) < LS) & (np.abs(d[:, 1]) < 12) & (N[:, 1] > 0.8)
    out = []
    for q in (k & (a < -1.5), k & (a > 1.5)):
        X = np.c_[np.ones(q.sum()), a[q], b[q]]
        w = np.ones(q.sum())
        for _ in range(30):
            cf, *_ = np.linalg.lstsq(X * w[:, None], d[q][:, 1] * w, rcond=None)
            e = d[q][:, 1] - X @ cf
            sg = max(1.4826 * np.median(np.abs(e)), 0.1)
            w = 1 / (1 + (e / (2 * sg)) ** 2)
        out.append(cf)
    return o, t, s, out


def grid():
    a = (np.arange(int(2 * LA * K)) + 0.5) / K - LA
    b = (np.arange(int(2 * LS * K)) + 0.5) / K - LS
    return np.meshgrid(a, b, indexing="ij")


def surface(o, t, s, cf, A, B):
    return o + A[..., None] * t + B[..., None] * s + (cf[0] + cf[1] * A + cf[2] * B)[..., None] * np.array([0, 1.0, 0])


def photos(tag, o, R, t, s, minres=2.2):
    L = []
    for q in shots(tag):
        T = q["T"]
        C = -T[:, :3].T @ T[:, 3]
        X = o + [0, 3, 0]
        pts = np.array([X + u * t + v * s for u in (-9, 0, 7) for v in (-8, 0, 8)])
        uv, z = proj(q, pts)
        d = C - pts
        r = np.linalg.norm(d, axis=1)
        d /= r[:, None]
        if (
            z.min() < 60
            or uv.min() < 20
            or uv[:, 0].max() > 3004
            or uv[:, 1].max() > 4012
            or d[4, 1] < 0.3
            or 3087 / r[4] < minres
        ):
            continue
        loc, ray, _ = R.intersects_location(pts + 4 * d, d, multiple_hits=False)
        if len(set(ray.tolist())) > 2:
            continue
        L.append(dict(q, C=C, d=d[4], res=3087 / r[4]))
    return L


def flat(ph, X):
    uv, _ = proj(ph, X.reshape(-1, 3))
    m = uv.reshape(X.shape[:2] + (2,)).astype(np.float32) - 0.5
    # the last letter of the folder name photos_A or photos_B is the track
    G = np.load(f"photos/gray/{ph['file'].split('/')[-2][-1]}_{ph['id']}.npy", mmap_mode="r")
    x0, y0 = np.maximum(m.reshape(-1, 2).min(0).astype(int) - 8, 0)
    x1, y1 = np.minimum(m.reshape(-1, 2).max(0).astype(int) + 9, [3024, 4032])
    if x1 - x0 < 20 or y1 - y0 < 20:
        return np.zeros(m.shape[:2], np.float32)
    g = np.asarray(G[y0:y1, x0:x1]).astype(np.float32)
    f = max(1.0, ph["res"] / K)
    g = cv2.GaussianBlur(g, (0, 0), 0.5 * f) if f > 1.3 else g
    return cv2.remap(g, (m[..., 0] - x0).astype(np.float32), (m[..., 1] - y0).astype(np.float32), cv2.INTER_CUBIC)


if __name__ == "__main__":
    J = json.load(open("photos/joints.json"))
    name = sys.argv[1]
    rows = []
    for tag in "AB":
        o, t, s, cf = frame(J[name], tag)
        R = RayMeshIntersector(mesh(tag))
        A, B = grid()
        X = np.where((A < 0)[..., None], surface(o, t, s, cf[0], A, B), surface(o, t, s, cf[1], A, B))
        L = photos(tag, o, R, t, s)
        L.sort(key=lambda p: -p["res"] * min(1, p["sharp"] / 0.15))
        print(
            tag,
            name,
            "photos",
            len(L),
            "best px/mm",
            [round(p["res"], 1) for p in L[:8]],
            "plane before",
            cf[0].round(3),
            "after",
            cf[1].round(3),
        )
        F = [flat(p, X) for p in L[:5]]
        rows.append(np.hstack([np.uint8(np.clip((f - gaussian_filter(f, 40)) * 2.2 + 110, 0, 255)) for f in F]))
    w = max(r.shape[1] for r in rows)
    cv2.imwrite(
        f"photos/stack_{name.replace(' ', '_')}.png",
        np.vstack([np.pad(r, ((0, 6), (0, w - r.shape[1])), constant_values=255) for r in rows]),
    )
