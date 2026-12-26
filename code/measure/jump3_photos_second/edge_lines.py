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
"""Brightness across the edges of the ramp and the road and across the first slots, in every photo.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/edge_lines.py A A.npz j_A.pkl
    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/edge_lines.py B B.npz j_B.pkl

Input   the photos (private), work/jump3_photos_second/A.npz or B.npz, work/photos/A_guide.npz (what hides what)
Output  work/jump3_photos_second/j_A.pkl or j_B.pkl.
Time    about 30 seconds

For every line the photos are sampled at right angles to it, up to 2.6 mm to each side. The start places are rounded
values read from the photos.
"""

import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos_second.cameras import FOLDER, read_photo, to_local
from jump3_photos_second.moved_cameras import own_cameras


def edge_list(tag):
    # start values: rounded numbers (search windows are wider than their errors). name: (d1,h1,n1),(d2,h2,n2), kind
    a = tag == "A"
    g = (-3.4, 264.7, -12), (-1.8, 266.0, 12)
    gb = (-4.2, 263.8, -12), (-3.1, 264.6, 12)
    b = (57.3, 234.8, -26), (57.4, 234.7, 18)
    bb = (56.6, 235.3, -26), (56.9, 234.4, 18)
    gg = g if a else gb
    bl = b if a else bb
    dn = lambda L, t: tuple((p[0], p[1] - t, p[2]) for p in L)
    s = 0 if a else -1.6
    F = dict(Gt=(gg, "gt"), Gb=(dn(gg, 1.75), "gb"), Bt=(bl, "bt"), Bb=(dn(bl, 1.2), "bb"))
    for nm, d1, d2, n1, n2, h1, h2 in (
        ("S1a", 117.0, 117.8, -8.3, 2.9, 233.9, 232.9),
        ("S1b", 125.7, 126.5, -8.3, 2.9, 233.6, 232.7),
        ("S2a", 135.3, 136.4, -10, 1.2, 233.4, 232.5),
        ("S2b", 144.0, 145.0, -10, 1.2, 233.3, 232.3),
    ):
        F[nm] = (((d1, h1 + s, n1), (d2, h2 + s, n2)), "top")
    r = 0 if a else -1.2
    q = 0 if a else 2.0
    e = 0 if a else -1.4
    for nm, d1, d2, n1, n2, h1, h2 in (
        ("R1a", -80.3, -80.0, -4.4, 3.8, 269.2, 268.9),
        ("R1b", -74.8, -74.1, -4.4, 3.8, 268.8, 268.6),
        ("R2a", -66.1, -65.7, -5.4, 2.7, 268.1, 268.0),
        ("R2b", -60.5, -59.7, -5.4, 2.7, 267.7, 267.7),
    ):
        F[nm] = (((d1 + e, h1 + r, n1 + q), (d2 + e, h2 + r, n2 + q)), "top")
    return F


def can_be_seen(kind, phi):
    if kind == "gt":
        return phi > -88
    if kind == "gb":
        return -180 < phi < 86 and phi > -175
    if kind == "bt":
        return (phi > 4) or phi < -95
    if kind == "bb":
        return phi < -4 or phi > 94
    if kind == "top":
        return phi > 12


_mesh = {}


def mesh_rays(tag):
    if "A" not in _mesh:
        z = np.load("photos/A_guide.npz")
        m = trimesh.Trimesh(to_local(z["v"]), z["f"], process=False)
        _mesh["A"] = RayMeshIntersector(m)
    return _mesh["A"]


def nothing_in_front(tag, C, q, lift):
    R = mesh_rays(tag)
    d = C - q
    r = np.linalg.norm(d, axis=1)
    d /= r[:, None]
    hit = R.intersects_any(q + d * lift, d)
    return ~hit


if __name__ == "__main__":
    tag, ba, out, mo = sys.argv[1], FOLDER + sys.argv[2], FOLDER + sys.argv[3], 25
    t0 = time.time()
    CC = own_cameras(ba, tag, mo)
    F = edge_list(tag)
    o = np.arange(-2.6, 2.6 + 1e-9, 0.05)
    rec = []
    for i, c in CC.items():
        im = None
        for nm, ((a, b), kind) in F.items():
            a = np.array(a, float)
            b = np.array(b, float)
            m = (a + b) / 2
            v = c.C - m
            phi = np.degrees(np.arctan2(v[1], v[0]))
            if not can_be_seen(kind, phi):
                continue
            L = np.linalg.norm(b - a)
            ns = int(max(5, round(L / 2.0)))
            fr = (np.arange(ns) + 0.5) / ns
            nsub = 7
            sub = (np.arange(nsub) - (nsub - 1) / 2) / nsub / ns
            T = (fr[:, None] + sub).ravel()
            P = a + T[:, None] * (b - a)
            z = c.z(P)
            if z.min() < 60:
                continue
            u = c.px(P)
            r = c.f / z
            if u.min() < 14 or u[:, 0].max() > 3009 or u[:, 1].max() > 4017 or r.mean() < 2.9:
                continue
            fre = nothing_in_front(tag, c.C, P[nsub // 2 :: nsub] + np.array([0, 0.5, 0]), 5.0 if tag == "A" else 7.0)
            if fre.sum() < 3:
                continue
            du = (b - a) / L
            t = c.px(P + 0.5 * du) - c.px(P - 0.5 * du)
            ln = np.linalg.norm(t, axis=1)
            if (ln / r).mean() < 0.3:
                continue
            t /= ln[:, None]
            nv = np.c_[-t[:, 1], t[:, 0]]
            J = np.stack([((c.px(P + 0.5 * e) - c.px(P - 0.5 * e)) * nv).sum(1) for e in np.eye(3)], 1) / r[:, None]
            if im is None:
                im = read_photo(c)
            q = u[:, None] + nv[:, None] * (o[None, :, None] * r[:, None, None])
            pf = (
                cv2.remap(im, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_CUBIC)
                .astype(np.float32)
                .reshape(ns, nsub, len(o), 3)
                .mean(1)
            )
            J = J.reshape(ns, nsub, 3).mean(1)
            rm = float(r.mean())
            sg = max(0.85 / rm, 0.1) / 0.05
            g = gaussian_filter1d(pf, sg, axis=1, order=1) * sg
            G = np.sqrt((g**2).sum(2))
            ax = np.linalg.norm((c.px(P) - c.c) / c.f, axis=1).mean()
            rec.append(
                dict(
                    id=i,
                    f=nm,
                    fr=fr,
                    P=P[nsub // 2 :: nsub],
                    J=J,
                    g=G,
                    pf=pf[:, ::4].astype(np.uint8),
                    free=fre,
                    r=rm,
                    phi=phi,
                    az=np.degrees(np.arctan2(v[2], v[0])),
                    n=c.nobs,
                )
            )
    pickle.dump(dict(rec=rec, o=o, F=F, cams={i: (c.C, c.f) for i, c in CC.items()}), open(out, "wb"))
    print(tag, ba, len(CC), "photos", dict(Counter(q["f"] for q in rec)), f"{time.time() - t0:.0f}s")
