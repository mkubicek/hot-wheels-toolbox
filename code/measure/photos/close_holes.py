# /// script
# requires-python = ">=3.12"
# dependencies = ["networkx>=3.3", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Cuts the toy out of the photo model and closes holes in the plain road surfaces.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/close_holes.py <A or B>

Input   work/photos/<track>_full.npz
Output  work/photos/<track>_toy.npz    the toy as measured, holes open: used for every comparison of A and B
        work/photos/<track>_guide.npz  the same with closed holes: used to find out what hides what, and for the driving line
        work/photos/<track>_faces.npz  which triangles belong to the toy
        Prints every hole, its size and whether it was closed.
Time    some seconds

How: the toy is what has a strong colour or stands above the table; loose bits are dropped. Then the road is looked at
from above on a 2 mm grid, layer by layer. A hole is closed if it is between 2.2 and 95 cm2, lies inside the road and
the road around it fits one smooth surface. The patch follows this surface. On A 10 holes were closed, together about
100 cm2.
"""

import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


tag = sys.argv[1]
z = np.load(f"photos/{tag}_full.npz")
v, f, col, table = z["v"].astype(float), z["f"], z["col"].astype(float), float(z["table"])
c = col[f].mean(1)
colour_strength = (c.max(1) - c.min(1)) / np.maximum(c.max(1), 1)
m = v[f].mean(1)
x, y, zz = m.T
box = (
    (x > -500)
    & (x < 440)
    & (zz > -420)
    & (zz < 500)
    & (y > table - 2)
    & (y < 690)
    & ~(((x > 140) & (zz < -60)) if tag[0] == "A" else ((x < -230) & (zz > 350)))
)
case = (x > -215) & (x < 115) & (zz > 0) & (zz < 265) & (y > table + 14) & (y < 105)
toy = box & (
    ((y > table + 25) & ((colour_strength > 0.25) | (y > table + 60)))
    | ((y > table + 1.5) & (colour_strength > 0.52))
    | case
)
model = trimesh.Trimesh(v, f, process=False)
neighbours = model.face_adjacency
n = len(f)
# majority vote of the neighbours, removes single wrong triangles
for _ in range(8):
    cnt = np.bincount(neighbours[:, 0], weights=toy[neighbours[:, 1]], minlength=n) + np.bincount(
        neighbours[:, 1], weights=toy[neighbours[:, 0]], minlength=n
    )
    deg = np.bincount(neighbours.ravel(), minlength=n)
    toy = np.where(cnt >= 2, box, np.where(deg - cnt >= 2.5, False, toy))
T = trimesh.Trimesh(v, f[toy], process=False)
piece_of = trimesh.graph.connected_component_labels(T.face_adjacency, node_count=len(T.faces))
piece_area = np.bincount(piece_of, weights=T.area_faces)
toy_faces = f[toy][piece_area[piece_of] > 900]
np.savez(f"photos/{tag}_faces.npz", f=toy_faces)
u, inv = np.unique(toy_faces, return_inverse=True)
V, F, K = v[u], inv.reshape(-1, 3), col[u]
T = trimesh.Trimesh(V, F, process=False)

_, nb = cKDTree(np.c_[V, T.vertex_normals * 6]).query(np.c_[V, T.vertex_normals * 6], k=17, workers=4)
K = np.median(K[nb], 1)
print("toy: %d triangles, %d pieces" % (len(F), (piece_area > 900).sum()))
np.random.seed(0)
samples, fi = trimesh.sample.sample_surface(T, 3000000)
normals = T.face_normals[fi]
C = K[F[fi]].mean(1)
up = normals[:, 1] > 0.62
step = 2.0
pv, pf, pc, closed = [], [], [], []
base = 0
# boxes seen from above: x from to, z from to, height from to (mm)
LAYERS = dict(
    upper=((-262, 75), (-405, -95), (250, 350)),
    lower=((-475, -150), (-265, 70), (185, 285)),
    ramps=((-70, 440), (-70, 480), (table + 7, 112)),
    kick=((-150, 120), (-120, 170), (60, 215)),
)
for name, ((x0, x1), (z0, z1), (y0, y1)) in LAYERS.items():
    k = (
        up
        & (samples[:, 0] > x0)
        & (samples[:, 0] < x1)
        & (samples[:, 2] > z0)
        & (samples[:, 2] < z1)
        & (samples[:, 1] > y0)
        & (samples[:, 1] < y1)
    )
    p, q = samples[k], C[k]
    W, H = int((x1 - x0) / step), int((z1 - z0) / step)
    i = np.clip(((p[:, 0] - x0) / step).astype(int), 0, W - 1)
    j = np.clip(((p[:, 2] - z0) / step).astype(int), 0, H - 1)
    o = np.argsort(p[:, 1])
    h = np.full((H, W), np.nan)
    h[j[o], i[o]] = p[o, 1]
    cc = np.zeros((H, W, 3))
    cc[j[o], i[o]] = q[o]
    # anything of the toy standing in a cell (walls, posts) also counts as "not empty"
    k2 = (
        (samples[:, 0] > x0)
        & (samples[:, 0] < x1)
        & (samples[:, 2] > z0)
        & (samples[:, 2] < z1)
        & (samples[:, 1] > y0)
        & (samples[:, 1] < y1)
    )
    full = np.zeros((H, W), bool)
    full[
        np.clip(((samples[k2, 2] - z0) / step).astype(int), 0, H - 1),
        np.clip(((samples[k2, 0] - x0) / step).astype(int), 0, W - 1),
    ] = True
    full = nd.binary_closing(full, iterations=1)
    hole_number, n_ = nd.label(~full)
    for a in range(1, n_ + 1):
        cell = hole_number == a
        cm2 = cell.sum() * step * step / 100
        jj, ii = np.where(cell)
        if cm2 < 2.2 or cm2 > 95 or ii.min() == 0 or jj.min() == 0 or ii.max() == W - 1 or jj.max() == H - 1:
            continue
        rim = nd.binary_dilation(cell, iterations=5) & ~cell & np.isfinite(h)
        rj, ri = np.where(rim)
        if len(rj) < 40:
            continue
        r = np.c_[ri, rj].astype(float)
        hh = h[rj, ri]
        X = np.c_[r, np.ones(len(r))]
        r0 = r - r.mean(0)
        X = np.c_[r, np.ones(len(r))]
        X = np.c_[X, r0[:, 0] ** 2 / 1e3, r0[:, 1] ** 2 / 1e3, r0[:, 0] * r0[:, 1] / 1e3] if cm2 > 16 else X
        best = None
        for start in (
            (25, 45, 70) if cm2 > 16 else (None,)
        ):  # the floor, not the walls beside it: start from the lower part of the rim
            w = np.ones(len(r)) if start is None else np.exp(-np.abs(hh - np.percentile(hh, start)) / 4)
            for _ in range(15):
                b, *_ = np.linalg.lstsq(X * w[:, None], hh * w, rcond=None)
                e = hh - X @ b
                w = 1 / (1 + (e / 2.5) ** 2)
            sc = (np.abs(e) < 5).mean()
            if best is None or sc > best[0] + 0.04:
                best = (sc, b, e)
        b, e = best[1:]
        ok = np.abs(e) < (5 if cm2 > 16 else 7)
        share = ok.mean()
        slope = np.degrees(np.arctan(np.hypot(b[0], b[1]) / step))
        cr = np.median(cc[rj[ok], ri[ok]], 0) if ok.any() else np.zeros(3)
        sat = (cr.max() - cr.min()) / max(cr.max(), 1)
        big = nd.binary_dilation(cell, iterations=2)
        sj, si = np.where(big)
        surr = nd.binary_dilation(cell, iterations=3) & ~cell
        enclosed = (np.isfinite(h) & surr).sum() / max(surr.sum(), 1)
        good = share > (0.38 if cm2 > 16 else 0.55) and enclosed > 0.45 and sat > 0.5 and ok.sum() > 30
        print(
            f"{name:6s} hole at x {x0 + ii.mean() * step:5.0f} z {z0 + jj.mean() * step:5.0f}: {cm2:4.1f} cm2, "
            f"height {np.median(hh):4.0f}, rim fits {100 * share:3.0f}%, enclosed {100 * enclosed:3.0f}%, slope "
            f"{slope:2.0f} deg, colour {cr.astype(int)} -> {'fill' if good else 'leave'}"
        )
        if not good:
            continue
        s = np.random.permutation(np.where(ok)[0])[:350]
        rb = RBFInterpolator(r[s], hh[s], smoothing=30, kernel="thin_plate_spline")
        yy = rb(np.c_[si, sj].astype(float))
        idx = -np.ones((H, W), int)
        idx[sj, si] = np.arange(len(sj))
        vt = np.c_[x0 + (si + 0.5) * step, yy - 0.3, z0 + (sj + 0.5) * step]
        q0 = idx[:-1, :-1]
        q1 = idx[:-1, 1:]
        q2 = idx[1:, :-1]
        q3 = idx[1:, 1:]
        full4 = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
        tri = np.r_[np.c_[q0[full4], q2[full4], q1[full4]], np.c_[q1[full4], q2[full4], q3[full4]]]
        pv += [vt, vt - [0, 2.5, 0]]
        pf += [tri + base, tri[:, ::-1] + base + len(vt)]
        base += 2 * len(vt)
        pc.append(np.repeat(cr[None], 2 * len(vt), 0))
        closed.append((name, x0 + ii.mean() * step, float(np.median(yy)), z0 + jj.mean() * step, cm2))
pv, pf, pc = np.concatenate(pv), np.concatenate(pf), np.concatenate(pc)
print("closed", len(closed), "holes, together %.0f cm2" % sum(i[4] for i in closed))
np.savez(
    f"photos/{tag}_guide.npz",
    v=np.r_[V, pv],
    f=np.r_[F, pf + len(V)],
    col=np.r_[K, pc].astype(np.uint8),
    plain=np.r_[np.zeros(len(V), bool), np.ones(len(pv), bool)],
    table=table,
    holes=np.array([i[1:] for i in closed]),
)
np.savez(f"photos/{tag}_toy.npz", v=V, f=F, col=K.astype(np.uint8), table=table)
