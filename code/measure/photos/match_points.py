# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Finds the same points in different photos. The 3D model tells where a point must appear in the other photo.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/match_points.py <A or B>

Input   work/photos/pf<track>/ (find_points.py), <track>_poses.json, <track>_full.npz
Output  work/photos/pmatch_<track>.npz: pairs of photos and the matching points
Time    less than 1.5 minutes with 8 processes

How: every point is followed along its line of sight to the model. In the other photo only points within 16 pixels of
the expected place are compared. A match must be clearly better than the second best and must hold in both directions.
Each photo is compared with up to 26 photos from a similar direction.
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


track = sys.argv[1]
poses = json.load(open(f"photos/{track}_poses.json"))
ids = sorted(poses)
n = len(ids)
T = np.array([poses[i] for i in ids])
R0 = T[:, :, :3]
C = -np.einsum("nji,nj->ni", R0, T[:, :, 3])
# focal length in pixels of the 12 megapixel photo: 26 mm (35 mm equivalent) times the factor measured for this lens
FOCAL = 26 / 43.2666 * 5040 * 1.0192
MIDDLE = np.array([1512.0, 2016.0])


def line_of_sight(p, i):
    q = (p - MIDDLE) / FOCAL
    r = (q**2).sum(1)
    q = q / (1 + 0.0102 * r)[:, None]
    d = np.c_[q, np.ones(len(q))] @ R0[i]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def to_picture(X, i):
    Y = (X - C[i]) @ R0[i].T
    a = Y[:, :2] / np.maximum(Y[:, 2:], 1)
    return a * (1 + 0.0102 * (a**2).sum(1))[:, None] * FOCAL + MIDDLE, Y[:, 2]


def load(i):
    f = np.load(f"photos/pf{track}/{ids[i]}.npz")
    d = f["des"].astype(np.float32) / 255
    return f["xy"].astype(float), d / np.linalg.norm(d, axis=1, keepdims=True), f["size"].astype(float)


def points_on_model(part):
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    z = np.load(f"photos/{track}_full.npz")
    R = RayMeshIntersector(trimesh.Trimesh(z["v"].astype(float), z["f"], process=False))
    out = {}
    for i in part:
        xy, _, _ = load(i)
        d = line_of_sight(xy, i)
        loc, k, _ = R.intersects_location(np.tile(C[i], (len(d), 1)), d, multiple_hits=False)
        X = np.full((len(d), 3), np.nan)
        X[k] = loc
        X[np.linalg.norm(X - C[i], axis=1) > 2600] = np.nan
        out[i] = X
    return out


def match_pairs(part):
    global model_points
    F = {}
    res = []

    def get(i):
        if i not in F:
            x, d, s = load(i)
            F[i] = (x, d, s, cKDTree(x), model_points[i])
        return F[i]

    for q, i, j in part:
        a, b = get(i), get(j)
        best = []
        for u, v, jj in ((a, b, j), (b, a, i)):
            ok = np.where(np.isfinite(u[4][:, 0]))[0]
            p, z = to_picture(u[4][ok], jj)
            g = (z > 50) & (p[:, 0] > 0) & (p[:, 0] < 3024) & (p[:, 1] > 0) & (p[:, 1] < 4032)
            ok, p = ok[g], p[g]
            o = -np.ones(len(u[0]), int)
            sc = np.zeros(len(u[0]))
            if len(ok):
                d, k = v[3].query(p, k=6, distance_upper_bound=16.0)
                m = k < len(v[0])
                kk = np.where(m, k, 0)
                s = np.einsum("nd,nkd->nk", u[1][ok], v[1][kk])
                s[~m] = -1
                w = s.argmax(1)
                top = s[range(len(w)), w]
                s[range(len(w)), w] = -1
                far = s.max(1)
                r = v[2][kk[range(len(w)), w]] / u[2][ok]
                good = (top > 0.80) & (1 - top < 0.8 * (1 - far)) & (np.abs(np.log(r)) < 0.6)
                o[ok[good]] = kk[range(len(w)), w][good]
                sc[ok[good]] = top[good]
            best.append(o)
        k = np.where(best[0] >= 0)[0]
        k = k[best[1][best[0][k]] == k]
        res.append((q, k.astype(np.int32), best[0][k].astype(np.int32)))
        if len(F) > 40:
            F.pop(next(iter(F)))
    return res


def share_points(x):
    global model_points
    model_points = x


if __name__ == "__main__":
    t0 = time.time()
    view = R0[:, 2]
    mid = np.array([-95.0, 200, -35])
    tgt = C + view * np.clip(((mid - C) * view).sum(1), 150, 1500)[:, None]
    pairs = set()
    for i in range(n):
        ang = np.degrees(np.arccos(np.clip(view @ view[i], -1, 1)))
        d = np.linalg.norm(tgt - tgt[i], axis=1)
        ra = np.abs(np.log(np.linalg.norm(C - tgt, axis=1) / np.linalg.norm(C[i] - tgt[i])))
        cost = ang + d / 12 + 25 * ra
        cost[i] = 1e9
        for j in np.argsort(cost)[:26]:
            if ang[j] < 50:
                pairs.add((min(i, int(j)), max(i, int(j))))
    pairs = sorted(pairs)
    with Pool(8) as p:
        X = {}
        [X.update(o) for o in p.map(points_on_model, [list(range(k, n, 8)) for k in range(8)])]
    print(
        track,
        "details placed on the model: %.0f%%, %.0f s"
        % (100 * np.mean([np.isfinite(x[:, 0]).mean() for x in X.values()]), time.time() - t0),
        flush=True,
    )
    L = [(q, i, j) for q, (i, j) in enumerate(pairs)]
    ch = [L[k : k + 25] for k in range(0, len(L), 25)]
    with Pool(8, initializer=share_points, initargs=(X,)) as p:
        R = [r for c in p.imap_unordered(match_pairs, ch) for r in c]
    np.savez(
        f"photos/pmatch_{track}.npz",
        ids=np.array(ids),
        pairs=np.array(pairs),
        q=np.concatenate([np.full(len(k), q, np.int32) for q, k, l in R]),
        a=np.concatenate([k for q, k, l in R]),
        b=np.concatenate([l for q, k, l in R]),
    )
    print(track, len(pairs), "pairs,", sum(len(k) for q, k, l in R), "matches, %.0f s" % (time.time() - t0))
