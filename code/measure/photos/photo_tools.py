# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4", "trimesh>=4.4"]
# ///
"""Tools for all measurements in the photos: list of photos, projection, 3D model, and flat views of a patch of road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

Most scripts import it. Started by itself it draws the same patch of road of both tracks from above, at one scale:

    JFD12_PRIVATE=<folder> uv run code/measure/photos/photo_tools.py <name> <x0> <x1> <z0> <z1> <y above> <px per mm>

Input   photos_A/, photos_B/ with shots.json (private), work/photos/<track>_poses.json, <track>_guide.npz
        CAL_A, CAL_B (environment variables): a file with calibrated cameras, photos/cal_A.json for example. Without
        them the camera positions of the model builder are used.
Output  work/photos/ortho_<name>.png
Time    about 5 seconds per picture

Main functions: shots(track) lists the usable photos, project() and proj() give the pixel of a point in mm (proj with
the focus and lens shift of the photo), mesh(track) the model with closed holes, patch() composes a flat view, every
place from the photo that shows it best.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, photo_folder

go_to_work_folder()


os.environ.setdefault("OMP_NUM_THREADS", "4")
from trimesh.ray.ray_pyembree import RayMeshIntersector

cv2.setNumThreads(4)
# lens of the phone: factor on the nominal focal length, and barrel distortion
FO, K1 = 1.0192, 0.0102


def shots(t):
    d = json.load(open(photo_folder(t) + "shots.json"))["shots"]
    cf = os.environ.get("CAL_" + t)
    if cf:
        cal = json.load(open(cf))
        return [
            dict(
                id=s["id"],
                file=photo_folder(t) + s["file"],
                T=np.array(cal[s["id"]]["T"]),
                cal=cal[s["id"]],
                sharp=s["sharp"],
                w=3024,
                h=4032,
            )
            for s in d
            if s["use"] and s["id"] in cal
        ]
    pf = os.environ.get("POSES", "photos/%s_poses.json") % t
    po = json.load(open(pf)) if os.path.exists(pf) else {}
    return [
        dict(
            id=s["id"],
            file=photo_folder(t) + s["file"],
            T=np.array(po.get(s["id"], s["G"])),
            sharp=s["sharp"],
            w=3024,
            h=4032,
        )
        for s in d
        if s["use"] and (s["id"] in po or (not po and s["G"] is not None)) and s["up"][1] > s["up"][0]
    ]


def project(T, X, w=3024, h=4032):
    q = X @ T[:, :3].T + T[:, 3]
    z = q[:, 2]
    a, b = q[:, 0] / np.maximum(z, 1), q[:, 1] / np.maximum(z, 1)
    f = 26 / 43.2666 * np.hypot(w, h) * FO
    r = 1 + K1 * (a * a + b * b)
    return np.c_[a * r * f + w / 2, b * r * f + h / 2], z


def proj(ph, X):
    """like project, with the photo's own focus and lens shift where known"""
    c = ph.get("cal")
    if c is None:
        return project(ph["T"], X)
    T = ph["T"]
    q = X @ T[:, :3].T + T[:, 3]
    z = q[:, 2]
    a = q[:, :2] / np.maximum(z, 1)[:, None]
    r = (a**2).sum(1)
    f = 26 / 43.2666 * 5040 * FO * np.exp(c["g"])
    return a * (1 + c["k"][0] * r + c["k"][1] * r * r)[:, None] * f + np.array([1512.0, 2016.0]) + np.array(c["s"]), z


def mesh(tag="A"):
    z = np.load(f"photos/{tag}_guide.npz")
    return trimesh.Trimesh(z["v"], z["f"], process=False)


_cache = {}


def photo(s):
    if s["file"] not in _cache:
        if len(_cache) > 14:
            _cache.pop(next(iter(_cache)))
        from PIL import Image, ImageOps

        _cache[s["file"]] = np.asarray(ImageOps.exif_transpose(Image.open(s["file"])).convert("RGB"))[..., ::-1].copy()
    return _cache[s["file"]]


def patch(t, X, N, R, step, limit=8, only=None):
    """X,N: grid of points/normals (H,W,3). Best photos for it, and the composed picture"""
    H, W = X.shape[:2]
    Xs, Ns = X[::step, ::step], N[::step, ::step]
    ok = np.isfinite(Xs[..., 1])
    p, n = Xs[ok], Ns[ok]
    score = []
    L = [s for s in shots(t) if only is None or s["id"] in only]
    for s in L:
        T = s["T"]
        C = -T[:, :3].T @ T[:, 3]
        uv, z = project(T, p)
        d = C - p
        r = np.linalg.norm(d, axis=1)
        d /= r[:, None]
        c = np.abs((d * n).sum(1))
        ins = (z > 60) & (uv[:, 0] > 25) & (uv[:, 0] < 2999) & (uv[:, 1] > 25) & (uv[:, 1] < 4007) & (c > 0.3)
        v = np.zeros(len(p))
        if ins.sum() > 20:
            i = np.where(ins)[0]
            loc, ray, _ = R.intersects_location(p[i] + 3 * d[i], d[i], multiple_hits=False)
            hid = np.zeros(len(i), bool)
            hid[ray] = True
            v[i] = np.where(hid, 0, 1 / r[i] * c[i] ** 0.5 * min(1, s["sharp"] / 0.18))
        score.append(v)
    S = np.array(score)
    use = []
    best = np.zeros(S.shape[1])
    while len(use) < limit:
        g = np.maximum(S, best).sum(1) - best.sum()
        g[use] = 0
        j = int(g.argmax())
        if g[j] < 0.012 * max(S.max(0).sum(), 1e-9):
            break
        use.append(j)
        best = np.maximum(best, S[j])
    out = np.zeros((H, W, 3), np.float32)
    ws = np.zeros((H, W), np.float32)
    fin = np.isfinite(X[..., 1])
    flat = X[fin]
    order = []
    if not use:
        return out.astype(np.uint8), [], 0.0
    maps = np.zeros((len(use),) + ok.shape, np.float32)
    for a, j in enumerate(use):
        maps[a][ok] = S[j]
    pref = np.array([cv2.GaussianBlur(m, (0, 0), 5) * (m > 0) for m in maps])
    win = pref.argmax(0)
    win[pref.max(0) <= 0] = -1
    for a, j in enumerate(use):
        w = cv2.GaussianBlur((win == a).astype(np.float32), (0, 0), 1.2) * (maps[a] > 0)
        w = cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR)
        if w.max() <= 0:
            continue
        uv, _ = project(L[j]["T"], flat)
        m = np.zeros((H, W, 2), np.float32)
        m[fin] = uv
        im = photo(L[j])
        im = im if im.shape[1] == 3024 else cv2.resize(im, (3024, 4032))
        g = cv2.remap(im, m[..., 0], m[..., 1], cv2.INTER_CUBIC).astype(np.float32)
        out += g * w[..., None]
        ws += w
        order.append((L[j]["id"], round(float((win == a).mean() * 100))))
    return (
        (out / np.maximum(ws, 1e-3)[..., None]).clip(0, 255).astype(np.uint8) * (ws > 0.02)[..., None],
        order,
        float((win >= 0).sum() / max(ok.sum(), 1)),
    )


if __name__ == "__main__":
    name = sys.argv[1]
    x0, x1, z0, z1, ytop, k = map(float, sys.argv[2:8])
    tr = sys.argv[8] if len(sys.argv) > 8 else "AB"
    M = mesh()
    R = RayMeshIntersector(M)
    W, H = int((x1 - x0) * k), int((z1 - z0) * k)
    s = 2 if k >= 3 else 1
    gx, gz = np.meshgrid(x0 + (np.arange(0, W, s) + 0.5) / k, z0 + (np.arange(0, H, s) + 0.5) / k)
    o = np.c_[gx.ravel(), np.full(gx.size, ytop), gz.ravel()]
    loc, ray, tri = R.intersects_location(o, np.tile([0, -1.0, 0], (len(o), 1)), multiple_hits=False)
    y = np.full(len(o), np.nan, np.float32)
    n = np.zeros((len(o), 3), np.float32)
    hit = loc[:, 1] > ytop - 150
    y[ray[hit]] = loc[hit, 1]
    n[ray[hit]] = M.face_normals[tri[hit]]
    y = y.reshape(gx.shape)
    n = n.reshape(gx.shape + (3,))
    miss = np.isnan(y)
    y = cv2.resize(np.nan_to_num(y, nan=0), (W, H), interpolation=cv2.INTER_LINEAR)
    y[cv2.resize(miss.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0] = np.nan
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_NEAREST)
    gx, gz = np.meshgrid(x0 + (np.arange(W) + 0.5) / k, z0 + (np.arange(H) + 0.5) / k)
    X = np.dstack([gx, y, gz]).astype(np.float32)
    ims = []
    for t in tr:
        im, order, share = patch(t, X, n, R, max(1, int(round(k))))
        cv2.putText(im, t, (14, 52), 0, 1.6, (255, 255, 255), 3)
        ims.append(im)
        print(t, "photos used (share %)", order, "covered %.0f%%" % (100 * share))
    cv2.imwrite(
        f"photos/ortho_{name}.png", np.hstack([np.hstack([i, np.zeros((H, 8, 3), np.uint8) + 255]) for i in ims])
    )
