"""Cuts colour profiles across every edge in every photo. Imported by adjust_rounds.py, part_shift.py and
refine_cameras.py.

Output  work/jump3_photos/pf_<run>.npz: the profiles, their places in the photo, and how a movement of the edge in mm
        moves it in the picture
"""

from multiprocessing import Pool

import cv2
import numpy as np

from jump3_photos.edges_first import ACROSS, NAMES
from jump3_photos.jump_frame import mesh_with_rays, to_pixels, visible
from photos.photo_tools import photo

ALONG, ACROSS_STEPS = 24, 161


def pixels_per_mm(p, X):
    e = 0.5
    return np.stack(
        [(to_pixels(p, X + e * np.eye(3)[k])[0] - to_pixels(p, X - e * np.eye(3)[k])[0]) / (2 * e) for k in range(3)],
        -1,
    )  # (...,2,3)


def profiles_in_photo(a):
    p, E, Win, minres = a
    im = None
    out = []
    for s in range(len(NAMES)):
        P0, P1 = E[s]
        fr = (np.arange(ALONG) + 0.5) / ALONG
        X = P0 + fr[:, None] * (P1 - P0)
        uv, z = to_pixels(p, X)
        if z.min() < 60:
            continue
        res = p["f"] / z.mean()
        mrg = Win * res * 0.6
        if res < minres or uv.min() < mrg or uv[:, 0].max() > 3024 - mrg or uv[:, 1].max() > 4032 - mrg:
            continue
        d = p["C"] - X.mean(0)
        r = np.linalg.norm(d)
        d /= r
        if d[1] < 0.06:
            continue  # floor seen from below or too flat
        if visible(p["tag"], p, X[::3], lift=5.0).mean() < 0.6:
            continue
        if im is None:
            im = photo(p)
        J = pixels_per_mm(p, X)
        t = J @ (P1 - P0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        m = np.c_[-t[:, 1], t[:, 0]]
        w = J @ ACROSS[s]
        sg = np.sign((w * m).sum(1))
        m *= sg[:, None]
        slope = (w * m).sum(1)
        if np.median(np.abs(slope)) / res < 0.12:
            continue  # edge and its normal both along the line of sight
        o = np.linspace(-Win, Win, ACROSS_STEPS) * res
        U = uv[:, None] + o[None, :, None] * m[:, None] - 0.5
        q = 2 * Win * res / (ACROSS_STEPS - 1)
        x0, y0 = np.maximum(np.floor(U.reshape(-1, 2).min(0)).astype(int) - 6, 0)
        x1, y1 = np.minimum(np.ceil(U.reshape(-1, 2).max(0)).astype(int) + 7, [3024, 4032])
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        g = im[y0:y1, x0:x1]
        if q > 1.05:
            g = cv2.GaussianBlur(g, (0, 0), 0.42 * q)
        pf = cv2.remap(
            g,
            (U[..., 0] - x0).astype(np.float32),
            (U[..., 1] - y0).astype(np.float32),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out.append((s, pf, uv, m, J, res, d, r))
    return p["id"], out


def cut_profiles(tag, L, E, Win, fn, minres=2.4):
    mesh_with_rays(tag)
    with Pool(4) as P:
        R = P.map(profiles_in_photo, [(p, E[tag] if isinstance(E, dict) else E, Win, minres) for p in L], chunksize=2)
    ph, sg, pf, uv, m, J, res, di, r = [], [], [], [], [], [], [], [], []
    ids = [p["id"] for p in L]
    for i, o in R:
        for q in o:
            ph.append(ids.index(i))
            sg.append(q[0])
            pf.append(q[1])
            uv.append(q[2])
            m.append(q[3])
            J.append(q[4])
            res.append(q[5])
            di.append(q[6])
            r.append(q[7])
    np.savez(
        fn,
        ph=np.array(ph),
        sg=np.array(sg),
        pf=np.array(pf),
        uv=np.array(uv),
        m=np.array(m),
        J=np.array(J),
        res=np.array(res),
        dir=np.array(di),
        r=np.array(r),
        ids=np.array(ids),
        E=E,
        Win=Win,
    )
    print(tag, "photos", len(set(ph)), "profiles", len(ph))
