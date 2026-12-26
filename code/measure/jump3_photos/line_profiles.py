"""Colour profiles across any line in space, from all photos with adjusted cameras. Imported by lip_outlines.py and
find_line.py.

Offsets are in mm at the depth of the line.
"""

from multiprocessing import Pool

import cv2
import numpy as np

from jump3_photos.jump_frame import mesh_with_rays, to_pixels, visible
from photos.photo_tools import photo


def pixels_per_mm(p, X):
    e = 0.5
    return np.stack(
        [(to_pixels(p, X + e * np.eye(3)[k])[0] - to_pixels(p, X - e * np.eye(3)[k])[0]) / (2 * e) for k in range(3)],
        -1,
    )


def profile_in_photo(a):
    p, P0, P1, w, NP, Win, NO, minres, hide = a
    fr = (np.arange(NP) + 0.5) / NP
    X = P0 + fr[:, None] * (P1 - P0)
    uv, z = to_pixels(p, X)
    if z.min() < 50:
        return None
    res = p["f"] / z
    mrg = Win * res.max() * 0.6
    ins = (uv.min(1) > mrg) & (uv[:, 0] < 3024 - mrg) & (uv[:, 1] < 4032 - mrg)
    if res.mean() < minres or ins.mean() < 0.3:
        return None
    ok = ins & (visible(p["tag"], p, X, lift=hide) if hide is not None else True)
    if ok.mean() < 0.25:
        return None
    J = pixels_per_mm(p, X)
    t = J @ (P1 - P0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    m = np.c_[-t[:, 1], t[:, 0]]
    sg = np.sign(((J @ w) * m).sum(1))
    m *= sg[:, None]
    r = res.mean()
    o = np.linspace(-Win, Win, NO) * r
    U = uv[:, None] + o[None, :, None] * m[:, None] - 0.5
    q = 2 * Win * r / (NO - 1)
    x0, y0 = np.maximum(np.floor(U[ok].reshape(-1, 2).min(0)).astype(int) - 6, 0)
    x1, y1 = np.minimum(np.ceil(U[ok].reshape(-1, 2).max(0)).astype(int) + 7, [3024, 4032])
    g = photo(p)[y0:y1, x0:x1]
    if min(g.shape[:2]) < 8:
        return None
    if q > 1.05:
        g = cv2.GaussianBlur(g, (0, 0), 0.42 * q)
    pf = cv2.remap(
        g,
        (U[..., 0] - x0).astype(np.float32),
        (U[..., 1] - y0).astype(np.float32),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    d = p["C"] - X
    d /= np.linalg.norm(d, axis=1)[:, None]
    return dict(
        id=p["id"], pf=pf, ok=ok, res=r, dir=d, uv=uv, m=m, a=np.einsum("ni,nij->nj", m, J) / r
    )  # a: offset per mm of movement (d,h,n)


def line_profiles(tag, L, P0, P1, w, NP=48, Win=4.0, NO=241, minres=2.4, hide=4.0, pool=None):
    mesh_with_rays(tag)
    A = [(p, np.array(P0, float), np.array(P1, float), np.array(w, float), NP, Win, NO, minres, hide) for p in L]
    if pool is None:
        with Pool(4) as P:
            R = P.map(profile_in_photo, A, chunksize=2)
    else:
        R = pool.map(profile_in_photo, A, chunksize=2)
    return [r for r in R if r]
