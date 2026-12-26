"""Whole movement of the photos since the first calibration, and the equations of the fit. For refine_cameras.py."""

import numpy as np
from scipy.spatial.transform import Rotation as Ro

import jump3_photos.edges as S2
from jump3_photos.adjustment import PER_PHOTO, PIECES
from jump3_photos.moved_cameras import CENTRE

NAMES = S2.NAMES
N_EDGES = len(NAMES)
PART = np.where(S2.BLUE, 0, 1)


def whole_movement(L0, L1):
    """whole movement of every photo since the first calibration"""
    d = {p["id"]: p for p in L0}
    o = {}
    for p in L1:
        a, b = d[p["id"]]["M"], p["M"]
        R = a[:, :3].T @ b[:, :3]
        t = a[:, :3].T @ (b[:, 3] - a[:, 3]) - CENTRE + R @ CENTRE
        o[p["id"]] = np.r_[t, Ro.from_matrix(R).as_rotvec(), np.log(p["f"] / d[p["id"]]["f"])]
    return o


def equations(P, O, use, ph0, off, isB, nph):
    ok = np.isfinite(O) & (use[P.sg] & P.ok)[:, None]
    i, b = np.where(ok)
    A = P.a[i, b]
    X = P.X[i, b] - CENTRE
    f = P.fr[b]
    ph = P.ph[i] + ph0
    sg = P.sg[i]
    sd = np.sqrt((0.15 / P.res[i]) ** 2 + 0.08**2) * np.sqrt(PIECES / 2.0)
    cx = np.cross(X, A)
    V = [A, cx, P.af[i, b][:, None], A * (1 - f)[:, None], A * f[:, None]]
    C = [PER_PHOTO * ph[:, None] + np.arange(PER_PHOTO), off + 6 * sg[:, None] + np.arange(6)]
    V += [A * isB, cx * isB]
    C += [off + 6 * N_EDGES + 6 * PART[sg][:, None] + np.arange(6)]
    return i, b, O[i, b], sd, np.hstack(V), np.hstack(C)
