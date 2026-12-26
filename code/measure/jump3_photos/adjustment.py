"""The adjustment: seven numbers for every photo (movement, turn, focal length) and the end points of all edges, fitted
together. Imported by the scripts that run it.

Profiles finds the edges in the colour profiles, first_shift() moves every photo roughly into place, find_edges() picks
the edge near the forecast, solve() fits, forecast() says where the edges should be.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix

CENTRE = np.array([30.0, 250.0, 0.0])
PIECES = 6
PER_PHOTO = 7


class Profiles:
    def __init__(s, z, types, rng, side, rngn=None):
        """z: dict of arrays from extract; types[k] 'edge'|'groove'; rng[k]=(lo,hi) allowed viewing angle in the d-h
        plane; side[k]: edge nearest to the road ('first') or strongest near prediction ('near')
        """
        s.ph = z["ph"]
        s.sg = z["sg"]
        s.res = z["res"]
        s.dir = z["dir"]
        s.ids = z["ids"]
        s.Win = float(z["Win"])
        s.E = z["E"]
        NO = z["pf"].shape[2]
        s.o = np.linspace(-s.Win, s.Win, NO)
        st = s.o[1] - s.o[0]
        s.types = types
        s.side = side
        pf = z["pf"].astype(np.float32)
        n, NP, _, _ = pf.shape
        b = pf.reshape(n, PIECES, NP // PIECES, NO, 3).mean(2)
        s.D = np.zeros((n, PIECES, NO), np.float32)
        for i in range(n):
            if types[s.sg[i]] == "groove":
                sig = max(1.0 / s.res[i], 0.18) / st
                l = b[i] @ np.array([0.25, 0.6, 0.15], np.float32)
                s.D[i] = np.maximum(gaussian_filter1d(l, sig, axis=1, order=2) * sig**2 * 2.5, 0)
            else:
                sig = max(0.75 / s.res[i], 1.5 * st) / st
                g = gaussian_filter1d(b[i], sig, axis=1, order=1)
                s.D[i] = np.sqrt((g**2).sum(2)) * sig * 1.0
        fr = (np.arange(NP) + 0.5) / NP
        s.fr = fr.reshape(PIECES, -1).mean(1)
        m, J = z["m"], z["J"]
        s.a = (np.einsum("npi,npij->npj", m, J) / s.res[:, None, None]).reshape(n, PIECES, -1, 3).mean(2)
        uv = z["uv"] - np.array([1512.0, 2016.0])
        s.af = ((uv * m).sum(2) / s.res[:, None]).reshape(n, PIECES, -1).mean(2)
        P0, P1 = s.E[s.sg, 0], s.E[s.sg, 1]
        s.X = P0[:, None] + s.fr[None, :, None] * (P1 - P0)[:, None]
        s.phi = np.degrees(np.arctan2(s.dir[:, 1], s.dir[:, 0]))
        s.ok = np.array([rng[k][0] <= p <= rng[k][1] for k, p in zip(s.sg, s.phi)]) if len(s.sg) else np.zeros(0, bool)
        if rngn is not None and len(s.sg):
            psi = np.degrees(np.arctan2(s.dir[:, 1], s.dir[:, 2]))
            s.ok &= np.array([rngn[k][0] <= p <= rngn[k][1] for k, p in zip(s.sg, psi)])


def first_shift(P, use, lim=2.4, step=0.1):
    n = len(P.ids)
    q = np.zeros((n, 3))
    sc = np.zeros(n)
    g = np.arange(-lim, lim + 1e-9, step)
    for i in range(n):
        k = np.where((P.ph == i) & P.ok & use[P.sg])[0]
        if len(k) < 3:
            continue
        v = P.dir[k].mean(0)
        v /= np.linalg.norm(v)
        e1 = np.cross(v, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(e1, v)
        D = P.D[k]
        D = np.minimum(D / np.maximum(np.percentile(D, 97, axis=(1, 2)), 2.0)[:, None, None], 1.0)
        A = P.a[k]
        c1 = A @ e1
        c2 = A @ e2
        st = P.o[1] - P.o[0]
        S = np.zeros((len(g), len(g)))
        for a, u in enumerate(g):
            for b, w in enumerate(g):
                j = np.clip(np.round((c1 * u + c2 * w + P.Win) / st).astype(int), 0, len(P.o) - 1)
                S[a, b] = np.take_along_axis(D, j[..., None], 2)[..., 0].mean(1).sum()
        S -= 0.004 * len(k) * (g[:, None] ** 2 + g[None] ** 2)
        a, b = np.unravel_index(S.argmax(), S.shape)
        q[i] = g[a] * e1 + g[b] * e2
        sc[i] = S.max() / len(k)
    return q, sc


def find_edges(P, pred, win, rel=0.35, mn=2.5):
    n = len(P.ph)
    O = np.full((n, PIECES), np.nan)
    H = np.zeros((n, PIECES))
    o = P.o
    st = o[1] - o[0]
    for i in np.where(P.ok)[0]:
        gr = P.types[P.sg[i]] == "groove"
        fi = P.side[P.sg[i]] == "first"
        for b in range(PIECES):
            d = P.D[i, b]
            c = pred[i, b]
            lo = max(np.searchsorted(o, c - win), 1)
            hi = min(np.searchsorted(o, c + win), len(o) - 1)
            if hi - lo < 3:
                continue
            w = d[lo:hi]
            pk = np.where((w >= d[lo - 1 : hi - 1]) & (w > d[lo + 1 : hi + 1]))[0]
            if not len(pk):
                continue
            pk = pk[w[pk] > max(rel * w.max(), mn * (0.35 if gr else 1.0))]
            if not len(pk):
                continue
            j = (pk[0] if fi else pk[np.argmin(np.abs(o[lo + pk] - c))]) + lo
            y0, y1, y2 = d[j - 1 : j + 2]
            O[i, b] = o[j] + st * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9)
            H[i, b] = d[j]
    return O, H


def solve(
    P,
    O,
    use,
    pose,
    dE,
    sdl=1.5,
    sdd=3.0,
    sdr=0.006,
    sdf=0.003,
    sdE=4.0,
    floor=0.08,
    its=12,
    cut=3.0,
    fixE=None,
    close=None,
    tot=None,
):
    nph, ns = len(P.ids), len(use)
    N = PER_PHOTO * nph + 6 * ns
    ok = np.isfinite(O) & (use[P.sg] & P.ok)[:, None]
    i, b = np.where(ok)
    A = P.a[i, b]
    X = P.X[i, b] - CENTRE
    f = P.fr[b]
    ph, sg = P.ph[i], P.sg[i]
    y = O[i, b]
    sd = np.sqrt((0.15 / P.res[i]) ** 2 + floor**2) * np.sqrt(PIECES / 2.0)
    M = len(y)
    nc = PER_PHOTO + 6
    rows = np.repeat(np.arange(M), nc)
    cols = np.c_[
        PER_PHOTO * ph[:, None] + np.arange(PER_PHOTO), PER_PHOTO * nph + 6 * sg[:, None] + np.arange(6)
    ].ravel()
    V = np.c_[A, np.cross(X, A), P.af[i, b], A * (1 - f)[:, None], A * f[:, None]]
    Js = csr_matrix((V.ravel(), (rows, cols)), shape=(M, N))
    x = np.r_[pose.ravel(), dE.ravel()]
    Pm = np.zeros((N, N))
    g0 = np.zeros(N)
    for k in range(nph):
        q = P.dir[P.ph == k]
        v = q.mean(0) / np.linalg.norm(q.mean(0)) if len(q) else np.array([0, 1.0, 0])
        c = close is not None and close[k]
        a = PER_PHOTO * k
        Pm[a : a + 3, a : a + 3] = np.eye(3) / sdl**2 + np.outer(v, v) * (1 / sdd**2 - 1 / sdl**2)
        Pm[a + 3 : a + 6, a + 3 : a + 6] = np.eye(3) / (sdr * (4 if c else 1)) ** 2
        Pm[a + 6, a + 6] = 1 / (sdf * (5 if c else 1)) ** 2
        if c:
            Pm[a : a + 3, a : a + 3] /= 9.0
        if tot is not None:
            g0[a : a + PER_PHOTO] = (
                -Pm[a : a + PER_PHOTO, a : a + PER_PHOTO] @ tot[k]
            )  # the movement is held to the photo's first place, not to the last round
    j = np.arange(PER_PHOTO * nph, N)
    Pm[j, j] = 1 / sdE**2
    if fixE is not None:
        jj = (PER_PHOTO * nph + 6 * np.where(fixE)[0][:, None] + np.arange(6)).ravel()
        Pm[jj, jj] = 1e10
    for it in range(its):
        e = y - Js @ x
        w = 1 / (1 + (e / (cut * sd)) ** 2) ** 2 / sd**2
        H = (Js.T @ Js.multiply(w[:, None])).toarray() + Pm
        x = np.linalg.solve(H, Js.T @ (w * y) + g0)
    e = y - Js @ x
    Hi = np.linalg.inv(H)
    full = np.full(O.shape, np.nan)
    full[i, b] = e
    return x[: PER_PHOTO * nph].reshape(nph, PER_PHOTO), x[PER_PHOTO * nph :].reshape(ns, 2, 3), full, Hi


def forecast(P, pose, dE):
    t, r, f = pose[P.ph, :3], pose[P.ph, 3:6], pose[P.ph, 6]
    X = P.X - CENTRE
    g = P.fr[None, :, None]
    d = dE[P.sg, 0][:, None] * (1 - g) + dE[P.sg, 1][:, None] * g + t[:, None] + np.cross(r[:, None], X)
    return (P.a * d).sum(2) + P.af * f[:, None]
