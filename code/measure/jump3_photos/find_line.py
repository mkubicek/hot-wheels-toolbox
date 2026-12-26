"""Finds a straight edge of the plastic near a guessed line. Imported by behind_joint_lines.py.

Every photo votes with the places of its colour steps, then the line is fitted with fixed cameras. The side walls of
jump 3 were found with the same function from guesses typed by hand; the result is typed in shape_model.py.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter

from jump3_photos.line_profiles import line_profiles


def directions(P0, P1):
    t = np.array(P1, float) - P0
    t /= np.linalg.norm(t)
    k = int(np.argmax(abs(t)))
    if k == 1:
        e1 = np.array([1.0, 0, 0])
        e2 = np.array([0, 0, 1.0])
    elif k == 0:
        e1 = np.array([0, 0, 1.0])
        e2 = np.array([0, 1.0, 0])  # line along d: plane is (n,h)
    else:
        e1 = np.array([1.0, 0, 0])
        e2 = np.array([0, 1.0, 0])  # line along n: plane is (d,h)
    e1 = e1 - (e1 @ t) * t
    e1 /= np.linalg.norm(e1)
    e2 = e2 - (e2 @ t) * t - (e2 @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return t, e1, e2


def best_votes(v, n=8, sep=0.5):
    M = gaussian_filter(v["M"], 0.8)
    u = v["u"]
    k = int(sep / (u[1] - u[0]))
    mx = M == maximum_filter(M, 2 * k + 1)
    iy, ix = np.where(mx)
    o = np.argsort(-M[iy, ix])[:n]
    return [(u[ix[i]], u[iy[i]], M[iy[i], ix[i]]) for i in o]


PIECES = 5


def colour_steps(R, Win, rel=0.22, mn=2.0):
    """list of (photo, bin, unit offset vector a(3), X of the bin, offset, strength, res)"""
    o = []
    for r in R:
        NP, NO = r["pf"].shape[:2]
        oo = np.linspace(-Win, Win, NO)
        st = oo[1] - oo[0]
        ix = np.array_split(np.arange(NP), PIECES)
        for b, k in enumerate(ix):
            k = k[r["ok"][k]]
            if len(k) < 3:
                continue
            sg = max(0.8 / r["res"], 1.5 * st) / st
            g = gaussian_filter1d(r["pf"][k].astype(np.float32).mean(0), sg, axis=0, order=1)
            d = np.sqrt((g**2).sum(1)) * sg * 2.5
            lim = 6
            j = np.where((d[1:-1] >= d[:-2]) & (d[1:-1] > d[2:]))[0] + 1
            j = j[(j > lim) & (j < NO - lim)]
            j = j[d[j] > max(rel * d.max(), mn)]
            fr = (k.mean() + 0.5) / NP
            for q in j:
                y0, y1, y2 = d[q - 1 : q + 2]
                o.append(
                    (
                        r["id"],
                        b,
                        r["a"][k].mean(0),
                        fr,
                        oo[q] + st * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9),
                        d[q],
                        r["res"],
                        r["dir"][k].mean(0),
                    )
                )
    return o


def fit_line(
    tag,
    L,
    P0,
    P1,
    half=3.0,
    Win=4.5,
    hide=4.0,
    pool=None,
    minres=2.4,
    sel=None,
    sig=0.15,
    tol=0.45,
    top=3,
    step=0.1,
    its=30,
):
    P0, P1 = np.array(P0, float), np.array(P1, float)
    t, e1, e2 = directions(P0, P1)
    R = line_profiles(
        tag, L, P0, P1, e1 + 0.01 * e2, NP=40, Win=Win, NO=int(2 * Win / 0.05) + 1, minres=minres, hide=hide, pool=pool
    )
    if sel:
        R = [r for r in R if sel(r)]
    C = colour_steps(R, Win)
    if len(set(c[0] for c in C)) < 4:
        return None
    ids = sorted(set(c[0] for c in C))
    dr = {r["id"]: r["dir"].mean(0) for r in R}
    ang = {i: np.degrees(np.arctan2(dr[i] @ e2, dr[i] @ e1)) for i in ids}
    w = {i: 1 / sum(np.exp(-0.5 * (((ang[j] - ang[i] + 90) % 180 - 90) / 10) ** 2) for j in ids) for i in ids}
    A = np.array([[c[2] @ e1, c[2] @ e2] for c in C])
    y = np.array([c[4] for c in C])
    fr = np.array([c[3] for c in C])
    ph = np.array([ids.index(c[0]) for c in C])
    ww = np.array([w[c[0]] for c in C])
    bn = np.array([c[1] for c in C])
    u = np.arange(-half, half + 1e-6, step)
    U, V = np.meshgrid(u, u)
    M = np.zeros_like(U)
    key = ph * PIECES + bn
    for k in np.unique(key):
        s = key == k
        o = (A[s, 0][:, None, None] * U + A[s, 1][:, None, None] * V) - y[s][:, None, None]
        M += np.exp(-0.5 * (o / sig) ** 2).max(0) * ww[s][0]
    M /= sum(w.values()) * PIECES
    pk = best_votes(dict(M=M, u=u), top, 0.5)
    out = []
    for a, b, m in pk:
        x = np.array([a, b, a, b], float)  # shift at both ends
        for it in range(its):
            G_ = np.c_[A * (1 - fr)[:, None], A * fr[:, None]]
            e = y - G_ @ x
            best = {}
            for i, k in enumerate(key):
                if k not in best or abs(e[i]) < abs(e[best[k]]):
                    best[k] = i
            i = np.array(list(best.values()))
            W = ww[i] / (1 + (e[i] / (0.25 if it > 8 else 0.5)) ** 2) ** 2
            H = (G_[i] * W[:, None]).T @ G_[i] + 1e-4 * np.eye(4)
            x = np.linalg.solve(H, (G_[i] * W[:, None]).T @ y[i])
        e = y[i] - G_[i] @ x
        g = abs(e) < tol
        q0 = P0 + x[0] * e1 + x[1] * e2
        q1 = P1 + x[2] * e1 + x[3] * e2
        ps = set(ph[i][g])
        sp = np.sort([ang[ids[p]] % 180 for p in ps])
        # error: photos taken out in ten groups
        out.append(
            dict(
                P0=q0,
                P1=q1,
                m=m,
                shift=(a, b),
                n=len(ps),
                N=len(ids),
                res=float(np.median(abs(e[g]))) if g.any() else np.nan,
                frac=g.mean(),
                span=float(sp.max() - sp.min()) if len(sp) else 0,
                ids=[ids[p] for p in ps],
            )
        )
    return out, dict(M=M, u=u, P=R, C=(P0 + P1) / 2, e1=e1, e2=e2), e1, e2
