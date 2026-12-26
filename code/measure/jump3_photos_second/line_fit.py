"""Fits all lines of both tracks together, with a small correction for every photo. Imported by ramp_and_road.py.

Both tracks come from the same mould, so the thickness of the plates at the two edges is the same for A and B.
"""

import pickle
from collections import Counter

import numpy as np

MIDDLE = np.array([40.0, 245.0, 0.0])


def brightness_steps(g, o, rel=0.22, mn=1.2):
    k = np.where((g[1:-1] >= g[:-2]) & (g[1:-1] > g[2:]))[0] + 1
    k = k[g[k] > max(rel * g.max(), mn)]
    if not len(k):
        return np.zeros(0), np.zeros(0)
    y0, y1, y2 = g[k - 1], g[k], g[k + 1]
    return o[k] + (o[1] - o[0]) * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 - 1e-9), g[k]


def place_at(L, n):
    a, b = L
    f = (n - a[2]) / (b[2] - a[2])
    return a + f * (b - a)


def gap_and_drop(o, ns=(-12, 0, 12)):
    g = [place_at(o["Gt"], n) for n in ns]
    b = [place_at(o["Bt"], n) for n in ns]
    return np.array([[b[k][0] - g[k][0], g[k][1] - b[k][1]] for k in range(3)])


# from which directions (degrees) an edge shows as a clean step: top edge against the background, lower edge from the
# front
SEEN_FROM = {
    "Gt": lambda p: p > 93,
    "Gb": lambda p: -175 < p < 80,
    "Bt": lambda p: 4 < p < 87,
    "Bb": lambda p: p > 100 or p < -4,
}


def join_lines(f1, f2, drop=()):
    a = pickle.load(open(f1, "rb"))
    b = pickle.load(open(f2, "rb"))
    F = {k: (v[0], v[1], (0, 1)) if len(v) == 2 else v for k, v in {**a["F"], **b["F"]}.items() if k not in drop}
    return dict(F=F, o=a["o"], rec=[q for q in a["rec"] + b["rec"] if q["f"] not in drop])


class LineFit:
    def __init__(s, Ds, photos=None, st=0.35, sr=0.0012, sd_common=0.03, mincount=6, sE=3.0, common=True):
        s.Ds = Ds
        s.st, s.sr, s.sdc = st, sr, sd_common
        s.rec = []
        s.col = {}
        s.sE = sE
        s.common = common
        n = 0
        for t, D in Ds.items():
            cnt = Counter(
                q["f"]
                for q in D["rec"]
                if (photos is None or (t, q["id"]) in photos)
                and (q["f"] not in SEEN_FROM or SEEN_FROM[q["f"]](q["phi"]))
            )
            for f in D["F"]:
                if cnt[f] >= mincount:
                    s.col[(t, f)] = n
                    n += 4
        s.ct = n
        n += 4
        s.ph = {}
        for t, D in Ds.items():
            for q in D["rec"]:
                if (t, q["f"]) not in s.col or (photos is not None and (t, q["id"]) not in photos):
                    continue
                if q["f"] in SEEN_FROM and not SEEN_FROM[q["f"]](q["phi"]):
                    continue
                if "pk" not in q:
                    q["pk"] = [
                        brightness_steps(q["g"][j], D["o"]) if q["free"][j] else (np.zeros(0), np.zeros(0))
                        for j in range(len(q["fr"]))
                    ]
                q = dict(q)
                q["t"] = t
                ax = D["F"][q["f"]][2]
                if (t, q["id"]) not in s.ph:
                    s.ph[(t, q["id"])] = n
                    n += 6
                J = q["J"]
                u = q["fr"]
                a = np.zeros((len(u), 10))
                a[:, 0] = J[:, ax[0]] * (1 - u)
                a[:, 1] = J[:, ax[1]] * (1 - u)
                a[:, 2] = J[:, ax[0]] * u
                a[:, 3] = J[:, ax[1]] * u
                a[:, 4:7] = J
                a[:, 7:10] = np.cross(q["P"] - MIDDLE, J)
                k = s.col[(t, q["f"])]
                m = s.ph[(t, q["id"])]
                q["A"] = a
                q["ix"] = np.r_[k : k + 4, m : m + 6]
                s.rec.append(q)
        s.N = n

    def run(s, its=18, w0=1.3, w1=0.3, floor=0.07, x=None):
        N = s.N
        Pr = np.zeros(N)
        for c in s.col.values():
            Pr[c : c + 4] = 1 / 3.0**2
        for m in s.ph.values():
            Pr[m : m + 3] = 1 / s.st**2
            Pr[m + 3 : m + 6] = 1 / s.sr**2
        # ties: bottom = top + common
        T = []
        for t, D in s.Ds.items():
            for k, (a, b) in enumerate((("Gt", "Gb"), ("Bt", "Bb"))):
                if (t, a) not in s.col or (t, b) not in s.col:
                    continue
                A0, B0 = D["F"][a][0], D["F"][b][0]
                for e in (0, 1):
                    for c in (0, 1):
                        r = np.zeros(N)
                        r[s.col[(t, b)] + 2 * e + c] = 1
                        r[s.col[(t, a)] + 2 * e + c] = -1
                        r[s.ct + 2 * k + c] = -1
                        T.append((r, -(B0[e][c] - A0[e][c])))
        TR = np.array([q[0] for q in T])
        TV = np.array([q[1] for q in T])
        HT = TR.T @ TR / s.sdc**2
        VT = TR.T @ TV / s.sdc**2
        Pr[s.ct : s.ct + 4] = [1 / 0.12**2, 1 / 3.0**2, 1 / 0.12**2, 1 / 3.0**2]
        x = np.zeros(N) if x is None else x.copy()
        if not x.any():
            x[s.ct + 1] = -1.0
            x[s.ct + 3] = -1.2
        for it in range(its):
            win = w0 * (w1 / w0) ** (it / (its - 1))
            H = np.diag(Pr) + HT
            v = VT.copy()
            v[s.ct + 1] += 0
            v[s.ct + 3] += 0
            for q in s.rec:
                pr = q["A"] @ x[q["ix"]]
                e = np.full(len(pr), np.nan)
                for j in range(len(pr)):
                    u, g = q["pk"][j]
                    if not len(u):
                        continue
                    d = np.abs(u - pr[j])
                    c = d - 0.35 * win * g / g.max()
                    k = np.argmin(c)
                    if d[k] < win:
                        e[j] = u[k]
                ok = np.isfinite(e)
                q["fin"] = ok.sum() >= max(3, 0.4 * q["free"].sum())
                if not q["fin"]:
                    q["r"] = np.full(len(pr), np.nan)
                    continue
                r = e - pr
                q["r"] = r
                sc = max(0.5 * win, 0.12)
                # every photo counts the same, whatever its resolution
                w = (
                    np.where(ok, 1 / (1 + (np.nan_to_num(r) / sc) ** 2) ** 2, 0)
                    / ((0.2 / 4) ** 2 + floor**2)
                    * (4.0 / max(ok.sum(), 4))
                )
                a = q["A"]
                ix = q["ix"]
                H[np.ix_(ix, ix)] += (a * w[:, None]).T @ a
                v[ix] += (a * w[:, None]).T @ np.nan_to_num(e)
            x = np.linalg.solve(H, v)
        s.x = x
        s.H = H
        return x

    def lines(s, t):
        out = {}
        for (tt, f), k in s.col.items():
            if tt != t:
                continue
            (a, b), _, ax = s.Ds[t]["F"][f]
            a = np.array(a, float)
            b = np.array(b, float)
            a[ax[0]] += s.x[k]
            a[ax[1]] += s.x[k + 1]
            b[ax[0]] += s.x[k + 2]
            b[ax[1]] += s.x[k + 3]
            out[f] = (a, b)
        return out
