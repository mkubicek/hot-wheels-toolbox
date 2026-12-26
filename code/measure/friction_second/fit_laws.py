# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Friction law of the upper bend, fitted to all launches and all their times together.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/fit_laws.py

Input   work/route/launches.json (complete, after ramp_speed_final.py), track_<clip>.json
Output  the fitted numbers for the first three laws below; robustness.py runs all variants and writes them
Time    about 45 seconds

How: used are the speed in jump 2, the places in the bend, and time and speed on the ramp. Every launch has only one
number of its own, a small deviation of the speed after the first contact, and a time offset. Shared by all: friction
on A and B, rolling resistance of the cars, share of speed lost at the first contact, reading error of each place.
Four laws:
    simple   friction mu v^2 / R and a constant drag                     the numbers in docs/RESULTS.md, chapter 2.1
    bank     friction only on the true force on the wall, plus sideways scrub of the wheels on the banked road
    seg      like simple, but friction may differ between four pieces of the bend
    joint    like simple, plus a sudden loss at two joints
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.bend_model import G, g
from friction_second.places import TIMES, places_of_launch

L = json.load(open("route/launches.json"))
S0 = 71.0
DS = 3.0
GR = np.arange(S0, 721, DS)
MID = (GR[1:] + GR[:-1]) / 2
KP, BK, YP = [np.interp(MID, G["s"], G[k]) for k in ("kap", "bank", "yp")]
CB, SB = np.cos(BK), np.sin(BK)
NOSE = 28.4
N = len(L)
tk = np.array([d["track"] for d in L])
cr = np.array([d["car"] for d in L])
bt = np.array([d["bat"] for d in L])
sc = np.array([d["sc"] for d in L])
vJ = np.array([d["vJ"] for d in L])
tj = np.array([d["tj"] for d in L])
vR = np.array([d["vramp"] for d in L])
eR = np.array([d["evramp"] for d in L])
t0r = np.array([d.get("t0r", np.nan) for d in L], float)
vL = np.array([d["vL"] for d in L])


def slow_down(K, i, p, law):
    v2 = 2 * K
    k, cb, sb = KP[i], CB[i], SB[i]
    Nw = np.maximum(v2 * k * cb - g * sb, 0)
    Nr = g * cb + v2 * k * sb
    if (
        law == "joint"
    ):  # simple friction plus a sudden loss where the axles cross joint 2 (309 deg) and joint 3 (371 deg)
        j = 0.0
        for dl, sj in ((p["d2"], 366.0), (p["d3"], 497.0)):
            j += dl * v2 / (4 * 0.009) * ((abs(MID[i] - (sj - 21.5)) < 4.6) + (abs(MID[i] - (sj + 21.5)) < 4.6))
        return p["mu"] * v2 * k + p["c"] * g + j
    if law == "simple":
        return p["mu"] * v2 * k + p["c"] * g  # dv/dtheta=-mu v and a constant drag
    if law == "bank":
        return (
            p["mu"] * Nw + (p["c"] + p["q"] * np.minimum(k / 8.0, 1.2)) * Nr
        )  # wall friction on the true wall force, rolling, wheel scrub on the road while turning
    if law == "seg":
        j = 0 if MID[i] < 240 else 1 if MID[i] < 366 else 2 if MID[i] < 495 else 3
        return p["mu"] * p["f%d" % j] * v2 * k + p["c"] * g


def run_all(K0, p, law):
    K = K0.copy()
    T = np.zeros((len(K0), len(GR)))
    V = T.copy()
    V[:, 0] = np.sqrt(2 * K)
    h = DS / 1000
    for i in range(len(MID)):
        Km = np.maximum(K + (-g * YP[i] - slow_down(K, i, p, law)) * h / 2, 1e-3)
        K = np.maximum(K + (-g * YP[i] - slow_down(Km, i, p, law)) * h, 1e-3)
        T[:, i + 1] = T[:, i] + h * 120 / np.sqrt(2 * Km)
        V[:, i + 1] = np.sqrt(2 * K)
    return T, V


def bend_places():
    D = []
    for n, d in enumerate(L):
        r = TIMES[(d["clip"], d["i"])]
        b, _ = places_of_launch(d["clip"], d["i"])
        s = b[:, 1]
        q = (
            (s > 232)
            & (s < 504)
            & (b[:, 0] > r["t246"] - 4)
            & (b[:, 0] < r["t358"] + 9)
            & (b[:, 3] > 0.12)
            & ~((s > 274) & (s < 291))
        )
        D += [(n, f, x) for f, x in b[q][:, :2]]
    return np.array(D)


D0 = bend_places()


class Law:
    """th: muA muB (friction), cC1 cC2 (rolling), lA lB (loss of speed at the first contact), dC1 (extra loss of car C1
    there), q (scrub) ; fit with least squares over everything
    """

    def __init__(
        f,
        law="bank",
        use=None,
        se=2.5,
        sab=1.0,
        s_pos=0.6,
        s_tr=0.35,
        s_v=0.012,
        s_eps=0.02,
        s_tc=0.35,
        prior=None,
        fix=(),
        scale=1.0,
    ):
        f.law = law
        f.use = np.ones(N, bool) if use is None else use
        f.D = D0[f.use[D0[:, 0].astype(int)]]
        f.kn = np.arange(230, 508, 9.0)
        f.se, f.sab, f.s_pos, f.s_tr, f.s_v, f.s_eps, f.s_tc = se, sab, s_pos, s_tr, s_v, s_eps, s_tc
        f.fix = set(fix)
        f.vR = vR * scale
        f.th = dict(muA=0.27, muB=0.23, cC1=0.05, cC2=0.041, lA=0.18, lB=0.18, dC1=0.0)
        f.prior = dict(cC1=(0.050, 0.01), cC2=(0.041, 0.01))
        f.prior.update(prior or {})
        if law == "bank":
            f.th["q"] = 0.07
        if law == "joint":
            f.th.update(d2=0.04, d3=0.01)
            f.prior.update(d2=(0, 0.1), d3=(0, 0.1))
        if law == "seg":
            f.th.update(f0=1.0, f1=1.0, f3=1.0)
            f.prior.update(f0=(1, 0.4), f1=(1, 0.4), f3=(1, 0.4))
        f.eps = np.zeros(N)
        f.e = {t: np.zeros(len(f.kn)) for t in "AB"}
        f.tc = tj + 125 / (vJ / 0.12)
        f.T0 = f.tc.copy()
        f.ok = np.isfinite(vJ)
        f.use = f.use & f.ok
        f.D = f.D[f.use[f.D[:, 0].astype(int)]]

    def pars(f, th, t, c):
        return dict(
            mu=th["mu" + t],
            c=th["c" + c],
            q=th.get("q", 0.0),
            f0=th.get("f0", 1.0),
            f1=th.get("f1", 1.0),
            f2=1.0,
            f3=th.get("f3", 1.0),
            d2=th.get("d2", 0.0),
            d3=th.get("d3", 0.0),
        )

    def v0(f, th, eps, vj=None):
        vj = vJ if vj is None else vj
        return (
            np.nan_to_num(vj, nan=3.2)
            * (1 - np.where(tk == "A", th["lA"], th["lB"]) - np.where(cr == "C1", th["dC1"], 0.0))
            * np.exp(eps)
        )

    def sim(f, th, eps, vj=None):
        K0 = f.v0(th, eps, vj) ** 2 / 2
        T = np.zeros((N, len(GR)))
        V = T.copy()
        for t in "AB":
            for c in ("C1", "C2"):
                q = (tk == t) & (cr == c)
                T[q], V[q] = run_all(K0[q], f.pars(th, t, c), f.law)
        return T, V

    def residual(f, th, eps, T0, e, W=None):
        T, V = f.sim(th, eps)
        n = f.D[:, 0].astype(int)
        ee = np.where(tk[n] == "A", np.interp(f.D[:, 2], f.kn, e["A"]), np.interp(f.D[:, 2], f.kn, e["B"]))
        x = (f.D[:, 2] - ee - S0) / DS
        i = x.astype(int)
        a = x - i
        tp = T[n, i] * (1 - a) + T[n, i + 1] * a + T0[n]
        v = (V[n, i] * (1 - a) + V[n, i + 1] * a) / 0.12
        r = (f.D[:, 1] - tp) * v / f.s_pos
        W = 1 / np.sqrt(1 + (r / 3) ** 2) if W is None else W
        X = (708.7 - NOSE - S0) / DS
        j = int(X)
        a = X - j
        tr_ = T[:, j] * (1 - a) + T[:, j + 1] * a + T0
        vr = V[:, int((668 - S0) / DS)]
        u = f.use
        ut = u & np.isfinite(t0r)
        parts = dict(
            places=W * r,
            ramptime=np.where(ut, np.nan_to_num(t0r - tr_) / f.s_tr, 0),
            rampspeed=np.where(u, np.log(f.vR / vr) / np.sqrt(f.s_v**2 + (eR / vR) ** 2), 0),
            eps=np.where(u, -eps / f.s_eps, 0),
            contact=np.where(u, np.nan_to_num(f.tc - T0) / f.s_tc, 0),
            eA=-e["A"] / f.se,
            eB=-e["B"] / f.se,
            eAB=-(e["A"] - e["B"]) / f.sab,
            prior=np.array([(m - th[k]) / s for k, (m, s) in f.prior.items() if k in th]),
        )
        f.W = W
        f.vfit = vr
        f.V = V
        f.T = T
        return parts

    def pack(f):
        return np.r_[[f.th[k] for k in f.names], f.eps, f.T0 - f.tc_, f.e["A"], f.e["B"]]

    def unpack(f, x):
        P = len(f.names)
        K = len(f.kn)
        th = dict(f.th)
        th.update({k: float(v) for k, v in zip(f.names, x[:P])})
        return (
            th,
            x[P : P + N],
            x[P + N : P + 2 * N] + f.tc_,
            {"A": x[P + 2 * N : P + 2 * N + K], "B": x[P + 2 * N + K :]},
        )

    def go(f, n=40):
        f.names = [k for k in f.th if k not in f.fix]
        f.tc_ = np.nan_to_num(f.tc)
        f.T0 = np.nan_to_num(f.T0)
        x = f.pack()
        P = len(f.names)
        K = len(f.kn)
        lm = 1e-3
        cat = lambda p: np.concatenate(list(p.values()))

        def cost(x):
            p = f.residual(*f.unpack(x))
            r = p["places"] / np.maximum(f.W, 1e-9)
            rob = 2 * 9 * (np.sqrt(1 + (r / 3) ** 2) - 1)
            return rob.sum() + sum((v**2).sum() for k, v in p.items() if k != "places")

        c = cost(x)
        f.n = 0
        for it in range(n):
            f.n += 1
            p0 = f.residual(*f.unpack(x))
            W = f.W.copy()
            y0 = cat(p0)
            J = np.zeros((len(y0), len(x)))
            base = lambda z: cat(f.residual(*f.unpack(z), W=W))
            for k in range(P):
                h = max(abs(x[k]) * 0.02, 1e-3)
                z = x.copy()
                z[k] += h
                J[:, k] = (base(z) - y0) / h
            # launches do not influence each other: one run for all eps, one for all T0; e knots in 3 passes
            sizes = [len(v) for v in p0.values()]
            off = dict(zip(p0, np.r_[0, np.cumsum(sizes)[:-1]]))
            nD = f.D[:, 0].astype(int)
            own = np.concatenate(
                [
                    nD,
                    np.arange(N),
                    np.arange(N),
                    np.arange(N),
                    np.arange(N),
                    np.full(sizes[5] + sizes[6] + sizes[7] + sizes[8], -1),
                ]
            )
            rows = np.where(own >= 0)[0]
            for blk, h in ((P, 0.004), (P + N, 0.05)):
                z = x.copy()
                z[blk : blk + N] += h
                d = (base(z) - y0) / h
                J[rows, blk + own[rows]] = d[rows]
            for t, o in (("A", P + 2 * N), ("B", P + 2 * N + K)):
                for ph in range(3):
                    z = x.copy()
                    ii = np.arange(ph, K, 3)
                    z[o + ii] += 0.2
                    d = (base(z) - y0) / 0.2
                    q = np.where((tk[nD] == t))[0]
                    near = ii[np.argmin(np.abs((f.D[q, 2][:, None] - f.kn[0]) / 9.0 - ii[None]), 1)]
                    J[q, o + near] += d[q]
                a = off["e" + t]
                J[a + np.arange(K), o + np.arange(K)] = -1 / f.se
                J[off["eAB"] + np.arange(K), o + np.arange(K)] = (-1 if t == "A" else 1) / f.sab
            J = -J
            H = J.T @ J
            gr = J.T @ y0
            dg = np.diag(H).copy()
            dg[dg < 1e-9] = 1.0
            done = False
            for _ in range(8):
                s = np.linalg.solve(H + np.diag(lm * dg + 1e-9), gr)
                z = x + s * min(1.0, 0.2 / max(np.abs(s[:P]).max(), 1e-9))
                cz = cost(z)
                if cz < c:
                    done = c - cz < 0.05
                    x = z
                    c = cz
                    lm = max(lm / 6, 1e-8)
                    break
                lm = max(lm * 8, 1e-6)
            else:
                break
            if done:
                break
        f.chi = c
        f.th, f.eps, f.T0, f.e = f.unpack(x)
        p = f.residual(f.th, f.eps, f.T0, f.e)
        f.parts = {k: float((v**2).sum()) for k, v in p.items()}
        C = np.linalg.pinv(H)
        f.sd = dict(zip(f.names, np.sqrt(np.diag(C))[:P]))
        f.cov = C[:P, :P]
        return f

    def predict(f, vj, th=None, eps=0.0):
        """ramp speed from the jump speed alone"""
        T, V = f.sim(th or f.th, np.full(N, eps), vj)
        return V[:, int((668 - S0) / DS)]


def print_fit(f, name=""):
    print(
        name,
        f.law,
        "%d steps chi2 %.0f |" % (f.n, f.chi),
        " ".join("%s %.0f" % kv for kv in f.parts.items()),
        "|",
        " ".join("%s %.3f+-%.3f" % (k, f.th[k], f.sd.get(k, 0)) for k in f.th),
    )
    print(
        "    e(A)",
        f.e["A"].round(1)[::2].tolist(),
        "e(B)",
        f.e["B"].round(1)[::2].tolist(),
        "contact time off %.2f" % np.nanmedian((f.T0 - f.tc)[f.use]),
        flush=True,
    )


if __name__ == "__main__":
    for law in ("simple", "bank", "seg"):
        f = Law(law).go()
        print_fit(f)
