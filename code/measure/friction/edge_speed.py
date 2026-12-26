# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed at the edge before jump 3 for every single launch. Makes the first row in docs/RESULTS.md, chapter 1.3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/edge_speed.py

Input   the same as loss_along_bend.py
Output  work/friction/launch.json, published as data/edge_speed_fitted.csv; prints the speeds of each group in order
Time    about 6 seconds

How: the friction law of friction_law.py is fitted to all times of one launch from 210 mm to the edge. Free are the
speed at 210 mm, the friction (held near the value of its group) and the start time. Reading errors that all launches
share are found first, in three rounds, and taken out.
"""

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction.friction_law import CURVATURE
from friction.loss_along_bend import EDGE_PLACE, LAUNCHES, NOSE_AHEAD, PLACE_358, PLACES, dH, step, x

warnings.filterwarnings("ignore")

T0 = json.load(open("clips/takeoff.json"))
ALL_LAUNCHES = [(r["clip"], r["i"]) for r in T0]
DD = {(r["clip"], r["i"]): r for r in LAUNCHES}
TK = {(r["clip"], r["i"]): r for r in T0}
ROLLING = 0.04
i0 = int(np.searchsorted(x, 210.0))
xs = x[i0:]
KP = CURVATURE[i0:]
DH = dH[i0:]
# typed in from the output of fit_friction.py
GROUP_FRICTION = {("A", "C1"): 0.264, ("A", "C2"): 0.234, ("B", "C1"): 0.217, ("B", "C2"): 0.206}


def run_law_from_210(v0, mu):
    v = np.empty(len(xs))
    e = v0 * v0
    v[0] = v0
    for i in range(len(xs) - 1):
        e = max(e - 2 * step * (mu * KP[i] * e + ROLLING * 9810 + 9810 * DH[i]), 2500.0)
        v[i + 1] = e**0.5
    return v, np.r_[0, np.cumsum(0.5 * step * (1 / v[1:] + 1 / v[:-1]))] * 120


def fit_one_launch(a):
    k, b, sv = a
    t = TK[k]
    d = DD.get(k)
    z = np.array(d["z"], float) if d else np.full(len(PLACES), np.nan)
    off = (t["t358"] - d["t358"]) if d else 0.0
    tn = t["tn"] - off
    t358 = t["t358"] - off
    vn = 120 / t["sn"] if t["sn"] else np.nan
    if not (600 < vn < 1200):
        vn = np.nan
    mu0 = GROUP_FRICTION[(t["track"], t["car"])]
    q = np.isfinite(z)
    g = lambda s, a_: np.interp(s, xs, a_)

    def res(p):
        v, tt = run_law_from_210(p[0], p[1])
        tt = tt + p[2]
        r = [
            ((g(PLACES, tt) - z) * g(PLACES, v) / 120 - b[: len(PLACES)])[q] / 6.0,
            [
                ((g(PLACE_358, tt) - t358) * g(PLACE_358, v) / 120 - b[-3]) / 3.0,
                ((g(EDGE_PLACE - NOSE_AHEAD, tt) - tn) * g(EDGE_PLACE - NOSE_AHEAD, v) / 120 - b[-2]) / 2.5,
                0 if np.isnan(vn) else np.clip((vn * (1 + b[-1]) / v[-1] - 1) / 0.03, -2.5, 2.5),
                (p[1] - mu0) / 0.03,
            ],
        ]
        return np.concatenate(r)

    st = t358 - (PLACE_358 - 210) / 1500 * 120
    w = least_squares(res, [2000.0, mu0, st], x_scale=[300, 0.05, 3.0], bounds=([900, 0.05, -1e6], [3500, 0.5, 1e6]))
    v, tt = run_law_from_210(w.x[0], w.x[1])
    tt = tt + w.x[2]
    J_ = w.jac
    C = np.linalg.inv(J_.T @ J_)
    dv = []
    for j, h in enumerate((5.0, 0.002)):
        p = w.x.copy()
        p[j] += h
        dv.append((run_law_from_210(p[0], p[1])[0][-1] - v[-1]) / h)
    dv = np.array(dv + [0.0])
    sd = float(np.sqrt(dv @ C @ dv))
    rr_ = np.r_[
        np.where(q, (g(PLACES, tt) - np.where(q, z, 0)) * g(PLACES, v) / 120, np.nan),
        (g(PLACE_358, tt) - t358) * g(PLACE_358, v) / 120,
        (g(EDGE_PLACE - NOSE_AHEAD, tt) - tn) * g(EDGE_PLACE - NOSE_AHEAD, v) / 120,
        (v[-1] / vn - 1) if vn == vn else np.nan,
    ]
    return dict(k=k, v=float(v[-1]), sd=sd, mu=float(w.x[1]), res=rr_)


if __name__ == "__main__":
    b = np.zeros(len(PLACES) + 3)
    with Pool(4) as p:
        for it in range(3):
            R_ = p.map(fit_one_launch, [(k, b, 0) for k in ALL_LAUNCHES], chunksize=6)
            M = np.array([r["res"] for r in R_])
            gr = np.array([TK[k]["track"] + TK[k]["car"] for k in ALL_LAUNCHES])
            b = np.nanmean([np.nanmedian(M[gr == g_], 0) for g_ in ("AC1", "AC2", "BC1", "BC2")], 0)
    print("common offsets mm:", np.round(b[:-1]).astype(int).tolist(), "nose speed scale %.3f" % b[-1])
    for g_ in ("AC1", "AC2", "BC1", "BC2"):
        m = np.nanmedian(M[gr == g_], 0) - b
        print(
            g_,
            "left over per track mm: 358deg %+.1f, edge %+.1f, nose speed %+.1f%%, bend rms %.1f"
            % (m[-3], m[-2], 100 * m[-1], np.sqrt(np.nanmean(m[: len(PLACES)] ** 2))),
            "mu %.3f" % np.median([r["mu"] for r, g2 in zip(R_, gr) if g2 == g_]),
        )
    v = np.array([r["v"] for r in R_])
    sd = np.array([r["sd"] for r in R_])
    sc = np.array([TK[k]["sc"] for k in ALL_LAUNCHES])
    grp = np.array([TK[k]["track"] + TK[k]["car"] + TK[k]["bat"] for k in ALL_LAUNCHES])
    go = np.isin(sc, ("R", "X", "Y", "-"))
    for g_ in sorted(set(grp)):
        q = grp == g_
        o = np.argsort(v[q])
        print(
            g_,
            "mean %.0f sd %.1f%%" % (v[q].mean(), 100 * v[q].std(ddof=1) / v[q].mean()),
            " ".join(f"{a:.0f}{c}" for a, c in zip(v[q][o], sc[q][o])),
        )
    json.dump(
        [
            dict(
                clip=k[0],
                i=k[1],
                track=TK[k]["track"],
                car=TK[k]["car"],
                bat=TK[k]["bat"],
                sc=TK[k]["sc"],
                v=float(v[i]),
                sd=float(sd[i]),
                mu=R_[i]["mu"],
                go=bool(go[i]),
            )
            for i, k in enumerate(ALL_LAUNCHES)
        ],
        open("friction/launch.json", "w"),
    )
    print("typical error of one speed %.1f%%" % (100 * np.median(sd / v)))
