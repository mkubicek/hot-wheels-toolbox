# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Joins all fits to one speed curve from the launch to jump 3 and adds up where the speed goes.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/speed_profile.py

Makes "another version gives 0.54 and 2.0 m/s" in docs/RESULTS.md, chapter 2.2: both cars together on A lose 0.07 m/s on
the launch ramp, 0.54 in the loop, 0.54 at the first contact after jump 2, 2.0 in the upper bend, 0.1 on the green ramp.
Changes of height are taken out. The table itself is for car C2 alone, see the README.

Input   work/friction/loopfit.json (fit_loop.py), fitmu.json (fit_friction.py)
Output  work/friction/profile.json: place, speed with range, speed lost per 10 cm
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


loop_fit = json.load(open("friction/loopfit.json"))
bend_fit = json.load(open("friction/fitmu.json"))
q = np.array(loop_fit["q"])
P = np.array(loop_fit["P"])
part = np.array(loop_fit["part"])
i0 = int(np.searchsorted(q, loop_fit["sr"]))
G = 9810.0
Q = np.array([gf(P[:, k], 6, mode="nearest") for k in range(3)]).T
d1 = np.gradient(Q, 4.0, axis=0)
d2 = np.gradient(d1, 4.0, axis=0)
K = np.linalg.norm(np.cross(d1, d2), axis=1) / np.linalg.norm(d1, axis=1) ** 3
K = gf(K, 8)
x = np.array(bend_fit["x"])
UP = np.array(bend_fit["X"])
land = bend_fit["land"]
kl = x >= land
air = np.linalg.norm((UP[0] - P[-1])[[0, 2]]) + land
EDGE = bend_fit["edge"]
ramp0 = EDGE - 95
out = {}
for t in "AB":
    V = []
    HH = []
    for b in "DE":
        v = np.array(loop_fit["out"][t + b]["v"])
        _, mu, hit = loop_fit["out"][t + b]["fit"]
        V.append(v)
        HH.append(np.where(part == "air1", 0, (0.03 * G + mu * K * v * v) / np.maximum(v, 500)) * 100 / 1000)
    v = np.mean(V, 0)[i0:]
    h = np.mean(HH, 0)[i0:]
    s = q[i0:] - q[i0]
    g = bend_fit["g"][t + " both"]
    vj = g["vj"]
    na = 36
    w = np.linspace(0, 1, na + 2)[1:-1]
    tgt = UP[kl][0]
    pa = P[-1] + (tgt - P[-1]) * w[:, None]
    pa[:, 1] = P[-1, 1] + (tgt[1] - P[-1, 1]) * w**2
    S = np.r_[s, s[-1] + w * air, s[-1] + air + x[kl] - land]
    X = np.r_[P[i0:], pa, UP[kl]]
    f = lambda a: np.array(g[a])[kl]
    out[t] = dict(
        S=S.round(1).tolist(),
        v=np.r_[v, np.full(na, vj), f("v")].round(1).tolist(),
        lo=np.r_[v * 0.96, np.full(na, vj * 0.97), f("vlo")].round(1).tolist(),
        hi=np.r_[v * 1.04, np.full(na, vj * 1.03), f("vhi")].round(1).tolist(),
        h=np.r_[h, np.zeros(na), f("h")].round(4).tolist(),
        X=X.round(1).tolist(),
        part=np.r_[part[i0:], ["air2"] * na, np.where(x[kl] < ramp0, "upper", "ramp3")].tolist(),
        land=float(s[-1] + air),
        vj=vj,
        f=g["f"],
        vl=vj * g["f"],
    )
json.dump(out, open("friction/profile.json", "w"))
for t in "AB":
    a = out[t]
    S = np.array(a["S"])
    h = np.array(a["h"])
    pt = np.array(a["part"])
    v = np.array(a["v"])
    ds = np.gradient(S) / 100
    print(
        t,
        "length %.0f, landing at %.0f" % (S[-1], a["land"]),
        "lost per section m/s:",
        {n: round(float((h * ds)[pt == n].sum()), 2) for n in dict.fromkeys(pt.tolist())},
        "landing 2: %.2f" % ((a["vj"] - a["vl"]) / 1000),
        "max heat after landing %.2f" % h[pt == "upper"].max(),
        "edge %.2f" % (v[-1] / 1000),
        "end of loop %.2f vs jump %.2f" % (v[np.where(pt == "takeoff2")[0][-1]] / 1000, a["vj"] / 1000),
    )
