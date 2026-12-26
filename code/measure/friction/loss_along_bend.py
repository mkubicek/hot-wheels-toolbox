# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""How much speed the car loses at each place of the upper bend, without assuming a friction law.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/loss_along_bend.py

Result: the loss is spread over the whole bend, there is no single bad spot (docs/RESULTS.md, chapter 2.1). The other
friction scripts import the data and the line from here.

Input   work/route/track_<clip>.json (track_all.py), work/friction/clock.json, work/clips/sections.json, takeoff.json
Output  work/friction/invert.json and a table for A, B and each car
Time    about 10 seconds

How: unknown are the share of speed kept at the first contact after jump 2 and the loss rate at nodes every 40 mm,
smoothed. They are fitted to the time at jump 2, the times at many places of the bend, and the speed at the jump and on
the ramp. The ranges come from 48 random selections of the launches with random reading errors.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction.car_outline import make_lines

LINE, J = make_lines()
med = np.nanmedian
CL = json.load(open("friction/clock.json"))
S = {(r["clip"], r["i"]): r for r in json.load(open("clips/sections.json"))}
T = {(r["clip"], r["i"]): r for r in json.load(open("clips/takeoff.json"))}
EDGE_PLACE = float(LINE.sd(0))
PLACES = np.arange(210, 451, 20.0)
# mm along the line: first contact after jump 2, middle of the car at the jump mark, nose ahead of the middle
FIRST_CONTACT = 25.0
JUMP_SPOT = -57.0
NOSE_AHEAD = 36.0

step = 2.0
x = np.arange(0, EDGE_PLACE + 1, step)
H = gaussian_filter1d(np.interp(x, LINE.s, LINE.X[:, 1]), 12)
dH = np.gradient(H, step)
nodes = np.arange(FIRST_CONTACT, EDGE_PLACE + 40, 40.0)


def launch_rows():
    out = []
    for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4"):
        j = json.load(open(f"route/track_{l}.json"))
        for i, e in j.items():
            k = (l, int(i))
            e = np.array(e, float)
            m = (e[:, 3] > 0.25) & (e[:, 4] > 0.6) & (e[:, 1] > 195) & (e[:, 1] < 468)
            t, s = e[m, 0], e[m, 1]
            o = np.argsort(t)
            t, s = t[o], s[o]
            if len(t) < 10:
                continue
            w = np.ones(len(t))
            for _ in range(25):
                p = np.polyfit((s - 330) / 100, t, 5, w=w)
                r = t - np.polyval(p, (s - 330) / 100)
                q = max(1.4826 * med(np.abs(r)), 0.06)
                w = 1 / (1 + (r / (2 * q)) ** 2)
            z = np.where((PLACES >= s.min() - 4) & (PLACES <= s.max() + 4), np.polyval(p, (PLACES - 330) / 100), np.nan)
            a, b = S[k], T[k]
            t0 = a["tj2"] + CL[f"{l}_{i}"]
            out.append(
                dict(
                    track=l[0],
                    car=a["car"],
                    bat=a["bat"],
                    sc=a["sc"],
                    vj=120 / a["sj"],
                    z=(z - t0).tolist(),
                    t358=b["t358"] - t0,
                    tn=b["tn"] - t0,
                    vr=120 / b["sn"],
                    i=int(i),
                    clip=l,
                )
            )
    return out


# speed and time along the line for a loss rate k, kept share f and speed vj at jump 2
def forward(f, k, vj):
    K = np.interp(x, nodes, k)
    v = np.zeros(len(x))
    v[x < FIRST_CONTACT] = vj
    i0 = int(np.searchsorted(x, FIRST_CONTACT))
    v[i0] = f * vj
    for i in range(i0, len(x) - 1):
        e = v[i] ** 2
        e += -2 * K[i] * e * step - 2 * 9810 * dH[i] * step
        v[i + 1] = np.sqrt(max(e, 2500.0))
    t = (np.r_[0, np.cumsum(0.5 * step * (1 / v[1:] + 1 / v[:-1]))] + (0 - JUMP_SPOT) / vj) * 120
    return v, t


PLACE_358 = float(np.interp(358, LINE.ang[:660], LINE.s[:660]))


def invert(d, bias=None, lam=1.0):
    vj, z, t358, tn, vr = d
    b = np.zeros(len(PLACES)) if bias is None else bias

    def res(p):
        f, k = p[0], np.exp(p[1:])
        v, t = forward(f, k, vj)
        vz = np.interp(PLACES, x, v)
        q = np.isfinite(z)
        r = [
            ((np.interp(PLACES, x, t) - z + b / vz * 120) / (5.0 / vz * 120))[q]
        ]  # 5 mm of position error allowed at every place
        r.append(
            [
                (np.interp(PLACE_358, x, t) - t358) / (6.0 / np.interp(PLACE_358, x, v) * 120),
                (np.interp(EDGE_PLACE - NOSE_AHEAD, x, t) - tn)
                / (4.0 / np.interp(EDGE_PLACE - NOSE_AHEAD, x, v) * 120),
                (np.interp(EDGE_PLACE - 20, x, v) - vr) / 40.0,
            ]
        )
        r.append(lam * np.diff(p[1:], 2) / 0.35)
        r.append((p[1:] + 5.9) / 2.5)
        r.append([(f - 0.85) / 0.2])
        return np.concatenate(r)

    w = least_squares(
        res,
        np.r_[0.8, np.full(len(nodes), -5.9)],
        bounds=(np.r_[0.4, np.full(len(nodes), -9.5)], np.r_[1.0, np.full(len(nodes), -3.8)]),
    )
    v, t = forward(w.x[0], np.exp(w.x[1:]), vj)
    return w.x[0], np.exp(w.x[1:]), v, t, res(w.x)


def typical_launch(LAUNCHES):
    return (
        med([r["vj"] for r in LAUNCHES]),
        med(np.array([r["z"] for r in LAUNCHES]), 0),
        med([r["t358"] for r in LAUNCHES]),
        med([r["tn"] for r in LAUNCHES]),
        med([r["vr"] for r in LAUNCHES]),
    )


LAUNCHES = launch_rows()


def boot(a):
    key, n = a
    rng = np.random.default_rng(100 * n + 7)
    G = (
        [r for r in LAUNCHES if key(r)]
        if callable(key)
        else [r for r in LAUNCHES if r["track"] in key[0] and r["car"] in key[1]]
    )
    s = [G[q] for q in rng.integers(0, len(G), len(G))]
    g = typical_launch(s)
    b = rng.normal(0, 4.0, len(PLACES))
    g = (
        g[0] * (1 + rng.normal(0, 0.02)),
        g[1],
        g[2] + rng.normal(0, 0.25),
        g[3] + rng.normal(0, 0.2),
        g[4] * (1 + rng.normal(0, 0.02)),
    )
    f, k, v, t, _ = invert(g, bias=b)
    return f, k, v


if __name__ == "__main__":
    out = dict(x=x.tolist(), H=H.tolist(), edge=EDGE_PLACE, land=FIRST_CONTACT, nodes=nodes.tolist(), g={})
    jobs = []
    keys = {
        "A": ("A", ("C1", "C2")),
        "B": ("B", ("C1", "C2")),
        "A C1": ("A", ("C1",)),
        "A C2": ("A", ("C2",)),
        "B C1": ("B", ("C1",)),
        "B C2": ("B", ("C2",)),
    }
    with Pool(8) as p:
        for n, k in keys.items():
            G = [r for r in LAUNCHES if r["track"] in k[0] and r["car"] in k[1]]
            f, kk, v, t, r = invert(typical_launch(G))
            bs = p.map(boot, [(k, m) for m in range(48)], chunksize=6)
            F = np.array([b[0] for b in bs])
            V = np.array([b[2] for b in bs])
            KK = np.array([np.interp(x, nodes, b[1]) for b in bs])
            h = np.interp(x, nodes, kk) * v * 100 / 1000
            hb = KK * V * 100 / 1000
            out["g"][n] = dict(
                n=len(G),
                f=float(f),
                flo=float(np.percentile(F, 10)),
                fhi=float(np.percentile(F, 90)),
                v=v.round(1).tolist(),
                vlo=np.percentile(V, 10, 0).round(1).tolist(),
                vhi=np.percentile(V, 90, 0).round(1).tolist(),
                h=h.round(4).tolist(),
                hlo=np.percentile(hb, 10, 0).round(4).tolist(),
                hhi=np.percentile(hb, 90, 0).round(4).tolist(),
            )
            q = lambda a: float(np.interp(a, x, v)) / 1000
            print(
                f"{n:5s} n {len(G)} kept at landing {f:.2f} ({np.percentile(F, 10):.2f}..{np.percentile(F, 90):.2f}) "
                f"| speed at",
                " ".join(f"{a}: {q(a):.2f}" for a in (20, 60, 120, 180, 240, 300, 360, 420, 480, 560, 640, 700)),
                "| loss per 10 cm at",
                " ".join(f"{a}: {np.interp(a, x, h):.2f}" for a in (60, 150, 240, 330, 420, 520, 640)),
                "| misfit max %.1f" % np.abs(r[: len(PLACES) + 3]).max(),
            )
    json.dump(out, open("friction/invert.json", "w"))
    print("edge at", EDGE_PLACE, "358 deg at", PLACE_358)
