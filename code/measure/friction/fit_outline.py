# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Searches the shape of the simple car, and how high it rides, that fits the pictures of 28 launches best.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction/fit_outline.py <seconds>

It stops after the given seconds and goes on from there at the next start. It was started four times, with 45, 48, 48
and 48 seconds. The order of the steps is random, so another run ends at slightly other numbers. The end state that
was used is car_shape.json in this folder: copy it to work/route/par.json to skip this search.

Input   work/route/crops/, occ_<clip>.npz (tracker.py)
Output  work/route/par.json, steps3.json (state of the search)
Time    1 to 3 minutes
"""

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction.tracker import TIMES, Tracker, bend_pictures, car_shape, pictures_of_launch, ramp_pictures

LIFT_PLACES = np.array([100, 150, 200, 235, 265, 295, 325, 355, 385, 415, 445, 475, 510, 620, 700.0])
SAMPLE = {
    l: [(l, i) for i in ((10, 13, 16, 19) if l[0] == "A" else (11, 14, 17, 20))] + [(l, i) for i in (1, 4, 7)]
    for l in LAUNCH_SECONDS
}
_D = {}


class LiftedTracker(Tracker):
    def stat(s, x, dh=0.0):
        return super().stat(x, dh + round(float(np.interp(x, LIFT_PLACES, s.q["lift"])) * 4) / 4)


def cost_of_clip(a):
    l, q, S0 = a
    if l not in _D:
        _D[l] = (
            [
                (i,) + w
                for l_, i in SAMPLE[l]
                for w in pictures_of_launch(
                    l, i, bend_pictures(TIMES[(l, i)], -2, 4) + ramp_pictures(TIMES[(l, i)], -4, 1)
                )
            ],
            np.load(f"route/occ_{l}.npz")["V"],
        )
    D, V = _D[l]
    t = LiftedTracker(l, q, V)
    C = 0
    X = []
    for j, (i, k, M, s0, v) in enumerate(D):
        if S0 is None:
            c, x, _, _ = t.fit(M, s0, v)
        else:
            c, x = min(
                ((t.cost(M, S0[l][j] + d, 0.0, v * q["te"]), S0[l][j] + d) for d in (-1.5, -0.5, 0, 0.5, 1.5)),
                key=lambda w: w[0],
            )
        C += c
        X.append(x)
    return C, X


def total_cost(p, q, S0=None):
    R = p.map(cost_of_clip, [(l, q, S0) for l in LAUNCH_SECONDS], chunksize=1)
    return sum(r[0] for r in R), {l: r[1] for l, r in zip(LAUNCH_SECONDS, R)}, [r[0] for r in R]


if __name__ == "__main__":
    t0 = time.time()
    f = "route/par.json"
    q = car_shape()
    q.setdefault("lift", [0, 0, 1.5, 1.5, 3, 3.5, 1.5, 1.1, 1.6, 3.2, 4, 2.5, 1, 0.8, 0.8])
    sf = "route/steps3.json"
    steps = (
        json.load(open(sf))
        if os.path.exists(sf)
        else dict(
            L=1.0,
            W=1.0,
            n=0.5,
            hF=0.7,
            hR=0.7,
            H=0.7,
            te=0.06,
            con=20.0,
            lift=0.7,
            sh=0.6,
            xc0=2.0,
            xc1=2.0,
            xr0=2.0,
            xr1=2.0,
        )
    )
    with Pool(4) as p:
        c, S0, e = total_cost(p, q)
        print("start cost %.0f" % c, [round(x) for x in e], "%.0fs" % (time.time() - t0), flush=True)
        keys = (
            [(k,) for k in ("L", "W", "n", "hF", "hR", "H", "te", "con", "xc0", "xc1", "xr0", "xr1")]
            + [("lift", j) for j in range(3, 15)]
            + [("sh", l, a) for l in LAUNCH_SECONDS for a in (0, 1)]
        )
        order = np.random.default_rng(int(time.time())).permutation(len(keys))
        nacc = n = 0
        for o in order:
            if time.time() - t0 > float(sys.argv[1]):
                break
            n += 1
            key = keys[o]
            g = q
            for k in key[:-1]:
                g = g[k]
            st = steps[key[0]]
            old = g[key[-1]]
            for sg in (1, -1):
                g[key[-1]] = old + sg * st
                c2, S2, _ = total_cost(p, q, S0)
                if c2 < c - 1:
                    c, S0 = c2, S2
                    nacc += 1
                    break
                g[key[-1]] = old
        c, S0, e = total_cost(p, q)
        print("end cost %.0f" % c, [round(x) for x in e], "accepted", nacc, "of", n, "%.0fs" % (time.time() - t0))
    if nacc < 0.2 * n:
        steps = {k: v * 0.6 for k, v in steps.items()}
    json.dump(steps, open(sf, "w"))
    json.dump(q, open(f, "w"))
    print(
        {
            k: (
                np.round(v, 2).tolist()
                if not isinstance(v, dict)
                else {a: np.round(b, 1).tolist() for a, b in v.items()}
            )
            for k, v in q.items()
        }
    )
