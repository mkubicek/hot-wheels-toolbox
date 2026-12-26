# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Finds the place of the car in single pictures: moves the outline of the car along the line until it fits the picture.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> NEWOCC=1 uv run code/measure/friction/tracker.py

Input   work/route/crops/ (car_crops.py), geo.npz (car_line.py), par.json (shape of the car), work/clips/takeoff.json
Output  work/route/occ_<clip>.npz: which pixels are hidden by posts and rims; a printed check of the car's height
Time    about 2 minutes
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS, SCORES
from friction.car_outline import ClipCamera, car_pose, car_solids, make_lines, outline_picture

B, J = make_lines()
TIMES = {(r["clip"], r["i"]): r for r in json.load(open("clips/takeoff.json"))}
LAUNCHES_IN_CLIP = {l: len(SCORES[l].replace(" ", "")) for l in LAUNCH_SECONDS}
START_SHAPE = dict(
    L=72.0,
    W=31.0,
    n=3.4,
    hF=13.0,
    hR=15.0,
    H=22.5,
    xc0=-27.0,
    xc1=14.0,
    xr0=-16.0,
    xr1=2.0,
    lat=0.0,
    te=0.95,
    con=125.0,
    sh={l: [0.0, 0.0] for l in LAUNCH_SECONDS},
)


def car_shape():
    f = "route/par.json"
    return json.load(open(f)) if os.path.exists(f) else json.loads(json.dumps(START_SHAPE))


def visible_change(D):
    return 1 - np.exp(-np.maximum(D.astype(np.float32) - 18, 0) / 40)


def load_crop(l, i):
    z = np.load(f"route/crops/{l}_{i:02d}.npz")["D"]
    h, w = 228 if l[0] == "B" else 232, 360
    return z[:, :h, :w]


class Tracker:
    def __init__(s, l, q, V=None):
        s.l = l
        b = np.load(f"route/crops/{l}_14.npz")["box"]
        s.box = (int(b[0]), int(b[1]), 360, 228 if l[0] == "B" else 232)
        s.c = ClipCamera(l, s.box)
        s.q = q
        s.sol = car_solids([q[k] for k in ("L", "W", "n", "hF", "hR", "H", "xc0", "xc1", "xr0", "xr1")])
        s.sh = np.array(q["sh"][l])
        s.cache = {}
        s.V = V if V is not None else np.ones((s.box[3], s.box[2]), bool)

    def stat(s, x, dh=0.0):
        k = (int(round(x * 2)), int(round(dh * 4)))
        if k not in s.cache:
            C, F = car_pose(B, k[0] / 2, s.q["lat"], dh=k[1] / 4)
            s.cache[k] = outline_picture(s.c, s.sol, C, F, s.sh)
        return s.cache[k]

    def frac(s, x, dh, sw):
        n = max(1, int(np.ceil(sw / 3)))
        return np.mean([s.stat(x + a, dh).astype(np.float32) for a in (np.arange(n) + 0.5) / n * sw - sw / 2], 0) / 255

    def pred(s, x, dh, sw):
        return 1 - np.exp(-s.frac(x, dh, sw) * s.q["con"] / 40)

    def cost(s, M, x, dh, sw):
        P = s.pred(x, dh, sw)
        ys, xs = np.where(P > 0.05)
        if len(ys) == 0:
            return 1e9
        y0, y1, x0, x1 = max(ys.min() - 14, 0), ys.max() + 14, max(xs.min() - 24, 0), xs.max() + 24
        return float((np.abs(M[y0:y1, x0:x1] - P[y0:y1, x0:x1]) ** 1.5)[s.V[y0:y1, x0:x1]].sum())

    def fit(s, M, s0, v, span=24.0, free=False, x0=None):
        sw = v * s.q["te"]
        b = (0.0,)
        if x0 is None:
            c, x, y = min(
                (
                    (s.cost(M, s0 + a, h, sw), s0 + a, h)
                    for a in np.arange(-span, span + 1, 6.0)
                    for h in ((-3.0, 0.0, 3.0) if free else b)
                ),
                key=lambda q: q[0],
            )
            steps = (3.0, 1.0, 0.5)
        else:
            c, x, y = s.cost(M, x0, 0.0, sw), x0, 0.0
            steps = (1.0, 0.5)
        for st in steps:
            for _ in range(16):
                q = min(
                    (
                        (s.cost(M, x + a, y + h, sw), x + a, y + h)
                        for a, h in (
                            ((0, 0), (st, 0), (-st, 0), (0, st / 2), (0, -st / 2))
                            if free
                            else ((0, 0), (st, 0), (-st, 0))
                        )
                    ),
                    key=lambda q: q[0],
                )
                if q[1] == x and q[2] == y:
                    break
                c, x, y = q
        # parabola through the neighbours for sub-step precision
        g = [s.cost(M, x + a, y, sw) for a in (-1.5, 0, 1.5)]
        d = g[0] - 2 * g[1] + g[2]
        return c, x + (0.75 * (g[0] - g[2]) / d if d > 1e-6 and abs(g[0] - g[2]) < d else 0), y, d


place_of_angle = lambda a: float(np.interp(a, B.th, B.sth))


def expected_places(r):
    tt = np.array([r["t246"] - 7, r["t246"], r["t246"] + 5, r["t358"], r["t358"] + 6, r["tn"] - 1])
    ss = np.array(
        [
            place_of_angle(246) - 140,
            place_of_angle(246),
            place_of_angle(246) + 80,
            place_of_angle(358) - 3,
            place_of_angle(358) + 52,
            B.sd(-47),
        ]
    )
    return tt, ss


def pictures_of_launch(l, i, ks):
    z = load_crop(l, i)
    r = TIMES[(l, i)]
    tt, ss = expected_places(r)
    return [
        (
            k,
            visible_change(z[k - 50]),
            float(np.interp(k + 0.4, tt, ss)),
            float(np.interp(k + 1, tt, ss) - np.interp(k, tt, ss)),
        )
        for k in ks
        if 0 <= k - 50 < len(z)
    ]


def bend_pictures(r, a=-3, b=5):
    return list(range(int(r["t246"]) + a, int(r["t358"]) + b))


def ramp_pictures(r, a=-5, b=2):
    return list(range(int(r["tn"]) + a, int(r["tn"]) + b))


def visible_pixels(l, q):
    """pixels where a car on the line is seen (not hidden by posts, rail, rim): from the brightest change over all
    launches
    """
    f = f"route/occ_{l}.npz"
    if os.path.exists(f) and not os.environ.get("NEWOCC"):
        return np.load(f)["V"]
    h, w = (228 if l[0] == "B" else 232), 360
    mb = []
    mr = []
    for i in range(LAUNCHES_IN_CLIP[l]):
        r = TIMES[(l, i)]
        z = load_crop(l, i)
        a, b = int(r["t246"]) - 9, int(r["t358"]) + 9
        mb.append(z[max(a - 50, 0) : b - 50].max(0))
        a, b = int(r["tn"]) - 9, int(r["tn"]) + 3
        mr.append(z[a - 50 : b - 50].max(0) if b - 50 <= len(z) else np.zeros((h, w), np.uint8))
    mb, mr = np.median(np.array(mb), 0), np.median(np.array(mr), 0)
    t = Tracker(l, q)
    S1 = np.zeros((h, w), bool)
    S2 = S1.copy()
    k3 = np.ones((3, 3), np.uint8)
    for x in np.arange(100, 545, 4.0):
        S1 |= cv2.erode(t.stat(x), k3, iterations=2) > 200
    for x in np.arange(600, B.sd(-36), 3.0):
        S2 |= cv2.erode(t.stat(x), k3, iterations=2) > 200
    oc = (S1 & (mb < 70) & ~(S2 & (mr >= 55))) | (S2 & (mr < 55) & ~(S1 & (mb >= 70)))
    V = ~(cv2.dilate(oc.astype(np.uint8), k3) > 0)
    np.savez(f, V=V, mb=mb, mr=mr, S1=S1, S2=S2)
    return V


if __name__ == "__main__":
    q = car_shape()

    def job(l):
        V = visible_pixels(l, q)
        t = Tracker(l, q, V)
        R = []
        for i in range(10, LAUNCHES_IN_CLIP[l], 2):
            r = TIMES[(l, i)]
            for k, M, s0, v in pictures_of_launch(l, i, bend_pictures(r) + ramp_pictures(r)):
                c, x, y, _ = t.fit(M, s0, v, free=True)
                R.append((i, k, x, y, c, (t.pred(x, y, v) * V).sum() / max(t.pred(x, y, v).sum(), 1)))
        return l, R

    for l in LAUNCH_SECONDS:
        l, R = job(l)
        R = np.array(R)
        print(l, len(R))
        for a in range(100, 720, 30):
            k = (R[:, 2] >= a) & (R[:, 2] < a + 30)
            (k.sum() > 2) and print(
                "  s %d (%.0f deg): lift off the assumed road %.1f +- %.1f  cost %.0f  seen %.2f n=%d"
                % (
                    a + 15,
                    np.interp(a + 15, B.s, B.ang),
                    np.median(R[k, 3]),
                    R[k, 3].std(),
                    np.median(R[k, 4]),
                    np.median(R[k, 5]),
                    k.sum(),
                )
            )
