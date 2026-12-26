# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4"]
# ///
"""RESULT: second measurement of gap, drop and slopes at jump 3, same photos (in brackets in the table of 1.4).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/ramp_and_road.py

Input   work/jump3_photos_second/j_, k_, g_ files of both tracks
Output  prints for each track gap and drop at n = -12, 0, +12 mm and the slopes, then their scatter over 14 to 16 fits
        with 60% of the photos each: A gap 60.13, drop 30.33, slope at the edge -2.25 degrees; B gap 60.60, drop
        29.43, slope -1.6 degrees.
Time    about 30 seconds

The document gives 60.2, 30.25, 60.65 and 29.25: the same surfaces, but along the path of the car (a little to the
left of the middle). These four were typed in from the printed values.
"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos_second.cameras import FOLDER
from jump3_photos_second.line_fit import LineFit, brightness_steps, gap_and_drop, join_lines, place_at


def all_lines(t, al=True):
    D = join_lines(
        FOLDER + f"j_{t}.pkl",
        FOLDER + f"k_{t}.pkl",
        drop=[f"{a}{k}" for a in ("gl", "Cl") for k in range(3)] if al else (),
    )
    g = pickle.load(open(FOLDER + f"g_{t}.pkl", "rb"))
    for q in g["rec"]:
        q["pk"] = [
            brightness_steps(q["g"][j], g["o"], rel=0.4, mn=0.25) if q["free"][j] else (np.zeros(0), np.zeros(0))
            for j in range(len(q["fr"]))
        ]
    D["F"].update(g["F"])
    D["rec"] = D["rec"] + g["rec"]
    return D


def points_on_lines(o, names):
    P = []
    for f in names:
        if f in o:
            a, b = o[f]
            P += [a + (b - a) * u for u in (0.15, 0.5, 0.85)]
    return np.array(P)


RAMP_LINES = ["Gt", "R1a", "R1b", "R2a", "R2b", "c1a", "c1b", "c1c", "c1d", "c2a", "c2b", "c2c"]
ROAD_LINES = ["Bt", "S1a", "S1b", "S2a", "S2b", "S3a", "S3b"]


def fit_surface(P, d0, sc, full=True):
    x = (P[:, 0] - d0) / sc
    y = P[:, 2] / 10
    A = np.stack([np.ones(len(x)), x, x * x, y, x * y] + ([y * y] if full else []), 1)
    w = np.ones(len(x))
    for _ in range(15):
        c = np.linalg.lstsq(A * w[:, None], P[:, 1] * w, rcond=None)[0]
        r = P[:, 1] - A @ c
        w = 1 / (1 + (r / 0.25) ** 2)
    return c, r


def height(c, d, n, d0, sc):
    x = (d - d0) / sc
    y = n / 10
    return c[0] + c[1] * x + c[2] * x * x + c[3] * y + c[4] * x * y + (c[5] * y * y if len(c) > 5 else 0)


def slope(c, d, n, d0, sc):
    x = (d - d0) / sc
    y = n / 10
    return np.degrees(np.arctan((c[1] + 2 * c[2] * x + c[4] * y) / sc))


def cross(c, d, n, d0, sc):
    x = (d - d0) / sc
    y = n / 10
    return np.degrees(np.arctan((c[3] + c[4] * x + (2 * c[5] * y if len(c) > 5 else 0)) / 10))


def key_numbers(o, t):
    lipd = lambda n: place_at(o["Gt"], n)[0]
    bd = lambda n: place_at(o["Bt"], n)[0]
    P = points_on_lines(o, RAMP_LINES)
    c, r = fit_surface(P, 0, 40.0)
    Q = points_on_lines(o, ROAD_LINES)
    e, q = fit_surface(Q, 115, 58.0)
    L = gap_and_drop(o)
    out = {}
    out["gap"] = L[:, 0]
    out["drop"] = L[:, 1]
    out["ramp rms"] = np.sqrt(np.mean(r**2))
    out["road rms"] = np.sqrt(np.mean(q**2))
    g = lipd(0)
    out["ramp slope at lip/-20/-45/-80"] = np.array([slope(c, x, 0, 0, 40.0) for x in (g, -20, -45, -80)])
    hl = height(c, g, 0, 0, 40.0)
    out["ramp mean slope from -45, from -80"] = np.array(
        [np.degrees(np.arctan((hl - height(c, x, 0, 0, 40.0)) / (g - x))) for x in (-45, -80)]
    )
    out["ramp cross at lip/-45/-80"] = np.array([cross(c, x, 0, 0, 40.0) for x in (g, -45, -80)])
    b = bd(0)
    hb = height(e, b, 0, 115, 58.0)
    out["road mean slope to slot 1 (n 0, -8)"] = np.array(
        [
            np.degrees(np.arctan((height(e, 117.5, 0, 115, 58.0) - hb) / (117.5 - b))),
            np.degrees(np.arctan((height(e, 117, -8, 115, 58.0) - height(e, b, -8, 115, 58.0)) / (117 - b))),
        ]
    )
    out["road slope at edge/90/117/150"] = np.array([slope(e, x, 0, 115, 58.0) for x in (b, 90, 117, 150)])
    out["road cross at edge/117/150"] = np.array([cross(e, x, 0, 115, 58.0) for x in (b, 117, 150)])
    out["road h at 117,150 n0"] = np.array([height(e, 117.0, 0, 115, 58.0), height(e, 150.0, 0, 115, 58.0)])
    out["lip h green, blue"] = np.array([place_at(o["Gt"], 0)[1], place_at(o["Bt"], 0)[1]])
    out["lip d green, blue"] = np.array([g, b])
    return out, c, e


if __name__ == "__main__":
    Ds = {t: all_lines(t) for t in "AB"}
    s = LineFit(Ds)
    s.run(w0=1.4)
    R = {}
    for t in "AB":
        o = s.lines(t)
        N, c, e = key_numbers(o, t)
        R[t] = N
        print("track", t)
        [print("   ", k, np.round(v, 2)) for k, v in N.items()]
        for f in ("c1a", "c1b", "c1c", "c1d", "c2a", "c2b", "c2c"):
            if (t, f) in s.col:
                q = [z for z in s.rec if z["f"] == f and z["t"] == t and z["fin"]]
                m = (o[f][0] + o[f][1]) / 2
                print(
                    f"      {f} photos {len(q)} middle {m.round(2)}  against the smooth surface "
                    f"{m[1] - height(c, m[0], m[2], 0, 40.0):+.2f}"
                )
    keys = list(s.ph)
    rng = np.random.default_rng(3)
    B = []
    for _ in range(16):
        ch = set(keys[k] for k in rng.choice(len(keys), int(0.6 * len(keys)), replace=False))
        z = LineFit(Ds, photos=ch)
        z.run(its=10, w0=0.9)
        try:
            B.append({t: key_numbers(z.lines(t), t)[0] for t in "AB"})
        except Exception as ex:
            print("skip", ex)
    print(len(B), "resamples of 60% of the photos: sd")
    for k in R["A"]:
        a = np.array([b["A"][k] for b in B])
        c = np.array([b["B"][k] for b in B])
        print(
            "  ",
            k,
            "A",
            np.round(a.std(0), 2),
            "B",
            np.round(c.std(0), 2),
            "B-A",
            np.round((c - a).mean(0), 2),
            "+-",
            np.round((c - a).std(0), 2),
        )
