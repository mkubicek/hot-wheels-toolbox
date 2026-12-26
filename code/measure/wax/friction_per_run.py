# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""RESULT: friction on the wall of the upper bend and passing times for every run of the wax test.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/friction_per_run.py

Input   work/wax/f4/, data/render/typical_run_B.csv
Output  work/wax/final_0.npz and final_1.npz (the two cameras): T = passing times in ms every 10 mm, std = speed at
        the start, friction, error. The other fits are tests: another rolling loss (a0_0, a0_9), another piece (short,
        long). Takes about 1 minute.

A smooth curve goes through the places of every run. Then speed at the start and friction are fitted to its passing
times: v dv/ds = -friction v^2 / R - a0 - g dh/ds, with a0 = 0.3 m/s2 for rolling.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.bend_curvature import curvature, place, slope


def smooth_curve(j, c, a=1470.0, b=2480.0):
    z = np.load(f"wax/f4/{j:02d}_{c}.npz")
    m = (z["s"] > a) & (z["s"] < b) & (z["q"] > 0.12)
    k, s, q = z["k"][m], z["s"][m], z["q"][m]
    o = np.argsort(k)
    k, s, q = k[o], s[o], q[o]
    for _ in range(4):
        # one knot every nine pictures
        kn = np.arange(k[0] + 9, k[-1] - 7, 9.0)
        kn = np.array([u for u in kn if ((k > u - 9) & (k < u)).sum() >= 3 and ((k > u) & (k < u + 9)).sum() >= 3])
        f = LSQUnivariateSpline(k, s, kn, w=np.clip(q, 0.2, 1), k=3)
        r = s - f(k)
        sd = 1.48 * np.median(np.abs(r)) + 0.3
        ok = np.abs(r) < 4 * sd
        if ok.all():
            break
        k, s, q = k[ok], s[ok], q[ok]
    return f, k, s, r[ok]


def passing_times(f, k, X):
    t = np.arange(k[0], k[-1] + 0.001, 0.02)
    y = np.maximum.accumulate(f(t))
    return np.interp(X, y, t, left=np.nan, right=np.nan)


PLACES = np.arange(1740, 2381, 10.0)


def simulate(v0, mu, a0, a, b):
    m = (place >= a) & (place <= b)
    K = curvature[m] * 1000
    G = slope[m]
    X = place[m]
    E = v0 * v0 / 2
    T = [0.0]
    v = v0
    for q in range(1, len(X)):
        E = E * np.exp(-2 * mu * K[q] * 0.002) - (a0 + 9.81 * G[q]) * 0.002
        u = np.sqrt(max(2 * E, 1e-4))
        T.append(T[-1] + 4 / (u + v))
        v = u
    return X, np.array(T), v


def fit_friction(t, a0=0.3, a=1760, b=2300):
    m = (PLACES >= a) & (PLACES <= b) & (np.abs((PLACES - a) % 20) < 1)
    o = PLACES[m]
    y = t[m] - t[m][0]
    F = lambda q: np.interp(o, *simulate(q[0], q[1], a0, a, b)[:2]) + q[2] - y
    r = least_squares(F, [3.0, 0.25, 0.0])
    return r.x[0], r.x[1], np.std(r.fun)


if __name__ == "__main__":
    for c in (0, 1):
        TT = []
        sc = []
        for j in range(33):
            f, k, s, r = smooth_curve(j, c)
            TT.append(passing_times(f, k, PLACES) / 0.11998)
            sc.append(np.std(r))
        TT = np.array(TT)
        fits = dict(
            std=(0.3, 1760, 2300),
            a0_0=(0.0, 1760, 2300),
            a0_9=(0.9, 1760, 2300),
            short=(0.3, 1800, 2300),
            long=(0.3, 1760, 2360),
        )
        M = {n: np.array([fit_friction(t, *z) for t in TT]) for n, z in fits.items()}
        np.savez(f"wax/final_{c}.npz", T=TT, g=PLACES, sc=np.array(sc), **M)
        print("camera", c, "done, scatter of single pictures %.1f mm" % np.median(sc))
