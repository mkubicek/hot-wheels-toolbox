# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""When the car passes each place of the route, launch by launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/speed_curves/passing_times.py

Input   work/speed_curves/route.npz and st/, data/render/typical_run_A.csv and typical_run_B.csv
Output  work/speed_curves/pas/<launch>.npz: A = places every 6 mm, z = time in real pictures (empty where the car is not
        seen). Takes about 1 minute.

Three steps: the timing of a typical run is shifted and stretched until it lies on the bright line of the car; then the
best path in a corridor around it; then the centre of the bright spot at every place.
"""

import glob
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates as mc
from scipy.ndimage import uniform_filter1d as uf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from speed_curves.cameras_and_route import typical_run

z = np.load("speed_curves/route.npz")
s = z["s"]
STEP = 2.0
EDGE = 2363.0


def typical_times(T):
    """places of the typical run on this track and their times in real pictures"""
    t, S, _, _ = typical_run(T)
    q = np.r_[True, np.diff(S) > 1e-3]
    return S[q], t[q] * 120


SA, tA = typical_times("A")
SB, tB = typical_times("B")
TYPICAL_B = np.interp(s, SB, tB)
TYPICAL_A = np.interp(s, SA, tA)
k = s > EDGE + 20
TYPICAL_A[k] = np.interp(EDGE + 20, SA, tA) + (TYPICAL_B[k] - np.interp(EDGE + 20, s, TYPICAL_B))
PLACES = np.arange(60, EDGE + 20, 6.0)
PLACE_INDEX = np.searchsorted(s, PLACES)
# the strips start 1.6 s of the video = 38 real pictures before the launch
FIRST_PICTURE = 38


def car_contrast(f):
    v = np.load(f)["v"].astype(np.float32)
    n = min(len(v), 470)
    bg = np.median(v[:n], 0)
    d = np.minimum(np.abs(v[:n] - bg).sum(-1).max(1), 160.0)
    w = lambda mm: int(mm / STEP) | 1
    inn = uf(d, w(36), axis=1, mode="nearest")
    q = uf(d, w(24), axis=1, mode="nearest")
    fl = 0.5 * (np.roll(q, w(56), 1) + np.roll(q, -w(56), 1))
    return np.clip((inn - fl) / 50.0, -0.4, 1.0)


def time_one_launch(f):
    key = os.path.basename(f)[:-4]
    T = (TYPICAL_A if key[0] == "A" else TYPICAL_B)[PLACE_INDEX]
    C = car_contrast(f)
    Ca = C[:, PLACE_INDEX]
    best = (-9,)
    X = np.arange(len(PLACES))
    g = np.clip((PLACES - 540) / (EDGE - 540), 0, 1)
    for r in np.arange(0.80, 1.17, 0.02):
        for e in np.arange(-0.12, 0.35, 0.02):
            t = T * r + e * g * T
            m = np.array([Ca[np.clip(np.round(t + t0).astype(int), 0, len(C) - 1), X].mean() for t0 in range(5, 95)])
            j = int(m.argmax())
            if m[j] > best[0]:
                best = (m[j], 5 + j, r, e)
    _, t0, r, e = best
    base = t0 + T * r + e * g * T
    D = np.arange(-9, 9.01, 0.5)
    K = mc(Ca, [(base[:, None] + D[None]).ravel(), np.repeat(X, len(D))], order=1, mode="nearest").reshape(
        len(PLACES), len(D)
    )
    # the deviation from the typical run may only change slowly from place to place
    pen = 0.55 * np.abs(D[:, None] - D[None])
    pen = pen + (np.abs(D[:, None] - D[None]) > 1.01) * 9
    b = K[0].copy()
    P = np.zeros(K.shape, int)
    for i in range(1, len(PLACES)):
        c = b[None] - pen * 0.35
        j = c.argmax(1)
        P[i] = j
        b = c[np.arange(len(D)), j] + K[i]
    j = int(b.argmax())
    dv = np.empty(len(PLACES))
    for i in range(len(PLACES) - 1, -1, -1):
        dv[i] = D[j]
        j = P[i][j]
    t1 = base + dv
    v = 6 / np.maximum(np.gradient(t1), 0.05)
    half = np.clip(30 / np.maximum(v, 1), 1.2, 7.0)
    zc = np.full(len(PLACES), np.nan)
    st = np.zeros(len(PLACES))
    for i in range(len(PLACES)):
        u = np.arange(t1[i] - half[i] - 1.5, t1[i] + half[i] + 1.6, 0.25)
        c = mc(Ca[:, i], [u], order=1, mode="nearest")
        c0 = np.clip(c - 0.12, 0, None)
        st[i] = c.max()
        if c0.sum() > 0.5 and c.max() > 0.35:
            for _ in range(3):
                m = (c0 * u).sum() / c0.sum()
                w = np.abs(u - m) < half[i] + 1.0
                c0 = np.where(w, c0, 0)
            zc[i] = m
    np.savez(
        f"speed_curves/pas/{key}.npz",
        A=PLACES,
        z=zc - FIRST_PICTURE,
        t1=t1 - FIRST_PICTURE,
        st=st,
        base=base - FIRST_PICTURE,
        par=np.array(best),
    )
    return (
        key,
        "%.2f start %d stretch %.2f late %.2f" % best,
        "seen %.0f%%" % (100 * np.isfinite(zc).mean()),
        "edge at %.1f" % (t1[-4] - t0),
    )


if __name__ == "__main__":
    F = sorted(glob.glob("speed_curves/st/*.npz"))
    if len(sys.argv) > 1:
        F = [f"speed_curves/st/{a}.npz" for a in sys.argv[1:]]
    with Pool(2) as p:
        for q in p.imap(time_one_launch, F):
            print(*q, flush=True)
