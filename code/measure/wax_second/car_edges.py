# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Front and rear end of the visible car along its way, for every real picture and run.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/car_edges.py

Input   work/wax_second/timer/kym/
Output  work/wax_second/timer/edges.npz: Kc<run>, Kr<run> = two measures, each [picture] (rear, front, middle) in pixels
        of way. Takes some seconds.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax_second.run_pictures import FOLDER

warnings.simplefilter("ignore")
# picture (counted from the start of the run) in which the car leaves jump 2; printed by mean_way.py, one earlier here,
# the last one read by eye
START = [
    37, 37, 37, 38, 39, 39, 38, 40, 39, 34, 38, 36, 38, 45, 45, 38, 40,
    41, 40, 41, 38, 41, 43, 45, 44, 42, 38, 40, 43, 40, 43, 39, 41, 32,
]  # fmt: skip
START = [s - 1 for s in START]


def level(key):
    """median over the runs of the highest value at every place: this counts as "car fully there" """
    Ms = []
    for r in range(33):
        K = np.load(FOLDER + f"kym/k{r:02d}.npz")[key]
        Ms.append(gaussian_filter1d(K, 2, axis=1)[8:].max(0))
    return np.median(Ms, axis=0)


def find_edges(r, key, M, f=0.5, sm=2.0):
    z = np.load(FOLDER + f"kym/k{r:02d}.npz")
    K = gaussian_filter1d(z[key], sm, axis=1)
    c0 = int(z["c0"])
    Kq = gaussian_filter1d(z["Kq"], sm, axis=1)
    Mq = LEVEL_KQ
    P = K / np.maximum(M, 1)
    Pq = Kq / np.maximum(Mq, 1)
    nt, ns = P.shape
    # rough centre: follow the ridge of Pq from the entry on
    s = np.arange(ns)
    out = np.full((nt, 3), np.nan)
    st = START[r]
    cen = None
    vel = 28
    for t in range(st - c0, nt):
        lo, hi = (0, 170) if cen is None else (cen + 5, cen + 75)
        lo = int(max(0, lo))
        hi = int(min(ns, hi))
        if cen is None:
            w = np.clip(Pq[t, lo:hi] - 0.25, 0, 1)
            cc = (w * s[lo:hi]).sum() / max(w.sum(), 1e-9)
        else:
            pred = cen + vel
            lo = int(max(0, pred - 75))
            hi = int(min(ns, pred + 75))
            w = np.clip(Pq[t, lo:hi] - 0.25, 0, 1)
            if w.sum() < 3:
                break
            cc = (w * s[lo:hi]).sum() / w.sum()
        # connected region (gaps up to 10 px) around cc in P
        g = P[t] >= f
        i = int(round(cc))
        if not g[max(0, i - 20) : i + 21].any():
            vel = 28 if cen is None else np.clip(cc - cen, 8, 45)
            cen = cc
            out[t, 2] = cc
            if cen > 1200:
                break
            continue
        k = (
            i
            + np.argmin(
                np.where(g[max(0, i - 20) : i + 21], np.abs(np.arange(max(0, i - 20), min(ns, i + 21)) - i), 999)
            )
            - (i - max(0, i - 20))
        )
        a = k
        while a > 0:
            if g[a - 1]:
                a -= 1
                continue
            b = a - 1
            while b > 0 and a - b <= 12 and not g[b]:
                b -= 1
            if g[b] and a - b <= 12:
                a = b
            else:
                break
        e = k
        while e < ns - 1:
            if g[e + 1]:
                e += 1
                continue
            b = e + 1
            while b < ns - 1 and b - e <= 12 and not g[b]:
                b += 1
            if g[b] and b - e <= 12:
                e = b
            else:
                break
        rear = a - (P[t, a] - f) / (P[t, a] - P[t, a - 1]) if a > 0 else np.nan
        front = e + (P[t, e] - f) / (P[t, e] - P[t, e + 1]) if e < ns - 1 else np.nan
        out[t] = (rear, front, cc)
        vel = 28 if cen is None else np.clip(cc - cen, 8, 45)
        cen = cc
        if cen > 1200:
            break
    return out, c0


LEVEL_KQ = level("Kq")


# red measure: road wobble in the first pictures disturbs the level, so take the level from the pictures with the car
# near
def level_near(key):
    Ms = []
    for r in range(33):
        z = np.load(FOLDER + f"kym/k{r:02d}.npz")
        K = gaussian_filter1d(z[key], 2, axis=1)
        q = gaussian_filter1d(z["Kq"], 2, axis=1)
        near = gaussian_filter1d((q > 0.5 * LEVEL_KQ).astype(float), 12, axis=1) > 0.3
        Ms.append(np.where(near, K, 0)[8:].max(0))
    return np.median(Ms, axis=0)


if __name__ == "__main__":
    res = {}
    for k in ("Kr", "Kc"):
        lv = gaussian_filter1d(level_near(k), 3)
        for r in range(34):
            res[f"{k}{r}"], c0 = find_edges(r, k, lv)
    np.savez(FOLDER + "edges.npz", c0=c0, **res)
    print("runs", len(res) // 2, "pictures per run", len(res["Kc0"]))
