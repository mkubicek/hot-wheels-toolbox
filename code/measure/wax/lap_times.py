# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""When the car passes the launch ramp, the loop, the lower road and the return road, for every run.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/lap_times.py

Input   work/wax/sm/
Output  work/wax/Tlap.npz: time in real pictures for every run and place. Takes some seconds.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.bend_times import best_path

times = []
for j in range(34):
    z = np.load(f"wax/sm/{j:02d}.npz")
    Q, g, k = z["S"], z["g"], z["k"]
    Q = Q - np.median(Q, 1, keepdims=True)
    out = np.full(len(g), np.nan)
    # start: strongest straight trace on the launch ramp (s 60..380) with speed 2..4 m/s
    best = (-1, 0, 0)
    m = np.where((g >= 60) & (g <= 380))[0]
    for t0 in range(0, 90):
        for v in np.arange(16, 36, 0.5):
            t = t0 + (g[m] - 60) / v
            i = np.round(t).astype(int)
            if i[-1] >= Q.shape[1]:
                continue
            q = np.clip(Q[m, i], 0, 40).mean()
            if q > best[0]:
                best = (q, t0, v)
    q, t0, v = best
    lin = lambda x: t0 + (x - 60) / v
    for a in np.where((g >= 20) & (g <= 720))[0]:
        c = lin(g[a]) if g[a] <= 560 else lin(560) + (g[a] - 560) / v * 1.02
        w0 = max(0, int(c) - 5)
        w1 = int(c) + 7
        w = np.clip(Q[a, w0:w1], 0, 60)
        if w.max() < 9:
            continue
        p = w0 + int(w.argmax())
        th = 0.4 * Q[a, p]
        i0 = i1 = p
        while i0 > 0 and Q[a, i0 - 1] > th:
            i0 -= 1
        while i1 < Q.shape[1] - 1 and Q[a, i1 + 1] > th:
            i1 += 1
        if i1 - i0 > 9:
            continue
        out[a] = (
            k[0]
            + (
                i0
                - (Q[a, i0] - th) / (Q[a, i0] - Q[a, i0 - 1] + 1e-6)
                + i1
                + (Q[a, i1] - th) / (Q[a, i1] - Q[a, i1 + 1] + 1e-6)
            )
            / 2
        )
    # return road: monotone track from s=3320 on
    m = np.where(g >= 3300)[0]
    a0 = int(t0 + 170)
    E = np.clip((Q[m][:, a0:] - 6) / 12, -0.35, 1.0)
    if E.shape[1] > 40:
        tr = best_path(E, 8)
        for b, a in enumerate(m):
            t = np.where(tr >= b)[0]
            if not len(t) or t[0] == 0 or t[0] >= E.shape[1] - 2:
                continue
            c = a0 + t[0]
            w0, w1 = max(0, c - 9), min(Q.shape[1], c + 10)
            w = np.clip(Q[a, w0:w1], 0, 60)
            if w.max() < 9:
                continue
            out[a] = k[0] + w0 + (w * np.arange(len(w))).sum() / w.sum()
    times.append(out)
times = np.array(times)
np.savez("wax/Tlap.npz", T=times, g=g)
