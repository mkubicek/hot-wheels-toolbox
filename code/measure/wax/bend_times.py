# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""First estimate of when the car passes each place of the upper bend, from the traces.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/bend_times.py

Input   work/wax/bd/
Output  work/wax/Tbend.npz: time in real pictures for every run and place. Takes some seconds.

The final times come from place_one_camera.py and friction_per_run.py. This step only tells them where to search.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


def best_path(E, mx):
    n, m = E.shape
    B = np.full((m, n), -1e9, np.float32)
    A = np.zeros((m, n), np.int16)
    B[0] = E[:, 0]
    for t in range(1, m):
        c = np.full((mx + 1, n), -1e9, np.float32)
        for d in range(mx + 1):
            # the car only moves forward, at most mx places from one picture to the next
            c[d, d:] = B[t - 1][: n - d] - 0.004 * d
        a = c.argmax(0)
        B[t] = c[a, np.arange(n)] + E[:, t]
        A[t] = a
    i = int(B[-1].argmax())
    r = [i]
    for t in range(m - 1, 0, -1):
        i -= A[t][i]
        r.append(i)
    return np.array(r[::-1])


def passing_times(Q, g, k, mx, hw, lo=14):
    b = np.median(Q, 1, keepdims=True)
    Z = Q - b
    E = np.clip((Z - lo) / 25, -0.35, 1.0)
    tr = best_path(E, mx)
    out = np.full(len(g), np.nan)
    wid = np.full(len(g), np.nan)
    for q in range(len(g)):
        t = np.where(tr >= q)[0]
        if not len(t) or t[0] == 0:
            continue
        t0 = t[0]
        a, b_ = max(0, t0 - hw), min(len(k), t0 + hw + 1)
        w = np.clip(Z[q, a:b_], 0, None)
        mxw = w.max()
        if mxw < lo:
            continue
        # contiguous part above 40% of the peak around the strongest picture next to the track, edges interpolated
        c = a + int(np.argmax(w * np.exp(-(((np.arange(a, b_) - t0) / (0.7 * hw)) ** 2))))
        th = 0.4 * Z[q, c]
        i0 = c
        while i0 > 0 and Z[q, i0 - 1] > th:
            i0 -= 1
        i1 = c
        while i1 < len(k) - 1 and Z[q, i1 + 1] > th:
            i1 += 1
        if i0 == 0 or i1 == len(k) - 1 or i1 - i0 > 4 * hw:
            continue
        e0 = i0 - (Z[q, i0] - th) / (Z[q, i0] - Z[q, i0 - 1] + 1e-6)
        e1 = i1 + (Z[q, i1] - th) / (Z[q, i1] - Z[q, i1 + 1] + 1e-6)
        out[q] = k[0] + (e0 + e1) / 2
        wid[q] = e1 - e0
    return out, wid


if __name__ == "__main__":
    R = {}
    n = 34
    for h in (1, 2):
        X = [
            passing_times(z["S"][h], z["g"], z["k"], 12, 6) for z in (np.load(f"wax/bd/{j:02d}.npz") for j in range(n))
        ]
        R[f"T{(7, 14, 20)[h]}"] = np.array([x[0] for x in X])
        R[f"W{(7, 14, 20)[h]}"] = np.array([x[1] for x in X])
    R["g"] = np.load("wax/bd/00.npz")["g"]
    np.savez("wax/Tbend.npz", **R)
    T, W, g = R["T20"], R["W20"], R["g"]
    at = lambda x, r=9: np.nanmean(T[:, np.abs(g - x) <= r], 1)
    M = [1545, 1660, 1700, 1850, 2000, 2150, 2290, 2350, 2390]
    A = np.stack([at(m) for m in M], 1)
    print("coverage", np.isfinite(A).mean(0).round(2))
    D = np.diff(A, axis=1)
    print(
        "launch | jump2 1545-1660 | 1700-1850 | 1850-2000 | 2000-2150 | 2150-2290 | 2290-2350 | 2350-2390 | bend "
        "1700-2290 | pictures of 1/120 s"
    )
    for j in range(n):
        print("%s %2d " % ("BA"[j > 10], j), " ".join("%6.2f" % q for q in np.r_[D[j, 0], D[j, 2:], A[j, 6] - A[j, 2]]))
    b = np.r_[D[:, 0:1].T, D[:, 2:].T, (A[:, 6] - A[:, 2])[None]]
    print("before", np.nanmean(b[:, :11], 1).round(2), "sd", np.nanstd(b[:, :11], 1, ddof=1).round(2))
    print("after ", np.nanmean(b[:, 11:], 1).round(2), "sd", np.nanstd(b[:, 11:], 1, ddof=1).round(2))
