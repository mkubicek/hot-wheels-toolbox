# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Compares seven readings of the speed on the green ramp and finds the noise of each one.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/ramp_speed.py

Input   work/route/launches.json (gather.py), nose_ramp.json, track_<clip>.json
Output  tables: spread, correlation and own noise of the readings
Time    about 1 second

How: a launch that is really faster looks faster in all readings. What only one reading shows is its own noise.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import friction_second.nose_speed as nosev
import friction_second.outline_speed as rampv

L = json.load(open("route/launches.json"))
outline, _ = rampv.fit_outline_speed(633.0, 675.0)
nose_a, _ = nosev.fit_nose_speed(-30.0, 5.0)
nose_b, _ = nosev.fit_nose_speed(-26.0, 8.0)


def all_readings():
    M = []
    for d in L:
        k = (d["clip"], d["i"])
        f = lambda x: x if x is not None and np.isfinite(x) and x > 0 else np.nan
        M.append(
            [
                f(
                    np.nanmean([nose_a.get(k, [np.nan])[0], nose_b.get(k, [np.nan])[0]])
                    if abs(nose_a.get(k, [np.nan])[0] / nose_b.get(k, [np.nan])[0] - 1) < 0.12
                    else nose_a.get(k, [np.nan])[0]
                ),
                93.0 * 0.12 / f(d["pas"]),
                0.12 / f(d["sn"]),
                f(outline.get(k, [np.nan])[0]),
                f(d.get("v495", np.nan)),
                185 * 0.12 / f((d.get("t0r") or np.nan) - (d.get("t495") or np.nan)),
                0.12 / f(d["st"]),
            ]
        )
    return np.log(np.array(M, float))


READINGS = [
    "nose edge",
    "pass",
    "old nose slope",
    "outline",
    "v at 370 deg",
    "mean speed 370deg->ramp",
    "old tail slope",
]
if __name__ == "__main__":
    X = all_readings()
    G = np.array([d["track"] + d["car"] + d["bat"] for d in L])
    T = np.array([d["track"] + d["car"] for d in L])
    med = np.nanmedian(X, 0)
    X[np.abs(X - med) > 0.45] = np.nan
    print("found:", np.isfinite(X).sum(0).tolist())
    Y = X.copy()
    for g in set(G):
        Y[G == g] -= np.nanmedian(X[G == g], 0)
    Y[np.abs(Y) > 0.2] = np.nan
    n = X.shape[1]
    C = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(n):
            q = np.isfinite(Y[:, a]) & np.isfinite(Y[:, b])
            C[a, b] = np.mean(Y[q, a] * Y[q, b]) * len(L) / (len(L) - 8)
    print("spread within groups (%):", (100 * np.sqrt(np.diag(C))).round(1).tolist())
    R_ = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    print("correlation within groups")
    [print("  %-24s" % READINGS[i], " ".join("%5.2f" % v for v in R_[i])) for i in range(n)]
    # one factor: C_ab = l_a l_b (a!=b)
    l = np.sqrt(np.maximum(np.nanmean(C - np.diag(np.diag(C)), 0), 1e-6))
    for _ in range(500):
        for a in range(n):
            o = [b for b in range(n) if b != a]
            l[a] = (C[a, o] * l[o]).sum() / (l[o] ** 2).sum()
    print(
        "true spread as seen by each (%):",
        (100 * l).round(1).tolist(),
        "own noise (%):",
        (100 * np.sqrt(np.maximum(np.diag(C) - l**2, 0))).round(1).tolist(),
    )
    print("group medians (m/s)")
    [print("  %-5s" % g, " ".join("%.3f" % v for v in np.exp(np.nanmedian(X[G == g], 0)))) for g in sorted(set(G))]
