# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Smooth surfaces through the measured edges: height of the ramp and of the lower road at every place.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/smooth_surfaces.py

Input   work/jump3_photos/lips_all.txt (lip_points.py), ba_<run>.npz of the last runs
Output  heights along three lines for every run, to see how well they agree. Other scripts import ramp(), road(),
        lips().
Time    about 1 second
"""

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.edges as S2

FOLDER = "jump3_photos/"


# lip points (n, d_green, h_green, d_blue, h_blue) from lip_points.py for each pair of runs
def lips():
    out = {}
    for f in ("lips_all.txt",):
        cur = None
        for l in open(FOLDER + f):
            m = re.match(r"lip(\w+)\.pkl lip(\w+)\.pkl g:", l)
            if m:
                cur = (m[1], m[2])
                continue
            m = re.match(
                r"\s+([AB]) n\s*([+-]?\d+) green d\s+(-?[\d.]+)\+-([\d.]+) h ([\d.]+)\+-([\d.]+) \| blue d "
                r"([\d.]+)\+-([\d.]+) h ([\d.]+)\+-([\d.]+)",
                l,
            )
            if m:
                out.setdefault(cur[0 if m[1] == "A" else 1], []).append([float(m[k]) for k in (2, 3, 5, 7, 9)])
    return {k: np.array(v) for k, v in out.items()}


def points_on_edges(E, nht, ns, mn=6):
    o = []
    for n in ns:
        k = S2.NAMES.index(n)
        if nht[k] < mn:
            continue
        for f in (0.0, 0.5, 1.0):
            p = E[k, 0] + f * (E[k, 1] - E[k, 0])
            o.append((*p, n))
    return o


# edges that lie on the floor of the ramp and of the lower road
RAMP_EDGES = ["g1_near", "g1_far", "g2_near", "g2_far", "c1_b", "c1_c", "c1_e", "c1_f", "c2_c", "c2_e"]
ROAD_EDGES = ["s1_near", "s1_far", "s2_near", "s2_far", "s3_near", "s3_far", "s4_near", "j_r"]


def robust_fit(X, y, w, P=None, c=0.12, its=60):
    W = w.copy()
    P = np.zeros((X.shape[1],) * 2) if P is None else P
    for _ in range(its):
        A = X * W[:, None]
        b = np.linalg.solve(A.T @ A + P, A.T @ (y * W))
        e = y - X @ b
        W = w / np.sqrt(1 + (e / c) ** 2)
    return b, e


def ramp(run, L):
    z = np.load(FOLDER + f"ba_{run}.npz")
    p = points_on_edges(z["E"], z["npht"], RAMP_EDGES)
    d = np.array([q[0] for q in p] + list(L[:, 1]))
    h = np.array([q[1] for q in p] + list(L[:, 2]))
    n = np.array([q[2] for q in p] + list(L[:, 0]))
    w = np.r_[np.full(len(p), 1.0), np.full(len(L), 3.0)]
    B = lambda d, n: np.c_[np.ones_like(d), d / 40, (d / 40) ** 2, n / 10, (n / 10) * (d / 40), (n / 10) ** 2]
    b, e = robust_fit(B(d, n), h, w, np.diag([0, 0, 0.01, 0, 0, 0.05]))
    return (lambda d, n: B(*np.broadcast_arrays(np.asarray(d, float), np.asarray(n, float))) @ b), e, p


def road(run, L):
    z = np.load(FOLDER + f"ba_{run}.npz")
    p = points_on_edges(z["E"], z["npht"], ROAD_EDGES)
    d = np.array([q[0] for q in p] + list(L[:, 3]))
    h = np.array([q[1] for q in p] + list(L[:, 4]))
    n = np.array([q[2] for q in p] + list(L[:, 0]))
    w = np.r_[np.full(len(p), 1.0), np.full(len(L), 3.0)]
    u = lambda d: (d - 115) / 58
    B = lambda d, n: np.c_[np.ones_like(d), u(d), u(d) ** 2, u(d) ** 3, n / 10, (n / 10) * u(d), (n / 10) * u(d) ** 2]
    b, e = robust_fit(B(d, n), h, w, np.diag([0, 0, 0, 0.02, 0, 0, 0.02]))
    return (lambda d, n: B(*np.broadcast_arrays(np.asarray(d, float), np.asarray(n, float))) @ b), e, p


if __name__ == "__main__":
    L = lips()
    runs = dict(A=["I1", "F1", "C1", "C2", "Ih1", "Ih2"], B=["H1", "E1", "D1", "D2", "Hh1", "Hh2"])
    for t in "AB":
        for nm, fn, ds in (
            ("ramp", ramp, (-85, -70, -55, -40, -25, -10, -3)),
            ("road", road, (58, 70, 85, 100, 115, 130, 145, 160, 170)),
        ):
            print(t, nm)
            for r in runs[t]:
                if r not in L:
                    print("  no lips for", r)
                    continue
                f, e, p = fn(r, L[r])
                print(
                    f"  {r:4s} fit scatter {np.median(abs(e)):.3f} max {abs(e).max():.2f} | n=0: "
                    + " ".join(f"{x:.2f}" for x in np.array([f([d], [0.0])[0] for d in ds]))
                    + " | n=-12: "
                    + " ".join(f"{x:.2f}" for x in [f([d], [-12.0])[0] for d in ds])
                    + " | n=12: "
                    + " ".join(f"{x:.2f}" for x in [f([d], [12.0])[0] for d in ds])
                )
