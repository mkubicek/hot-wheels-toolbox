# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Step in the road at one joint of the upper bend, in mm (docs/RESULTS.md, chapter 1.8, "Joints in the upper bend").

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/joint_steps.py <joint> <A or B> [<half>]

Joints: 1st_blue, 2nd_blue, 3rd_blue, to_green. The highest steps up we found: +0.12 +- 0.02 mm at 1st_blue on A and
+0.16 +- 0.04 mm at to_green on B.

Input   work/photos/gap_<joint>_<track><half>.npz (joint_heights.py)
Output  work/photos/st2_<joint>_<track><half>.json and one printed line: step (+ is up) at places across the road
Time    some seconds per joint

How: the slot edges of the piece before the joint define the reference in every single photo. An edge that is higher
or lower than this reference moves with the viewing direction. The fit gives the height of the edge blocks after the
joint. The errors come from 60 random selections of the photos.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


key, tag = sys.argv[1:3]
sfx = sys.argv[3] if len(sys.argv) > 3 else ""
z = np.load(f"photos/gap_{key}_{tag}{sfx}.npz")
pictures, a, b, C, w, ids = z["al"], z["a"], z["b"], z["C"], z["w"].astype(float), z["ids"]
K = 10.0
A0, B0 = a[0] - 0.05, b[0] - 0.05
n = len(pictures)
# edges of the piece before the joint (role 0) and of the piece after it (role 1): direction, polarity (+ dark to
# bright), rough place, blocks along the edge
BL = [(-9, -6.5), (-6.5, -4), (-4, -1.5), (-1.5, 1)]
SL = [(6, 9), (9, 12), (12, 15), (15, 18.5)]


def edges_of(key):
    if key == "to_green":
        g = [(-18, -15), (-15, -12.2), (6.5, 9), (9, 12), (12, 15)]
        s = [(-10, -7), (-7, -4), (-4, -1), (-1, 2), (2, 4.3)]
        return [
            ("a", -1, -22.0, s, 0),
            ("a", 1, -15.7, s, 0),
            ("a", -1, -3.0, s, 0),
            ("a", -1, 0.4, g, 0),
            ("a", 1, 0.9, g, 1),
            ("a", 1, 0.8, s, 1),
            ("b", -1, -11.4, [(-21, -18.5), (-18.5, -16.5)], 0),
            ("b", 1, 5.0, [(-21, -18.5), (-18.5, -16.5)], 0),
            ("b", 1, 5.1, [(-2.6, -0.2)], 0),
            ("b", -1, -11.1, [(-2.6, -0.2)], 0),
        ]
    l1, l2, s1, s1b, s2 = dict(
        [
            ("1st_blue", (1.7, 2.5, -22.4, -15.4, -3.5)),
            ("2nd_blue", (4.4, 4.7, None, -16.9, -3.2)),
            ("3rd_blue", (4.2, 4.7, -23.3, -15.6, -3.6)),
        ]
    )[key]
    e = [
        ("a", 1, s1b, SL, 0),
        ("a", -1, s2, SL, 0),
        ("a", -1, -0.6, BL, 0),
        ("a", 1, 0.1, BL + SL, 1),
        ("b", -1, l1, [(-21, -18.7), (-18.7, -16.5)], 0),
        ("b", -1, l2, [(-2.7, -0.8)], 0),
    ]
    if s1 is not None:
        e.insert(0, ("a", -1, s1, SL, 0))
    return e


use = np.abs(C[:, 0] / C[:, 2]) < 1.6
med = np.median(pictures[use] / np.maximum(pictures[use].std((1, 2), keepdims=True), 1), 0)
med = gaussian_filter(med, 1.5)
GA, GB = np.gradient(med)


def find_edge(d, pol, at, blocks):
    """exact place and slant of an edge in the stacked picture"""
    q = np.concatenate([np.arange(l, h, 0.5) for l, h in blocks])
    g = (GA if d == "a" else GB) * pol
    f = lambda c, m: map_coordinates(
        g,
        [((c + m * q) - A0) * K - 0.5, (q - B0) * K - 0.5]
        if d == "a"
        else [(q - A0) * K - 0.5, ((c + m * q) - B0) * K - 0.5],
        order=1,
    ).sum()
    return max(
        (
            (f(c - m * q.mean(), m), c - m * q.mean(), m)
            for c in np.arange(at - 1.6, at + 1.61, 0.1)
            for m in np.arange(-0.16, 0.165, 0.01)
        ),
        key=lambda v: v[0],
    )[1:]


J = []
for d, pol, at, bl, role in edges_of(key):
    c, m = find_edge(d, pol, at, bl)
    J += [dict(d=d, pol=pol, c=c, m=m, lo=l, hi=h, q=(l + h) / 2, role=role) for l, h in bl]
xx = np.arange(-3, 3.001, 0.05)
edge_strength = []
for j in J:
    q = np.arange(j["lo"], j["hi"], 0.1)
    mm = j["c"] + j["m"] * q
    X = np.broadcast_to(q, (len(xx), len(q)))
    Y = xx[:, None] + mm
    co = [(Y - A0) * K - 0.5, (X - B0) * K - 0.5] if j["d"] == "a" else [(X - A0) * K - 0.5, (Y - B0) * K - 0.5]
    pr = np.array([map_coordinates(p, co, order=1).mean(1) for p in pictures])
    pr /= np.maximum(np.percentile(pictures.reshape(n, -1), 75, axis=1)[:, None], 1)
    edge_strength.append(np.gradient(gaussian_filter1d(pr, 1.6, axis=1), axis=1) * j["pol"])
    j["a"], j["b"] = (j["c"] + j["m"] * j["q"], j["q"]) if j["d"] == "a" else (j["q"], j["c"] + j["m"] * j["q"])
edge_strength = np.array(edge_strength)
a_ = np.array([j["a"] for j in J])
b_ = np.array([j["b"] for j in J])
isa = np.array([j["d"] == "a" for j in J])
role = np.array([j["role"] for j in J])
m_ = np.array([j["m"] for j in J])
nj = len(J)
ta = (C[:, 0][:, None] - a_) / C[:, 2][:, None]
tb = (C[:, 1][:, None] - b_) / C[:, 2][:, None]
t = np.where(isa, ta - m_ * tb, tb - m_ * ta)  # shift across the edge per mm of height
# the road before the joint is slightly curved, 1/mm, from the 3D model
BEND_OF_ROAD = dict(
    [("1st_blue", 0.13 / 110), ("2nd_blue", 0.50 / 102), ("3rd_blue", 0.29 / 120), ("to_green", 0.05 / 151)]
)[key]
bow = np.where(role == 0, BEND_OF_ROAD * a_**2 / 2, 0.0)
down = np.where(role == 1)[0]
nd = len(down)


def fit_heights(pos, W, idx):
    """e_j, one small distortion per photo (6 numbers), height of every edge block after the joint"""
    N = len(idx)
    I, JJ = np.meshgrid(np.arange(N), np.arange(nj), indexing="ij")
    I, JJ = I.ravel(), JJ.ravel()
    ii = np.array(idx)[I]
    ws = np.sqrt(W[ii, JJ])
    k = ws > 1e-3
    I, JJ, ii, ws = I[k], JJ[k], ii[k], ws[k]
    M = np.zeros((len(I), nj + 6 * N + nd))
    r = np.arange(len(I))
    M[r, JJ] = 1
    ma = np.where(isa[JJ], 1, -m_[JJ])
    mb = np.where(isa[JJ], -m_[JJ], 1)
    for o_, mu in ((0, ma), (3, mb)):
        M[r, nj + 6 * I + o_] = mu
        M[r, nj + 6 * I + o_ + 1] = mu * (a_[JJ] + 8) / 10
        M[r, nj + 6 * I + o_ + 2] = mu * (b_[JJ] - 4) / 10
    q = np.full(nj, -1)
    q[down] = np.arange(nd)
    dd = q[JJ] >= 0
    M[r[dd], nj + 6 * N + q[JJ][dd]] = -t[ii, JJ][dd]
    y = pos[ii, JJ] + bow[JJ] * t[ii, JJ]
    P = np.zeros((6 * N, M.shape[1]))
    P[np.arange(6 * N), nj + np.arange(6 * N)] = np.tile([1 / 0.6, 1 / 0.12, 1 / 0.12], 2 * N)
    A = np.r_[M * (ws / 0.06)[:, None], P]
    Y = np.r_[y * ws / 0.06, np.zeros(6 * N)]
    x = np.linalg.lstsq(A, Y, rcond=None)[0]
    return x, (M, r, I, JJ, ii)


base = np.sqrt(w / np.median(w)).clip(0, 1.5)[:, None] * (np.abs(t) < 1.8)
amp0 = np.array([np.percentile(edge_strength[j][:, np.abs(xx) < 1].max(1), 60) for j in range(nj)])
pred = np.zeros((n, nj))
win = 1.3
idx = list(range(n))
for it in range(7):
    pos = np.zeros((n, nj))
    W = np.zeros((n, nj))
    for j in range(nj):
        g = np.where(np.abs(xx - pred[:, j][:, None]) < win, edge_strength[j], -9)
        u = g.argmax(1).clip(1, len(xx) - 2)
        r = np.arange(n)
        d2 = edge_strength[j][r, u - 1] - 2 * edge_strength[j][r, u] + edge_strength[j][r, u + 1]
        pos[:, j] = (
            xx[u]
            + np.where(
                d2 < 0, 0.5 * (edge_strength[j][r, u - 1] - edge_strength[j][r, u + 1]) / np.where(d2 < 0, d2, -1), 0
            ).clip(-1, 1)
            * 0.05
        )
        am = edge_strength[j][r, u]
        W[:, j] = (am > 0.3 * amp0[j]) * np.minimum(am / amp0[j], 1) * (np.abs(xx[u] - pred[:, j]) < win - 0.06)
    W *= base
    rob = np.ones_like(W)
    for _ in range(4):
        x, (M, r, I, JJ, ii) = fit_heights(pos, W * rob, idx)
        fit = M @ x
        res = np.zeros((n, nj))
        res[ii, JJ] = pos[ii, JJ] + bow[JJ] * t[ii, JJ] - fit
        s = max(1.4826 * np.median(np.abs(res[ii, JJ])), 0.02)
        rob = 1 / (1 + (res / (2.5 * s)) ** 2)
    N = n
    aff = x[nj : nj + 6 * N].reshape(N, 6)
    H = np.zeros(nj)
    H[down] = x[nj + 6 * N :]
    H0 = np.where(role == 1, H, bow)
    A_ = aff[:, 0:1] + aff[:, 1:2] * (a_ + 8) / 10 + aff[:, 2:3] * (b_ - 4) / 10
    Bf = aff[:, 3:4] + aff[:, 4:5] * (a_ + 8) / 10 + aff[:, 5:6] * (b_ - 4) / 10
    pred = x[:nj] + np.where(isa, A_ - m_ * Bf, Bf - m_ * A_) - H0 * t
    win = max(win * 0.75, 0.45)
rng = np.random.default_rng(0)
bs = []
for _ in range(60):
    q = list(rng.integers(0, n, n))
    bs.append(fit_heights(pos, W * rob, q)[0][-nd:])
sd = np.std(bs, 0)
cnt = ((W * rob) > 0.15).sum(0)
# check: height of every edge before the joint against the common reference (should be 0)
chk = []
for j in np.where(role == 0)[0]:
    k = (W[:, j] * rob[:, j]) > 0.1
    y = res[:, j]
    T = -t[:, j]
    ww = (W * rob)[:, j]
    X = np.c_[np.ones(n), T] * np.sqrt(ww)[:, None]
    chk.append(float(np.linalg.lstsq(X[k], (y * np.sqrt(ww))[k], rcond=None)[0][1]) if k.sum() > 5 else np.nan)
json.dump(
    dict(
        b=b_[down].tolist(),
        h=x[-nd:].tolist(),
        sd=sd.tolist(),
        n=cnt[down].tolist(),
        scatter=float(s),
        chk=chk,
        chk_ab=[[float(a_[j]), float(b_[j])] for j in np.where(role == 0)[0]],
        boot=np.array(bs).tolist(),
        seam=[J[down[0]]["c"], J[down[0]]["m"]],
    ),
    open(f"photos/st2_{key}_{tag}{sfx}.json", "w"),
)
print(
    f"{tag}{sfx:4s} {key}: {n} photos, single edge scatter {s:.3f} mm, edges before the joint off by "
    f"{np.nanstd(chk):.3f} mm | " + " ".join(f"{bb:+.0f}:{h:+.2f}±{e:.2f}" for bb, h, e in zip(b_[down], x[-nd:], sd))
)
