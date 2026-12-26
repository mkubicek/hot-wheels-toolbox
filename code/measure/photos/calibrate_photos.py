# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Exact position, focus and lens shift of every photo: a bundle adjustment of its own.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/calibrate_photos.py <A or B> <name> [<first> <step>]

The runs we used:
    calibrate_photos.py A A       calibrate_photos.py B B          all photos
    calibrate_photos.py A A1 0 2  calibrate_photos.py A A2 1 2     every second photo: two independent halves,
    calibrate_photos.py B B1 0 2  calibrate_photos.py B B2 1 2     to see how much a result depends on the photos

Input   work/photos/pf<track>/, pmatch_<track>.npz, <track>_poses.json
Output  work/photos/cal_<name>.json: calibrated cameras, used by all fine measurements in the photos
        work/photos/pm_<name>.npz: the 3D points (25,669 on A, 11,827 on B)
Time    10 seconds to 1 minute per run

How: matches are joined to tracks of points seen in three or more photos. Then all camera positions, one focus and one
lens shift per photo, two lens bends and all 3D points are changed together until every point lies where the photos
show it (Levenberg-Marquardt with a robust weight, points eliminated by the Schur complement). At the end the result is
moved back onto the old camera positions, so size and frame of the toy stay the same.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


track, name = sys.argv[1:3]
poses = json.load(open(f"photos/{track}_poses.json"))
ids = sorted(poses)
if len(sys.argv) > 3:
    a, b = int(sys.argv[3]), int(sys.argv[4])
    ids = ids[a::b]
t0 = time.time()
F = [np.load(f"photos/pf{track}/{i}.npz") for i in ids]
xy = [f["xy"].astype(float) for f in F]
size = [f["size"].astype(float) for f in F]
T = np.array([poses[i] for i in ids])
R0 = T[:, :, :3].copy()
C = -np.einsum("nji,nj->ni", R0, T[:, :, 3])
FOCAL = 26 / 43.2666 * 5040 * 1.0192
MIDDLE = np.array([1512.0, 2016.0])
n = len(ids)
toy_middle = np.array([-95.0, 200, -35])
z = np.load(f"photos/pmatch_{track}.npz")
allid = list(z["ids"])
where = {i: k for k, i in enumerate(ids)}
loc = np.array([where.get(i, -1) for i in allid])
pr_ = loc[z["pairs"]]
q = z["q"]
ok = (pr_[q] >= 0).all(1)
q = q[ok]
base = np.r_[0, np.cumsum([len(x) for x in xy])]
e1 = base[pr_[q, 0]] + z["a"][ok]
e2 = base[pr_[q, 1]] + z["b"][ok]
N = base[-1]
print(f"{name}: {n} photos, {(pr_ >= 0).all(1).sum()} pairs, {len(e1)} matches", flush=True)
nc, lab = connected_components(sp.coo_matrix((np.ones(len(e1)), (e1, e2)), (N, N)), directed=False)
cnt = np.bincount(lab)
used = np.where(cnt[lab] >= 3)[0]
img = np.searchsorted(base, used, side="right") - 1
L = lab[used]
key = L.astype(np.int64) * n + img
u, c = np.unique(key, return_counts=True)
bad = np.unique(u[c > 1] // n)
keep = ~np.isin(L, bad)
used, img, L = used[keep], img[keep], L[keep]
u, pid = np.unique(L, return_inverse=True)
XY = np.concatenate(xy)[used]
SZ = np.concatenate(size)[used]
print("tracks", len(u), "dropped as contradictory", len(bad))
# camera: rotation, position, focus (log), lens shift (2); all photos together: bend k1,k2
P = dict(R=R0.copy(), C=C.copy(), g=np.zeros(n), s=np.zeros((n, 2)), k=np.array([0.0102, 0.0]))


def points_from_rays(P, img, pid, m, w):
    q = (XY[act] - MIDDLE - P["s"][img]) / (FOCAL * np.exp(P["g"][img]))[:, None]
    r = (q**2).sum(1)
    for _ in range(5):
        r = ((q / (1 + P["k"][0] * r + P["k"][1] * r * r)[:, None]) ** 2).sum(1)
    q = q / (1 + P["k"][0] * r + P["k"][1] * r * r)[:, None]
    d = np.einsum("nji,nj->ni", P["R"][img], np.c_[q, np.ones(len(q))])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    M = (np.eye(3) - d[:, :, None] * d[:, None]) * w[:, None, None]
    A = np.zeros((m, 3, 3))
    b = np.zeros((m, 3))
    np.add.at(A, pid, M)
    np.add.at(b, pid, np.einsum("nij,nj->ni", M, P["C"][img]))
    return np.linalg.solve(A + 1e-12 * np.eye(3), b[..., None])[..., 0]


def picture_errors(P, X, img, pid, J=False):
    d = X[pid] - P["C"][img]
    Y = np.einsum("nij,nj->ni", P["R"][img], d)
    z = Y[:, 2]
    a = Y[:, :2] / z[:, None]
    r = (a**2).sum(1)
    k1, k2 = P["k"]
    q = 1 + k1 * r + k2 * r * r
    f = FOCAL * np.exp(P["g"][img])
    e = a * q[:, None] * f[:, None] + MIDDLE + P["s"][img] - XY[act]
    if not J:
        return e, z
    dq = k1 + 2 * k2 * r
    Da = (q[:, None, None] * np.eye(2) + 2 * dq[:, None, None] * a[:, :, None] * a[:, None]) * f[:, None, None]
    Pz = np.zeros((len(z), 2, 3))
    Pz[:, 0, 0] = Pz[:, 1, 1] = 1 / z
    Pz[:, :, 2] = -a / z[:, None]
    DY = Da @ Pz
    Jx = DY @ P["R"][img]
    sk = np.zeros((len(z), 3, 3))
    sk[:, 0, 1] = -Y[:, 2]
    sk[:, 0, 2] = Y[:, 1]
    sk[:, 1, 0] = Y[:, 2]
    sk[:, 1, 2] = -Y[:, 0]
    sk[:, 2, 0] = -Y[:, 1]
    sk[:, 2, 1] = Y[:, 0]
    Jr = -DY @ sk
    Jc = np.concatenate([Jr, -Jx, (a * q[:, None] * f[:, None])[:, :, None], np.tile(np.eye(2), (len(z), 1, 1))], 2)
    Jg = np.stack([a * (r * f)[:, None], a * (r * r * f)[:, None]], 2)
    return e, z, Jc, Jx, Jg


act = np.arange(len(used))
m = len(u)
X = points_from_rays(P, img, pid, m, 1 / np.maximum(np.linalg.norm(P["C"][img] - toy_middle, axis=1), 100) ** 2)


def drop_bad_points(P, X, img, pid, act, lim):
    e, z = picture_errors(P, X, img, pid)
    r = np.linalg.norm(e, axis=1)
    d = X[pid] - P["C"][img]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ok = (r < lim * np.maximum(1, SZ[act] / 6) ** 0.5) & (z > 40)
    mean = np.zeros((len(X), 3))
    np.add.at(mean, pid[ok], d[ok])
    cn = np.bincount(pid[ok], minlength=len(X))
    spread = np.zeros(len(X))
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    np.maximum.at(spread, pid[ok], np.degrees(np.arccos(np.clip((d * mean[pid]).sum(1)[ok], -1, 1))))
    good = (cn >= 3) & (spread > 3.0)
    ok &= good[pid]
    nid = -np.ones(len(X), int)
    nid[good] = np.arange(good.sum())
    return X[good], img[ok], nid[pid[ok]], act[ok]


X, img, pid, act = drop_bad_points(P, X, img, pid, act, 40.0)
damping = 1e-3
# how far a photo may move from its start: 0.02 rad, 12 mm, 2% focus, 14 pixels lens shift
stiffness = np.r_[np.full(3, 1 / 0.02), np.full(3, 1 / 12.0), 1 / 0.02, np.full(2, 1 / 14.0)]
ref = dict(R=P["R"].copy(), C=P["C"].copy())


def one_step(P, X, damping):
    e, z, Jc, Jx, Jg = picture_errors(P, X, img, pid, True)
    s = np.maximum(1.0, SZ[act] / 6)
    r = np.linalg.norm(e, axis=1) / s
    sc = max(np.median(r) * 1.2, 0.25)
    w = 1 / (1 + (r / (2.2 * sc)) ** 2) / s**2 / sc**2
    m = len(X)
    o = len(e)
    sw = np.sqrt(w)[:, None]
    V = np.zeros((m, 3, 3))
    np.add.at(V, pid, np.einsum("nki,nkj,n->nij", Jx, Jx, w))
    V[:, range(3), range(3)] *= 1 + damping
    V[:, range(3), range(3)] += 1e-9
    Vi = np.linalg.inv(V)
    gp = np.zeros((m, 3))
    np.add.at(gp, pid, np.einsum("nki,nk,n->ni", Jx, e, w))
    D = 9 * n + 2
    ri = np.repeat(np.arange(2 * o), 9)
    ci = (img[:, None, None] * 9 + np.arange(9)[None, None]).repeat(2, 1).ravel()
    Jcs = sp.csr_matrix(((Jc * sw[:, None]).ravel(), (ri, ci)), (2 * o, D))
    Jgs = sp.csr_matrix(
        ((Jg * sw[:, None]).ravel(), (np.repeat(np.arange(2 * o), 2), np.tile([D - 2, D - 1], 2 * o))), (2 * o, D)
    )
    Ja = Jcs + Jgs
    Jps = sp.csr_matrix(
        (
            (Jx * sw[:, None]).ravel(),
            (np.repeat(np.arange(2 * o), 3), (pid[:, None, None] * 3 + np.arange(3)[None, None]).repeat(2, 1).ravel()),
        ),
        (2 * o, 3 * m),
    )
    ew = (e * sw).ravel()
    H = (Ja.T @ Ja).toarray()
    gc = Ja.T @ ew
    prior = np.r_[np.tile(stiffness**2, n), 0, 0]
    dev = np.zeros(D)
    dev[: 9 * n].reshape(n, 9)[:, 6] = P["g"]
    dev[: 9 * n].reshape(n, 9)[:, 7:] = P["s"]
    H[range(D), range(D)] += prior
    gc = gc + prior * dev
    H[range(D), range(D)] *= 1 + damping
    W = Ja.T @ Jps
    Vb = sp.bsr_matrix((Vi, np.arange(m), np.arange(m + 1)), (3 * m, 3 * m))
    WV = W @ Vb
    S = H - (WV @ W.T).toarray()
    g = gc - WV @ gp.ravel()
    x = -np.linalg.solve(S, g)
    dp = -(Vb @ (gp.ravel() + W.T @ x)).reshape(m, 3)
    xc = x[: 9 * n].reshape(n, 9)
    Q = dict(
        R=Ro.from_rotvec(xc[:, :3]).as_matrix() @ P["R"],
        C=P["C"] + xc[:, 3:6],
        g=P["g"] + xc[:, 6],
        s=P["s"] + xc[:, 7:],
        k=P["k"] + x[-2:],
    )
    return Q, X + dp, float((np.log1p((r / (2.2 * sc)) ** 2)).sum()), sc, Vi


for it in range(26):
    if it % 6 == 0:
        print("  round", it, len(X), "points %.0f s" % (time.time() - t0), flush=True)
    Q, Y, cost, sc, Vi = one_step(P, X, damping)
    e, z = picture_errors(Q, Y, img, pid)
    r = np.linalg.norm(e, axis=1) / np.maximum(1.0, SZ[act] / 6)
    new = float(np.log1p((r / (2.2 * sc)) ** 2).sum())
    if new < cost:
        P, X = Q, Y
        damping = max(damping / 6, 1e-7)
        gain = (cost - new) / cost
    else:
        damping *= 20
        gain = 1
    if it in (5, 9, 13):
        X, img, pid, act = drop_bad_points(P, X, img, pid, act, {5: 14.0, 9: 7.0, 13: 4.5}[it])
    if it > 16 and gain < 1e-4:
        break
e, z = picture_errors(P, X, img, pid)
r = np.linalg.norm(e, axis=1)
Q, Y, cost, sc, Vi = one_step(P, X, 1e-9)
sig = np.sqrt(np.maximum(np.einsum("nii->ni", Vi), 0))
mv = np.linalg.norm(P["C"] - ref["C"], axis=1)
print(
    "points %d, seen by %.1f photos on average, picture error median %.2f px (of 4032), focus change %.1f%% to "
    "%.1f%%, lens shift up to %.0f px, bend %s; photos moved median %.2f mm; expected point error median %.2f mm; "
    "%.0f s"
    % (
        len(X),
        len(img) / len(X),
        np.median(r),
        100 * P["g"].min(),
        100 * P["g"].max(),
        np.abs(P["s"]).max(),
        P["k"].round(4),
        np.median(mv),
        np.median(np.linalg.norm(sig, axis=1)),
        time.time() - t0,
    )
)
# back into the toy's frame (size, turn, place) with the original camera positions, then save as calibrated photos
w = np.ones(n)
c0 = ref["C"]
for _ in range(40):
    ma, mb = (w[:, None] * P["C"]).sum(0) / w.sum(), (w[:, None] * c0).sum(0) / w.sum()
    U, S, Vt = np.linalg.svd(((c0 - mb) * w[:, None]).T @ (P["C"] - ma))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rg = U @ E @ Vt
    sg = (S * np.diag(E)).sum() / (w[:, None] * (P["C"] - ma) ** 2).sum()
    tg = mb - sg * Rg @ ma
    rr = np.linalg.norm(sg * P["C"] @ Rg.T + tg - c0, axis=1)
    w = 1 / (1 + (rr / (1.5 * np.median(rr))) ** 2)
P["C"] = sg * P["C"] @ Rg.T + tg
P["R"] = P["R"] @ Rg.T
X = sg * X @ Rg.T + tg
sig = sig * sg
cnt = np.bincount(img, minlength=n)
print(
    "size factor %.4f, camera positions differ from the builder by %.2f mm (median), %.2f (90%%); points per photo: "
    "median %d, fewest %d" % (sg, np.median(rr), np.percentile(rr, 90), np.median(cnt), cnt.min())
)
json.dump(
    {
        i: dict(
            T=np.c_[P["R"][k], -P["R"][k] @ P["C"][k]].tolist(),
            g=float(P["g"][k]),
            s=P["s"][k].tolist(),
            k=P["k"].tolist(),
            n=int(cnt[k]),
        )
        for k, i in enumerate(ids)
    },
    open(f"photos/cal_{name}.json", "w"),
)
np.savez(
    f"photos/pm_{name}.npz",
    ids=np.array(ids),
    X=X,
    sig=sig,
    img=img,
    pid=pid,
    kp=used[act] - base[img],
    R=P["R"],
    C=P["C"],
    g=P["g"],
    s=P["s"],
    k=P["k"],
)
