# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "embreex>=2.17",
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10",
#     "pillow>=10.4",
#     "scipy>=1.14",
#     "trimesh>=4.4",
# ]
# ///
"""Exact place, tilt and direction of one flat piece of road from all photos.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/road_pieces.py <piece> <A or B> [<half>]

Pieces: loop_end, bend_entry, green_end, j1, j2, j3, j4. Run A first, it makes the reference picture.
The clips need the edges loop_end and green_end: they were measured with a copy of cal_A.json named cal_Ax.json
(half "x"), so that A goes through the same steps as B.

Input   work/photos/places.json, cal_<track><half>.json, T_B_to_A.npy, gray/, the photo list
Output  work/photos/p6_<piece>_<track><half>.json: origin O, axes F, errors in mm and degrees
Time    some seconds per piece

How: all photos are flattened onto a plane and compared with one reference picture of the same piece. Six numbers,
three shifts and three turns of the plane, are changed until the photos agree with each other and with the reference.
Errors from 200 random selections of the photos.
"""

import json
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import photos.joint_views as stack
from photos.joint_views import flat, frame
from photos.photo_tools import mesh, proj, shots

warnings.filterwarnings("ignore")

sfx = sys.argv[3] if len(sys.argv) > 3 else ""
tag = sys.argv[2]
os.environ["CAL_" + tag] = f"photos/cal_{tag}{sfx}.json"

name = sys.argv[1]
K = 8.0
stack.K = K
A0, A1, HB = -26.0, 3.0, 15.0
SP = json.load(open("photos/places.json"))[name]
main = tag == "A" and not sfx
ref_f = f"photos/p6ref_{name}.npz"
R = RayMeshIntersector(mesh(tag))
a = (np.arange(int((A1 - A0) * K)) + 0.5) / K + A0
b = (np.arange(int(2 * HB * K)) + 0.5) / K - HB
AA, BB = np.meshgrid(a, b, indexing="ij")
ac = AA + 11.0
if main:
    m = mesh("A")
    x, z = SP["at"]
    loc, _, _ = R.intersects_location(
        [[x + q * SP["dir"][0] * -12, SP["y"] + 30, z + q * SP["dir"][1] * -12] for q in (1,)],
        [[0, -1.0, 0]],
        multiple_hits=False,
    )
    y = float(loc[0, 1]) if len(loc) else SP["y"]
    o, t, s, cf = frame(dict(at=[x, y, z], dir=SP["dir"]), "A")
    c = cf[0]
    n = np.array([0, 1.0, 0]) - c[1] * t - c[2] * s
    n /= np.linalg.norm(n)
    tt = t + np.array([0, c[1], 0])
    tt /= np.linalg.norm(tt)
    F = np.c_[tt, np.cross(n, tt), n]
    O = o + np.array([0, c[0], 0])
    ref = None
else:
    z = np.load(ref_f)
    F, O, ref = z["F"], z["O"], z["ref"]
    if tag == "B":
        Ti = np.linalg.inv(np.load("photos/T_B_to_A.npy"))
        q = np.cbrt(np.linalg.det(Ti[:3, :3]))
        F, O = Ti[:3, :3] / q @ F, Ti[:3, :3] @ O + Ti[:3, 3]
if os.environ.get("TILT"):
    from scipy.spatial.transform import Rotation as Ro

    dr = [float(v) for v in os.environ["TILT"].split(",")]
    cen = O - 11 * F[:, 0]
    F = F @ Ro.from_rotvec(np.radians([dr[0], dr[1], 0])).as_matrix()
    O = cen + 11 * F[:, 0]
OUT = os.environ.get("OUT", f"{tag}{sfx}")


def pick(O, F):
    L = []
    for q in shots(tag):
        C = -q["T"][:, :3].T @ q["T"][:, 3]
        P = np.array([O + i * F[:, 0] + j * F[:, 1] for i in (-21, -12, -3) for j in (-9, 0, 9)])
        uv, zz = proj(q, P)
        d = C - P
        r = np.linalg.norm(d, axis=1)
        d /= r[:, None]
        if (
            zz.min() < 60
            or uv.min() < 20
            or uv[:, 0].max() > 3004
            or uv[:, 1].max() > 4012
            or d[4] @ F[:, 2] < 0.32
            or 3087 / r[4] < 2.6
        ):
            continue
        if len(set(R.intersects_location(P + (5 if tag == "A" else 9) * d, d, multiple_hits=False)[1].tolist())) > 3:
            continue
        L.append(dict(q, C=C, res=3087 / r[4]))
    return L


def views(L, O, F, sig):
    X = O + AA[..., None] * F[:, 0] + BB[..., None] * F[:, 1]
    im = np.array([flat(p, X) for p in L])
    C = np.array([(p["C"] - O) @ F for p in L])
    g = np.array([cv2.GaussianBlur(v, (0, 0), sig * K) for v in im])
    g -= np.array([cv2.GaussianBlur(v, (0, 0), 5 * K) for v in im])
    g /= np.maximum(np.percentile(np.abs(g).reshape(len(g), -1), 80, axis=1)[:, None, None], 1)
    return np.clip(g, -4, 4), C


def place(U, C, w):
    ct, cs = (C[:, 0] + 11) / C[:, 2], C[:, 1] / C[:, 2]
    N = len(U)
    W = w.copy()
    M = np.r_[np.c_[np.ones(N), 0 * ct, -ct], np.c_[0 * ct, np.ones(N), -cs]]
    yy = np.r_[U[:, 0], U[:, 1]]
    for _ in range(25):
        q = np.sqrt(np.r_[W, W])
        x = np.linalg.lstsq(M * q[:, None], yy * q, rcond=None)[0]
        e = yy - M @ x
        e = np.hypot(e[:N], e[N:])
        W = w / (1 + (e / (2 * max(np.median(e[w > 0.05]), 0.05))) ** 2)
    return x, e, np.c_[ct, cs], W


# shift between two pictures by phase correlation
def coarse(ref, g, lim):
    w = np.outer(np.hanning(g.shape[0]) ** 0.4, np.hanning(g.shape[1]) ** 0.4)
    f, h = np.fft.rfft2(ref * w, (512, 512)), np.fft.rfft2(g * w, (512, 512))
    x = np.fft.irfft2(f.conj() * h / (np.abs(f * h) ** 0.5 + 1e-3))
    m = int(lim * K)
    x = np.roll(x, (m, m), (0, 1))[: 2 * m + 1, : 2 * m + 1]
    i, j = np.unravel_index(x.argmax(), x.shape)
    return (i - m) / K, (j - m) / K, x.max() / x.std()


NEW = lambda: (
    lambda L: (
        L,
        (lambda w: w / np.median(w))(np.array([min(p["res"], 8) * min(1, p["sharp"] / 0.15) for p in L])),
        len(L),
    )
)(pick(O, F))
blur = lambda r, sig: (
    r.astype(np.float32)
    if sig <= 0.31
    else cv2.GaussianBlur(r.astype(np.float32), (0, 0), (sig**2 - 0.3**2) ** 0.5 * K)
)
L, wq, N = NEW()
if N < 5:
    print(tag + sfx, name, "only", N, "photos")
    sys.exit()
U = np.zeros((N, 2))
sched = (
    [0.9, 0.9, 0.5, 0.5, 0.35, 0.3, 0.3] + [0.3] * int(os.environ.get("MORE", "0"))
    if not main
    else [0.9, 0.9, 0.5, 0.5, 0.35, 0.35, 0.3, 0.3]
)
for it, sig in enumerate(sched):
    g, C = views(L, O, F, sig)
    if it < 2:
        r0 = ref if ref is not None else np.median(g[np.argsort(-wq)[: max(5, N // 3)]], 0)
        if not main:
            r0 = blur(r0, sig)
        gc, _ = views(L, O, F, 0.12)
        rc = ref if ref is not None else np.median(gc[np.argsort(-wq)[: max(5, N // 3)]], 0)
        S = np.array([coarse(rc, v, (5.0 if tag == "B" else 2.5) if it == 0 else 2.0) for v in gc])
        U = S[:, :2]
        good = S[:, 2] > np.percentile(S[:, 2], 15)
        xs, ee, CT, _ = place(U, C, wq * good)
        ct, cs = CT.T
        sh = xs[:2]
        U = np.where((ee < max(3 * np.median(ee), 0.6))[:, None], U, np.c_[xs[0] - xs[2] * ct, xs[1] - xs[2] * cs])
        rough = float(np.median(ee))
        if not main:
            O = O + xs[2] * F[:, 2]
            U = U + xs[2] * np.c_[ct, cs]

        if it == 0 and not main:
            O = O + F[:, :2] @ sh
            print(
                f"{tag}{sfx} {name}: rough alignment: up {xs[2]:+.2f} along {xs[0]:+.2f} across {xs[1]:+.2f}, photos "
                f"scatter {rough:.2f} mm"
            )
            L, wq, N = NEW()
            continue
    al = np.array(
        [
            cv2.warpAffine(
                v,
                np.float32([[1, 0, u[1] * K], [0, 1, u[0] * K]]),
                v.shape[::-1],
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            for v, u in zip(g, U)
        ]
    )
    r0 = np.median(al, 0) if main else blur(ref, sig)
    r0 = r0 / np.percentile(np.abs(r0), 80)
    gy, gx = np.gradient(r0, 1 / K)
    tau = (C[:, 0][:, None, None] - AA) / C[:, 2][:, None, None]
    tas = (C[:, 1][:, None, None] - BB) / C[:, 2][:, None, None]
    th = np.zeros(4)
    edge = (AA > A0 + 1.5) & (AA < A1 - 1) & (np.abs(BB) < HB - 1.5)
    dU = np.zeros((N, 2))
    cc = np.array([np.corrcoef(v[edge], r0[edge])[0, 1] for v in al])
    wn = wq * np.clip((cc - 0.25) / 0.35, 0, 1)
    for k in range(4):
        Hs = np.zeros((N, 4, 4))
        gs = np.zeros((N, 4))
        for i in range(N):
            p = th[0] + th[1] * ac / 10 + th[2] * BB / 10
            da = dU[i, 0] - p * tau[i] - th[3] * BB / 10
            db = dU[i, 1] - p * tas[i] + th[3] * ac / 10
            pr = r0 - gy * da - gx * db  # picture i seen in the frame: detail at x shows up at x+d
            y = al[i]
            w = edge.astype(np.float32)
            gain = (w * pr * y).sum() / (w * pr * pr).sum()
            gain = min(max(gain, 0.3), 3.0)
            e = (y - gain * pr) / gain
            sg = 1.4826 * np.median(np.abs(e[edge])) + 0.05
            w = w / (1 + (e / (2 * sg)) ** 2) ** 2 / sg**2
            D = [
                -gy,
                -gx,
                (gy * tau[i] + gx * tas[i]),
                (gy * tau[i] + gx * tas[i]) * ac / 10,
                (gy * tau[i] + gx * tas[i]) * BB / 10,
                (gy * BB - gx * ac) / 10,
            ]
            D = np.array([q[edge] for q in D])
            W = w[edge]
            H = (D * W) @ D.T / K**2 / 3
            v = (D * W) @ e[edge] / K**2 / 3
            H[0, 0] += 0.25
            H[1, 1] += 0.25
            Hi = np.linalg.inv(H[:2, :2])
            Hs[i] = (H[2:, 2:] - H[2:, :2] @ Hi @ H[:2, 2:]) * wn[i]
            gs[i] = (v[2:] - H[2:, :2] @ Hi @ v[:2]) * wn[i]
            L[i]["Hi"], L[i]["H"], L[i]["v"] = Hi, H, v
        P = np.diag([1e12, 1e-6, 1e-6, 1e-6])
        dt = np.linalg.solve(Hs.sum(0) + P, gs.sum(0))
        th = th + dt
        for i in range(N):
            dU[i] += L[i]["Hi"] @ (L[i]["v"][:2] - L[i]["H"][:2, 2:] @ dt)
    U2 = U + dU
    xs, ee, CT, wm = place(U2, C, wn + 1e-9)
    mu = xs[:2]
    th[0] = xs[2]
    # new frame: heights p0+p1*(a+11)/10+p2*b/10, turn th3, shift mu
    n2 = F[:, 2] - th[1] / 10 * F[:, 0] - th[2] / 10 * F[:, 1]
    n2 /= np.linalg.norm(n2)
    cen = O - 11 * F[:, 0] + th[0] * F[:, 2] + (F[:, :2] @ mu if not main else 0)
    t2 = F[:, 0] + th[3] / 10 * F[:, 1] * (1 if not main else 0)
    t2 -= n2 * (t2 @ n2)
    t2 /= np.linalg.norm(t2)
    F = np.c_[t2, np.cross(n2, t2), n2]
    O = cen + 11 * t2
    U = U2 + xs[2] * CT - (mu if not main else 0)
    hist = globals().setdefault("hist", [])
    hist.append((float(th[0]), float(np.hypot(*mu)) if not main else 0.0, float(np.median(ee[wn > 0.1]))))
sc = np.median(ee[wn > 0.1])
rng = np.random.default_rng(0)
bs = []
for _ in range(200):
    q = rng.integers(0, N, N)
    y = np.linalg.solve(Hs[q].sum(0) + np.diag([1e12, 1e-9, 1e-9, 1e-9]), gs[q].sum(0))
    x = place(U2[q], C[q], wn[q] + 1e-9)[0]
    bs.append([x[2], y[1], y[2], y[3], x[0], x[1]])
sd = np.std(bs, 0)
if main:
    g, C = views(L, O, F, 0.3)
    S = np.array([coarse(r0, v, 2.0) for v in g])
    al = np.array(
        [
            cv2.warpAffine(
                v,
                np.float32([[1, 0, u[1] * K], [0, 1, u[0] * K]]),
                v.shape[::-1],
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            )
            for v, u in zip(g, S[:, :2])
        ]
    )
    np.savez(ref_f, ref=np.median(al, 0), F=F, O=O)
json.dump(
    dict(
        O=O.tolist(),
        F=F.tolist(),
        n=N,
        scatter=float(sc),
        sd=dict(
            up=float(sd[0]),
            pitch=float(np.degrees(sd[1] / 10)),
            roll=float(np.degrees(sd[2] / 10)),
            turn=float(np.degrees(sd[3] / 10)),
            along=float(sd[4]),
            across=float(sd[5]),
        ),
        last=th.tolist(),
    ),
    open(f"photos/p6_{name}_{OUT}.json", "w"),
)
g, C = views(L, O, F, 0.3)
v = np.median(g[np.argsort(-wq)[: max(5, N // 2)]], 0)
cv2.imwrite(f"photos/p6_{name}_{OUT}.png", np.uint8(np.clip(v * 45 + 120, 0, 255)))
print(f"{tag}{sfx} {name}: rounds (up, slide, scatter) " + " ".join("%+.2f/%.2f/%.2f" % h for h in hist))
print(
    f"{tag}{sfx} {name}: {(wn > 0.1).sum()} of {N} photos, scatter {sc:.2f} mm, last change up {th[0]:+.3f} mm, "
    f"tilts {np.degrees(th[1] / 10):+.2f} {np.degrees(th[2] / 10):+.2f} turn {np.degrees(th[3] / 10):+.2f} deg | "
    f"error up {sd[0]:.3f} along {sd[4]:.3f} across {sd[5]:.3f} mm, pitch {np.degrees(sd[1] / 10):.2f} roll "
    f"{np.degrees(sd[2] / 10):.2f} turn {np.degrees(sd[3] / 10):.2f} deg"
)
