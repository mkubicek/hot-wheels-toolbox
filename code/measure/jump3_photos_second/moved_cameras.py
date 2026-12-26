"""Moves the own cameras into the common frame of the two tracks. Imported by the other scripts of this folder.

Input   work/jump3_photos_second/A.npz, B.npz

The same points in the photos are placed in space twice: with the own cameras and with those of photos/. One shift,
turn and scale takes the one set to the other.
"""

import cv2
import numpy as np

from jump3_photos_second.cameras import FOCAL_LENGTH, Camera, first_cameras


def similarity(a, b, its=30):
    w = np.ones(len(a))
    for _ in range(its):
        ma, mb = (w[:, None] * a).sum(0) / w.sum(), (w[:, None] * b).sum(0) / w.sum()
        U, D, Vt = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
        E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ E @ Vt
        s = (D * np.diag(E)).sum() / (w[:, None] * (a - ma) ** 2).sum()
        t = mb - s * R @ ma
        r = np.linalg.norm(s * a @ R.T + t - b, axis=1)
        w = 1 / (1 + (r / (2 * np.median(r))) ** 2) ** 2
    return s, R, t, r


def rotation_vector(R):
    return np.degrees(cv2.Rodrigues(R)[0].ravel())


def points_with_first_cameras(tag, z):
    C = first_cameras(tag)
    I = [str(i) for i in z["I"]]
    c, pid, uv = z["c"], z["pid"], z["uv"]
    O = np.array([C[i].C for i in I])[c]
    D = np.zeros((len(c), 3))
    for k, i in enumerate(I):
        m = c == k
        D[m] = C[i].ray(uv[m]) if m.any() else 0
    NP = pid.max() + 1
    W = np.ones(len(c))
    P = np.eye(3) - D[:, :, None] * D[:, None]
    Pb = np.einsum("nij,nj->ni", P, O)
    for _ in range(15):
        A = np.zeros((NP, 3, 3))
        B = np.zeros((NP, 3))
        np.add.at(A, pid, P * W[:, None, None])
        np.add.at(B, pid, Pb * W[:, None])
        X = np.linalg.solve(A + 1e-9 * np.eye(3), B[..., None])[..., 0]
        r = np.linalg.norm(np.einsum("nij,nj->ni", P, X[pid] - O), axis=1)
        W = 1 / (1 + (r / 0.4) ** 2) ** 2
    sw = np.zeros(NP)
    np.add.at(sw, pid, W)
    n = np.bincount(pid, minlength=NP)
    return X, sw, n, A


def move_to_common_frame(tag, f, verbose=True, center=np.array([27.0, 250, 0]), rad=130):
    z = np.load(f)
    X = z["X"]
    Y, sw, n, A = points_with_first_cameras(tag, z)
    er = np.zeros(len(X))
    np.add.at(er, z["pid"], z["err"])
    er /= np.maximum(np.bincount(z["pid"], minlength=len(X)), 1)
    cov = np.linalg.inv(A + 1e-6 * np.eye(3))
    sd = np.sqrt(np.trace(cov, axis1=1, axis2=2))
    ok = (n >= 4) & (sw > 2.5) & (er < 1.2) & (sd < 2.5)
    a, b = X[ok], Y[ok]
    s, R, t, r = similarity(a, b)
    if verbose:
        print(
            f,
            "points",
            ok.sum(),
            "scale %.5f turn %s  miss median %.2f mm" % (s, rotation_vector(R).round(3), np.median(r)),
        )
        near = np.linalg.norm(b - center, axis=1) < rad
        e = b - (s * a @ R.T + t)
        if near.sum() > 20:
            print(
                "   near the jump",
                near.sum(),
                "points: median miss %.2f, mean offset (d,h,n) %s"
                % (np.median(r[near]), np.median(e[near], 0).round(3)),
            )
        # local similarity only from near points
        if near.sum() > 40:
            s2, R2, t2, r2 = similarity(a[near], b[near])
            print("   local fit: scale %.5f turn %s miss %.2f" % (s2, rotation_vector(R2).round(3), np.median(r2)))
    return s, R, t


def own_cameras(f, tag, minobs=0, verbose=False, S=None):
    z = np.load(f)
    C = first_cameras(tag)
    s, Rs, ts = S if S is not None else move_to_common_frame(tag, f, verbose)
    out = {}
    for k, i in enumerate(z["I"]):
        i = str(i)
        if z["nobs"][k] < minobs:
            continue
        R = z["R"][k] @ Rs.T
        t = s * z["t"][k] - R @ ts
        c = Camera(
            tag, i, R, t, FOCAL_LENGTH * np.exp(z["g"][k]), z["k"], np.array([1512.0, 2016.0]) + z["s"][k], C[i].file
        )
        c.nobs = int(z["nobs"][k])
        c.glob = C[i]
        out[i] = c
    return out
