# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4", "scipy>=1.14"]
# ///
"""Own bundle adjustment: cameras and 3D points together, from the matches.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/bundle_adjustment.py A A.npz
    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/bundle_adjustment.py B B.npz

Input   work/jump3_photos_second/ft/ and gm/. A third argument 0 or 1 takes only every second photo (for a check).
Output  work/jump3_photos_second/A.npz, B.npz: cameras and points. The points miss the photos by 0.45 pixels (median).
        About 1 minute each.

A point counts only where at least three photos agree on it. This removes wrong matches.
"""

import glob
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos_second.cameras import FOCAL_LENGTH, FOLDER, first_cameras


def rotation_matrix(r):
    th = np.linalg.norm(r, axis=-1)[..., None, None]
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = (
        -r[..., 2],
        r[..., 1],
        r[..., 2],
        -r[..., 0],
        -r[..., 1],
        r[..., 0],
    )
    th = np.maximum(th, 1e-12)
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * (K @ K)


class Reconstruction:
    def __init__(s, tag, half=-1, minm=12, simmin=0.8):
        s.tag = tag
        C = first_cameras(tag)
        G = {}
        for f in glob.glob(FOLDER + f"gm/{tag}_*.npz"):
            z = np.load(f)
            G.update({k: z[k] for k in z.files if len(z[k]) >= minm})
        I = sorted({x for k in G for x in k.split("_")})
        if half >= 0:
            keep = set(I[half::2])
            I = [i for i in I if i in keep]
            G = {k: v for k, v in G.items() if all(x in keep for x in k.split("_"))}
        s.I = I
        off = {}
        n = 0
        PT = []
        co = []
        DS = []
        for k, i in enumerate(I):
            z = np.load(FOLDER + f"ft/{tag}{i}.npz")
            off[i] = n
            n += len(z["p"])
            PT.append(z["p"])
            co.append(np.full(len(z["p"]), k))
            DS.append(z["d"])
        PT = np.concatenate(PT).astype(float)
        co = np.concatenate(co)
        DS = np.concatenate(DS)
        a = np.concatenate([G[k][:, 0] + off[k.split("_")[0]] for k in G])
        b = np.concatenate([G[k][:, 1] + off[k.split("_")[1]] for k in G])
        # stricter look at the descriptors
        q = np.zeros(len(a))
        for k in range(0, len(a), 20000):
            x, y = DS[a[k : k + 20000]].astype(np.float32), DS[b[k : k + 20000]].astype(np.float32)
            q[k : k + 20000] = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
        ok = q > simmin
        a, b = a[ok], b[ok]
        _, lab = connected_components(csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
        cnt = np.bincount(lab)
        sel = np.where((cnt[lab] >= 3) & (cnt[lab] <= 60))[0]
        o = np.argsort(lab[sel], kind="stable")
        sel = sel[o]
        _, s.pid0 = np.unique(lab[sel], return_inverse=True)
        s.uv0 = PT[sel]
        s.c0 = co[sel]
        s.NP0 = s.pid0.max() + 1
        s.R = np.array([C[i].R for i in I])
        s.t = np.array([C[i].t for i in I])
        s.g = np.log(np.array([C[i].f for i in I]) / FOCAL_LENGTH)
        s.s = np.array([C[i].c - [1512, 2016] for i in I])
        s.k = np.array(C[I[0]].k, float)
        s.g0 = float(np.median(s.g))
        s.s0 = np.median(s.s, 0)
        s.Rg, s.tg = s.R.copy(), s.t.copy()
        print(tag, len(I), "photos", s.NP0, "raw tracks", len(sel), "raw obs")

    def rays(s, uv, c):
        f = FOCAL_LENGTH * np.exp(s.g[c])
        b = (uv - np.array([1512, 2016.0]) - s.s[c]) / f[:, None]
        a = b.copy()
        for _ in range(8):
            r = (a * a).sum(1, keepdims=True)
            a = b / (1 + s.k[0] * r + s.k[1] * r * r)
        d = np.einsum("ni,nij->nj", np.c_[a, np.ones(len(a))], s.R[c])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def proj(s, X, c):
        q = np.einsum("nij,nj->ni", s.R[c], X) + s.t[c]
        z = q[:, 2]
        a = q[:, :2] / np.where(np.abs(z) < 1, 1, z)[:, None]
        r = (a * a).sum(1)
        return a * ((1 + s.k[0] * r + s.k[1] * r * r) * FOCAL_LENGTH * np.exp(s.g[c]))[:, None] + np.array(
            [1512, 2016.0]
        ) + s.s[c], z

    def consensus(s, tol, minang=5.0):
        """for each raw track the 3D point that most photos agree on"""
        c, pid, uv = s.c0, s.pid0, s.uv0
        d = s.rays(uv, c)
        O = -np.einsum("nji,nj->ni", s.R, s.t)[c]
        st = np.searchsorted(pid, np.arange(s.NP0))
        en = np.r_[st[1:], len(pid)]
        A = []
        B = []
        rng = np.random.default_rng(0)
        for x, y in zip(st, en):
            m = y - x
            i, j = np.triu_indices(m, 1)
            if len(i) > 40:
                q = rng.choice(len(i), 40, replace=False)
                i, j = i[q], j[q]
            A.append(x + i)
            B.append(x + j)
        A = np.concatenate(A)
        B = np.concatenate(B)
        ca = (d[A] * d[B]).sum(1)
        ok = (c[A] != c[B]) & (ca < np.cos(np.radians(3.0)))
        A, B, ca = A[ok], B[ok], ca[ok]
        w = O[A] - O[B]
        dd = (d[A] * w).sum(1)
        ee = (d[B] * w).sum(1)
        den = 1 - ca**2
        ta = (ca * ee - dd) / den
        tb = (ee - ca * dd) / den
        X = 0.5 * (O[A] + d[A] * ta[:, None] + O[B] + d[B] * tb[:, None])
        P = pid[A]
        good = (ta > 40) & (tb > 40)
        A, B, X, P = A[good], B[good], X[good], P[good]
        m = (en - st)[P]
        rep = np.repeat(np.arange(len(P)), m)
        obs = np.concatenate([np.arange(st[p], en[p]) for p in P]) if len(P) else np.zeros(0, int)
        e, z = s.proj(X[rep], c[obs])
        e = np.linalg.norm(uv[obs] - e, axis=1)
        inl = (e < tol) & (z > 30)
        score = np.bincount(rep, inl * (1 - (e / tol) ** 2 * 0.5), minlength=len(P))
        best = np.lexsort((-score, P))
        _, f = np.unique(P[best], return_index=True)
        win = best[f]
        iswin = np.zeros(len(P), bool)
        iswin[win] = True
        keep = iswin[rep] & inl
        ob = obs[keep]
        pp = pid[ob]
        e_ = e[keep]
        # one feature per photo
        o = np.lexsort((e_, c[ob], pp))
        ob = ob[o]
        pp = pp[o]
        key = pp.astype(np.int64) * 1000 + c[ob]
        _, f = np.unique(key, return_index=True)
        ob = ob[f]
        pp = pp[f]
        n = np.bincount(pp, minlength=s.NP0)
        ob = ob[n[pp] >= 3]
        pp = pid[ob]
        u, p2 = np.unique(pp, return_inverse=True)
        XX = np.zeros((s.NP0, 3))
        XX[P[win]] = X[win]
        XX = XX[u]
        # angle between outermost rays
        dr = d[ob]
        mean = np.zeros((len(u), 3))
        np.add.at(mean, p2, dr)
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip((dr * mean[p2]).sum(1), -1, 1)))
        mx = np.zeros(len(u))
        np.maximum.at(mx, p2, ang)
        g = mx > minang / 2
        k = g[p2]
        ob = ob[k]
        _, p2 = np.unique(p2[k], return_inverse=True)
        XX = XX[g]
        s.c, s.pid, s.uv, s.X = c[ob], p2, uv[ob], XX
        s.NP = len(XX)
        return len(ob), s.NP

    def ba(s, its, tmax=50, hold=60.0, verbose=True, cut=2.0):
        t0 = time.time()
        c, pid, uv = s.c, s.pid, s.uv
        M = len(c)
        N = len(s.I)
        NP = s.NP
        NCP = 9 * N + 2
        mu = 1e-4
        mid = np.array([1512, 2016.0])

        def res(R, t, g, sh, kk, X, jac):
            q = np.einsum("nij,nj->ni", R[c], X[pid]) + t[c]
            z = q[:, 2]
            a = q[:, :2] / z[:, None]
            r = (a * a).sum(1)
            D = 1 + kk[0] * r + kk[1] * r * r
            f = FOCAL_LENGTH * np.exp(g[c])
            e = uv - (a * (D * f)[:, None] + mid + sh[c])
            if not jac:
                return e
            dD = kk[0] + 2 * kk[1] * r
            Ja = (D[:, None, None] * np.eye(2) + 2 * dD[:, None, None] * a[:, :, None] * a[:, None]) * f[:, None, None]
            Jq = np.zeros((M, 2, 3))
            Jq[:, :, :2] = Ja / z[:, None, None]
            Jq[:, :, 2] = -(Ja @ a[..., None])[..., 0] / z[:, None]
            v = q - t[c]
            K = np.zeros((M, 3, 3))
            K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
                v[:, 2],
                -v[:, 1],
                -v[:, 2],
                v[:, 0],
                v[:, 1],
                -v[:, 0],
            )
            Jc = np.zeros((M, 2, 11))
            Jc[:, :, :3] = Jq @ K
            Jc[:, :, 3:6] = Jq
            Jc[:, :, 6] = a * (D * f)[:, None]
            Jc[:, :, 7:9] = np.eye(2)
            Jc[:, :, 9] = a * (r * f)[:, None]
            Jc[:, :, 10] = a * (r * r * f)[:, None]
            return e, Jc, Jq @ R[c]

        X = s.X
        for it in range(its):
            e, Jc, Jp = res(s.R, s.t, s.g, s.s, s.k, X, True)
            n2 = (e * e).sum(1)
            med = np.median(np.sqrt(n2))
            sc = max(cut * med, 0.6)
            w = 1 / (1 + n2 / sc**2) ** 2
            if verbose and (it < 1 or it % 5 == 4):
                print(f"   it {it} median miss {med:.3f}px {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > tmax:
                break
            V = np.zeros((NP, 3, 3))
            np.add.at(V, pid, np.einsum("nki,n,nkj->nij", Jp, w, Jp))
            V += np.eye(3) * (1e-6 + mu * np.trace(V, axis1=1, axis2=2)[:, None, None] / 3)
            Vi = np.linalg.inv(V)
            bp = np.zeros((NP, 3))
            np.add.at(bp, pid, np.einsum("nki,n,nk->ni", Jp, w, e))
            cols = np.c_[9 * c[:, None] + np.arange(9), np.tile([9 * N, 9 * N + 1], (M, 1))]
            Jcs = csr_matrix(
                (Jc.reshape(2 * M, 11).ravel(), np.repeat(cols, 2, 0).ravel(), np.arange(0, 22 * M + 1, 11)),
                shape=(2 * M, NCP),
            )
            pc = np.repeat(3 * pid[:, None] + np.arange(3), 2, 0)
            Jps = csr_matrix(
                (Jp.reshape(2 * M, 3).ravel(), pc.ravel(), np.arange(0, 6 * M + 1, 3)), shape=(2 * M, 3 * NP)
            )
            JW = Jcs.T.tocsr() @ diags(np.repeat(w, 2))
            U = (JW @ Jcs).toarray()
            E = (JW @ Jps).tocsr()
            VI = bsr_matrix((Vi, np.arange(NP), np.arange(NP + 1)), shape=(3 * NP, 3 * NP)).tocsr()
            EV = E @ VI
            A = U - (EV @ E.T).toarray()
            rhs = JW @ e.ravel() - EV @ bp.ravel()
            for k in range(N):
                j = 9 * k
                # weak ties to the start values: focal length, shift of the picture, place and direction
                A[j + 6, j + 6] += 1 / 0.004**2
                rhs[j + 6] -= (s.g[k] - s.g0) / 0.004**2
                A[j + 7, j + 7] += 1 / 20.0**2
                A[j + 8, j + 8] += 1 / 20.0**2
                rhs[j + 7 : j + 9] -= (s.s[k] - s.s0) / 20.0**2
                A[j + 3 : j + 6, j + 3 : j + 6] += np.eye(3) / hold**2
                A[j : j + 3, j : j + 3] += np.eye(3) / (hold / 200) ** 2
            A[np.arange(NCP), np.arange(NCP)] += mu * np.diag(A) + 1e-9
            dc = np.linalg.solve(A, rhs)
            dp = (VI @ (bp.ravel() - E.T @ dc)).reshape(-1, 3)
            q = dc[: 9 * N].reshape(N, 9)
            new = (rotation_matrix(q[:, :3]) @ s.R, s.t + q[:, 3:6], s.g + q[:, 6], s.s + q[:, 7:9], s.k + dc[9 * N :])
            e2 = res(*new, X + dp, False)
            f0 = np.log1p(n2 / sc**2).sum()
            f2 = np.log1p((e2 * e2).sum(1) / sc**2).sum()
            if f2 <= f0:
                s.R, s.t, s.g, s.s, s.k = new
                X = X + dp
                mu = max(mu * 0.2, 1e-8)
            else:
                mu = min(mu * 10, 1e2)
            if 0 <= f0 - f2 < 2e-6 * f0 and it > 4:
                break
        s.X = X
        e = res(s.R, s.t, s.g, s.s, s.k, X, False)
        s.err = np.sqrt((e * e).sum(1))
        return float(np.median(s.err))

    def save(s, out):
        np.savez(
            out,
            I=np.array(s.I),
            R=s.R,
            t=s.t,
            g=s.g,
            s=s.s,
            k=s.k,
            X=s.X,
            c=s.c,
            pid=s.pid,
            uv=s.uv,
            err=s.err,
            nobs=np.bincount(s.c, minlength=len(s.I)),
        )


if __name__ == "__main__":
    tag, out = sys.argv[1], FOLDER + sys.argv[2]
    half = int(sys.argv[3]) if len(sys.argv) > 3 else -1
    t0 = time.time()
    r = Reconstruction(tag, half)
    for rd, (tol, its) in enumerate(((8.0, 6), (5.0, 6), (3.0, 8), (2.0, 12))):
        n = r.consensus(tol)
        nb = np.bincount(r.c, minlength=len(r.I))
        print(
            f"round {rd} tolerance {tol}: obs {n[0]} points {n[1]} weakest photos",
            [(r.I[k], int(nb[k])) for k in np.argsort(nb)[:8]],
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        m = r.ba(its, 60)
        print("   -> median", round(m, 3), f"{time.time() - t0:.0f}s", flush=True)
        r.save(out)
    print("focal", np.exp(np.median(r.g)), r.g.std(), "k", r.k, "shift", r.s.mean(0), r.s.std(0))
