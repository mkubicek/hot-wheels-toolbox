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
"""Last step of the adjustment: goes on from adjusted cameras and holds the photos closer to their first calibration.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/refine_cameras.py <run> <track> <half> <cameras> <shape>

half and cameras can be -, that means all photos and the cameras of the first calibration. shape is a file name without
ending, ba_B1 or start_A for example. The runs are listed in README.md of this folder.

Input   photos and cameras, work/jump3_photos/cam_<cameras>.npz, <shape>.npz
        V=1 (environment variable): prints every edge
Output  work/jump3_photos/ba_<run>.npz and cam_<run>.npz; gap and drop after every round
Time    about 1 minute

A photo may move about 0.15 mm across the view and 0.4 mm along it, turn by 0.06 and 0.11 degrees and change its focal
length by 0.03%. Larger movements are possible but cost more.
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.edges as S2
from jump3_photos.adjustment import PER_PHOTO, Profiles, find_edges, forecast
from jump3_photos.camera_movement import N_EDGES, NAMES, equations, whole_movement
from jump3_photos.edge_profiles import cut_profiles
from jump3_photos.jump_frame import FOLDER, photos_of_track
from jump3_photos.moved_cameras import CENTRE, load, moved, save

# mm, mm, radians, radians, share
ACROSS_VIEW, ALONG_VIEW, TURN_ABOUT_VIEW, TURN_OTHER, FOCAL = 0.15, 0.4, 0.001, 0.002, 0.0003
TAIL = 2.5


def solve_with_limits(P, O, use, x, tot, its=12, sdE=4.0, cut=3.0):
    nph = len(P.ids)
    off = PER_PHOTO * nph
    N = off + 6 * N_EDGES
    i, b, y, sd, V, C = equations(P, O, use, 0, off, 0.0, nph)
    V = V[:, : PER_PHOTO + 6]
    C = C[:, : PER_PHOTO + 6]
    M = len(y)
    from scipy.sparse import csr_matrix

    Js = csr_matrix((V.ravel(), (np.repeat(np.arange(M), V.shape[1]), C.ravel())), shape=(M, N))
    T = np.array([tot[str(k)] for k in P.ids])
    vw = []
    for k in range(nph):
        q = P.dir[P.ph == k]
        v = q.mean(0) / np.linalg.norm(q.mean(0)) if len(q) else np.array([0, 1.0, 0])
        vw.append(v)
    for it in range(its):
        Pm = np.zeros((N, N))
        g0 = np.zeros(N)
        pc = 0
        for k in range(nph):
            v = vw[k]
            a = PER_PHOTO * k
            u = x[a : a + PER_PHOTO] + T[k]
            A = np.outer(v, v)
            I = np.eye(3)
            al = u[:3] @ v
            ac = np.linalg.norm(u[:3] - al * v)
            rv = u[3:6] @ v
            ro = np.linalg.norm(u[3:6] - rv * v)
            w = lambda r: 1 / (1 + (r / TAIL) ** 2)
            B = np.zeros((PER_PHOTO, PER_PHOTO))
            B[:3, :3] = (I - A) / ACROSS_VIEW**2 * w(ac / ACROSS_VIEW) + A / ALONG_VIEW**2 * w(al / ALONG_VIEW)
            B[3:6, 3:6] = (I - A) / TURN_OTHER**2 * w(ro / TURN_OTHER) + A / TURN_ABOUT_VIEW**2 * w(
                rv / TURN_ABOUT_VIEW
            )
            B[6, 6] = w(u[6] / FOCAL) / FOCAL**2
            Pm[a : a + PER_PHOTO, a : a + PER_PHOTO] = B
            g0[a : a + PER_PHOTO] = -B @ T[k]
            pc += sum(
                TAIL**2 * np.log(1 + (r / TAIL) ** 2)
                for r in (ac / ACROSS_VIEW, al / ALONG_VIEW, rv / TURN_ABOUT_VIEW, ro / TURN_OTHER, u[6] / FOCAL)
            )
        j = np.arange(off, N)
        Pm[j, j] = 1 / sdE**2
        e = y - Js @ x
        w = 1 / (1 + (e / (cut * sd)) ** 2) ** 2 / sd**2
        H = (Js.T @ Js.multiply(w[:, None])).toarray() + Pm
        x = np.linalg.solve(H, Js.T @ (w * y) + g0)
    e = y - Js @ x
    r = (e / sd) ** 2
    cost = np.sum(r / (1 + r / cut**2) - cut**2) + pc
    f = np.full(O.shape, np.nan)
    f[i, b] = e
    return x, f, cost, H


def main():
    name, tag, half, cf, sh = sys.argv[1:6]
    half = "" if half == "-" else half
    E = np.load(FOLDER + f"{sh}.npz")["E"].copy()
    use = np.ones(N_EDGES, bool)
    for k in os.environ.get("SKIP", "j_mid j_l").split():
        use[NAMES.index(k)] = False
    L0 = photos_of_track(tag, half)
    L = photos_of_track(tag, half) if cf == "-" else load(tag, FOLDER + f"cam_{cf}.npz", half)
    b, g = NAMES.index("b_lip"), NAMES.index("g_lip")
    s1, g2 = NAMES.index("s1_near"), NAMES.index("g2_far")
    lp = lambda E, k, n: E[k, 0] + (n - E[k, 0, 2]) / (E[k, 1, 2] - E[k, 0, 2]) * (E[k, 1] - E[k, 0])
    for r, W in enumerate([float(v) for v in os.environ.get("WINS", "1.8 1.6 1.6").split()]):
        fn = FOLDER + f"pf_{name}.npz"
        cut_profiles(tag, L, E, W, fn)
        P = Profiles(np.load(fn), S2.TYPE, S2.ANGLES, S2.SIDE, S2.ANGLES_ACROSS)
        nph = len(P.ids)
        off = PER_PHOTO * nph
        x = np.zeros(off + 6 * N_EDGES)
        tot = whole_movement(L0, L)
        pr0 = lambda x: forecast(P, x[:off].reshape(-1, PER_PHOTO), x[off:].reshape(N_EDGES, 2, 3))
        for win in (1.2, 1.0, 0.9, 0.8, 0.7, 0.7, 0.7, 0.7):
            O, _ = find_edges(P, pr0(x), win)
            x, e, cost, H = solve_with_limits(P, O, use, x, tot)
        pose = x[:off].reshape(-1, PER_PHOTO)
        dE = x[off:].reshape(N_EDGES, 2, 3)
        E = E + dE
        keep = np.array([np.isfinite(e[P.ph == i]).sum() for i in range(nph)]) >= 12
        L = moved(L, P.ids[keep], pose[keep])
        T = np.array(list(whole_movement(L0, L).values()))
        TT = T
        q = np.array(
            [
                np.r_[
                    np.linalg.norm(u[:3] - (u[:3] @ v) * v),
                    abs(u[:3] @ v),
                    np.degrees(abs(u[3:6] @ v)),
                    np.degrees(np.linalg.norm(u[3:6] - (u[3:6] @ v) * v)),
                    100 * abs(u[6]),
                ]
                for u, v in ((TT[k], (p["C"] - CENTRE) / np.linalg.norm(p["C"] - CENTRE)) for k, p in enumerate(L))
            ]
        )
        print(
            "   whole movement, middle / 90 %: across",
            np.percentile(q[:, 0], [50, 90]).round(2),
            "along",
            np.percentile(q[:, 1], [50, 90]).round(2),
            "turn view",
            np.percentile(q[:, 2], [50, 90]).round(3),
            "turn other",
            np.percentile(q[:, 3], [50, 90]).round(3),
            "focal %",
            np.percentile(q[:, 4], [50, 90]).round(3),
        )
        print(
            f"round {r}: photos {keep.sum()}, edges {np.isfinite(e).sum()}, resid "
            f"{np.nanmedian(abs(e)):.3f}/{np.nanpercentile(abs(e), 90):.3f}, cost {cost:.0f}; moved "
            f"{np.median(np.linalg.norm(pose[:, :3], axis=1)):.2f} mm (since start "
            f"{np.median(np.linalg.norm(T[:, :3], axis=1)):.2f}), lines {np.median(abs(dE)):.3f} | "
            + " ".join(
                f"n{n:+d}: gap {lp(E, b, n)[0] - lp(E, g, n)[0]:.2f} drop {lp(E, g, n)[1] - lp(E, b, n)[1]:.2f};"
                for n in (-12, 0, 12)
            )
            + f" lip-slot1 {lp(E, b, 0)[1] - lp(E, s1, 0)[1]:.2f} g2-lip {lp(E, g2, 0)[1] - lp(E, g, 0)[1]:.2f} "
            f"slot1-g2 {lp(E, s1, 0)[0] - lp(E, g2, 0)[0]:.2f}",
            flush=True,
        )
    Hi = np.linalg.inv(H)[off:, off:]
    if os.environ.get("V"):
        for s, n in enumerate(NAMES):
            va = e[P.sg == s]
            print(
                f"{n:8s} photos {np.isfinite(va).any(1).sum():3d} resid "
                f"{np.nanmedian(abs(va)) if np.isfinite(va).any() else np.nan:.3f} P0",
                E[s, 0].round(2),
                "P1",
                E[s, 1].round(2),
            )
    save(FOLDER + f"cam_{name}.npz", L)
    np.savez(
        FOLDER + f"ba_{name}.npz",
        E=E,
        Hi=Hi,
        cost=cost,
        npht=np.array([np.isfinite(e[P.sg == s]).any(1).sum() for s in range(N_EDGES)]),
        e=e,
        ph=P.ph,
        sg=P.sg,
        phi=P.phi,
        resx=P.res,
        dir=P.dir,
        ids=P.ids,
    )


if __name__ == "__main__":
    main()
