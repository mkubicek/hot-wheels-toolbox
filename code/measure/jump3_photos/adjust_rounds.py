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
"""Adjusts cameras and edges in rounds: cut profiles, find edges, fit, and again with a smaller window.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/adjust_rounds.py <track> <half> <run> <start file>

half is - for all photos, 1 or 2 for one half of them. The runs are listed in README.md of this folder.

Input   photos and cameras (jump_frame.py), the start lines work/jump3_photos/tmpl_<...>.npz
        LIM, WINS, SKIP (environment variables): longest first shift in mm, windows in mm, edges left out
Output  work/jump3_photos/ba_<run>.npz (edges with errors) and cam_<run>.npz (cameras)
Time    10 seconds to 1.5 minutes per run
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.edges as S2
from jump3_photos.adjustment import PER_PHOTO, Profiles, find_edges, first_shift, forecast, solve
from jump3_photos.edge_profiles import cut_profiles
from jump3_photos.jump_frame import FOLDER, photos_of_track
from jump3_photos.moved_cameras import moved, save


def main():
    tag, half, name = sys.argv[1:4]
    half = "" if half == "-" else half
    L = photos_of_track(tag, half)
    E = np.load(sys.argv[4])["E"].copy()
    NAMES = S2.NAMES
    ns = len(NAMES)
    use = np.ones(ns, bool)
    for k in tuple(os.environ.get("SKIP", "j_mid").split()):
        use[NAMES.index(k)] = False
    wins = [float(v) for v in os.environ.get("WINS", "4 2.5 2 1.6").split()]
    lim = float(os.environ.get("LIM", "2.4"))
    tot = {p["id"]: np.zeros(PER_PHOTO) for p in L}
    for r, W in enumerate(wins):
        fn = FOLDER + f"pf_{name}.npz"
        cut_profiles(tag, L, E, W, fn)
        z = np.load(fn)
        P = Profiles(z, S2.TYPE, S2.ANGLES, S2.SIDE)
        dE = np.zeros((ns, 2, 3))
        pose = np.zeros((len(P.ids), PER_PHOTO))
        ca = (
            np.array([np.median(P.res[P.ph == i]) > 7.5 if (P.ph == i).any() else False for i in range(len(P.ids))])
            if tag == "A"
            else None
        )
        if r == 0:
            q, sc = first_shift(P, use, lim=lim)
            pose[:, :3] = q
            print(
                "first shifts: median %.2f mm, 90%% %.2f"
                % (np.median(np.linalg.norm(q, axis=1)), np.percentile(np.linalg.norm(q, axis=1), 90))
            )
        for win in (1.4, 1.2, 1.0, 0.9, 0.8, 0.8, 0.8) if r == 0 else (1.0, 0.9, 0.8, 0.7, 0.7, 0.7):
            O, H = find_edges(P, forecast(P, pose, dE), win)
            pose, dE, e, Hi = solve(
                P,
                O,
                use,
                pose,
                dE,
                close=ca,
                tot=np.array([tot[str(i)] for i in P.ids]),
            )
        ok = np.isfinite(e)
        print(
            f"round {r}: photos {len(set(P.ph[ok.any(1)]))}, edges {ok.sum()}, resid median "
            f"{np.median(np.abs(e[ok])):.3f} mm, 90% {np.percentile(np.abs(e[ok]), 90):.3f}; photos moved "
            f"{np.median(np.linalg.norm(pose[:, :3], axis=1)):.2f} mm, "
            f"{np.degrees(np.median(np.linalg.norm(pose[:, 3:6], axis=1))):.2f} deg, focal "
            f"{np.median(np.abs(pose[:, 6])) * 100:.2f} %",
            flush=True,
        )
        nb = np.array([np.isfinite(e[P.ph == i]).sum() for i in range(len(P.ids))])
        keep = nb >= 12
        E = E + dE
        for i, d in enumerate(P.ids):
            tot[str(d)] = tot[str(d)] + pose[i]
        print(
            "   from the first place: %.2f mm, %.2f deg; mean movement"
            % (
                np.median([np.linalg.norm(tot[str(d)][:3]) for d in P.ids[keep]]),
                np.degrees(np.median([np.linalg.norm(tot[str(d)][3:6]) for d in P.ids[keep]])),
            ),
            np.mean([tot[str(d)][:3] for d in P.ids[keep]], 0).round(2),
            "mean turn (deg)",
            np.degrees(np.mean([tot[str(d)][3:6] for d in P.ids[keep]], 0)).round(3),
        )
        L = moved(L, P.ids[keep], pose[keep])
    save(FOLDER + f"cam_{name}.npz", L)
    sE = np.sqrt(np.diag(Hi))[-6 * ns :].reshape(ns, 2, 3)
    res = []
    for s, n in enumerate(NAMES):
        k = P.sg == s
        v = e[k]
        v = v[np.isfinite(v)]
        res.append(np.median(np.abs(v)) if len(v) else np.nan)
        print(
            f"{n:8s} photos {np.isfinite(e[k]).any(1).sum():3d} resid {res[-1]:.3f}",
            "P0",
            E[s, 0].round(2),
            "P1",
            E[s, 1].round(2),
            "sd",
            sE[s, 0].round(2),
        )
    np.savez(
        FOLDER + f"ba_{name}.npz",
        E=E,
        Hi=Hi[-6 * ns :, -6 * ns :],
        res=np.array(res),
        nb=nb,
        ids=P.ids,
        npht=np.array([np.isfinite(e[P.sg == s]).any(1).sum() for s in range(ns)]),
        e=e,
        ph=P.ph,
        sg=P.sg,
        phi=P.phi,
        resx=P.res,
        dir=P.dir,
    )


if __name__ == "__main__":
    main()
