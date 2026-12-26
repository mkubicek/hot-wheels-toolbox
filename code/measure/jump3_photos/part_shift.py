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
"""Finds how far the blue road and the green ramp sit from the places of another run, each part on its own.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/part_shift.py <track> <half> <run to start from> <name>

Input   work/jump3_photos/ba_<run>.npz, photos and cameras
Output  work/jump3_photos/tmpl_<name>.npz: start lines for adjust_rounds.py
Time    10 to 30 seconds
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.edges as S2
from jump3_photos.adjustment import Profiles, first_shift
from jump3_photos.edge_profiles import cut_profiles
from jump3_photos.jump_frame import FOLDER, photos_of_track


def main():
    tag, half, tmpl, name = sys.argv[1:5]
    half = "" if half == "-" else half
    z0 = np.load(FOLDER + f"ba_{tmpl}.npz")
    E = z0["E"].copy()
    good = z0["npht"] >= 15
    good[S2.NAMES.index("j_mid")] = False
    lim = float(os.environ.get("LIM", "5"))
    L = photos_of_track(tag, half)
    fn = FOLDER + f"pf_{name}.npz"
    cut_profiles(tag, L, E, lim + 1.5, fn)
    P = Profiles(np.load(fn), S2.TYPE, S2.ANGLES, S2.SIDE)
    out = {}
    for nm, sel in (("blue", S2.BLUE & good), ("green", (~S2.BLUE) & good)):
        q, sc = first_shift(P, sel, lim=lim, step=0.12)
        rows = []
        A = []
        y = []
        ii = []
        for i, d in enumerate(P.ids):
            k = np.where((P.ph == i) & P.ok & sel[P.sg])[0]
            if len(k) < 6 or sc[i] < 0.4:
                continue
            v = P.dir[k].mean(0)
            v /= np.linalg.norm(v)
            e1 = np.cross(v, [0, 1.0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(e1, v)
            A += [e1, e2]
            y += [q[i] @ e1, q[i] @ e2]
            ii += [i, i]
            rows.append((d, len(k), sc[i], q[i] @ e1, q[i] @ e2))
        A = np.array(A)
        y = np.array(y)
        w = np.ones(len(y))
        for _ in range(60):
            x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            e = y - A @ x
            s = max(1.4826 * np.median(np.abs(e)), 0.1)
            w = 1 / (1 + (e / (1.5 * s)) ** 2)
        print(
            f"{tag}{half} {nm}: moved by d {x[0]:+.2f} h {x[1]:+.2f} n {x[2]:+.2f}, scatter {s:.2f}, photos "
            f"{len(rows)}, in line {np.sum(np.abs(e) < 3 * s) // 2}"
        )
        out[nm] = x
    E[S2.BLUE] += out["blue"]
    E[~S2.BLUE] += out["green"]
    np.savez(FOLDER + f"tmpl_{name}.npz", E=E)


if __name__ == "__main__":
    main()
