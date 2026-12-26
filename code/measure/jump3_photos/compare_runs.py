# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Compares the edges of two runs after the best fit of movement, turn and size.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/compare_runs.py <run>:<run> [<run>:<run> ...]

Input   work/jump3_photos/ba_<run>.npz
Output  movement, turn, size and what is left over in mm: for all edges, for the blue road and for the green ramp.
        Run against run and half against half of the photos, this shows how well the shape repeats.
Time    about 2 seconds
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.edges as S2

FOLDER = "jump3_photos/"


def lines(k):
    z = np.load(FOLDER + f"ba_{k}.npz")
    return z["E"], z["npht"]


def compare(a, b, sel=None, scale=True, verbose=True):
    Ea, na = lines(a)
    Eb, nb = lines(b)
    C = np.array([30.0, 250, 0])
    use = (na >= 8) & (nb >= 8)
    if sel is not None:
        use &= sel
    ks = np.where(use)[0]

    def pts(E, k):
        return E[k, 0] + np.array([0.15, 0.5, 0.85])[:, None] * (E[k, 1] - E[k, 0])

    def res(x, full=False):
        R = Ro.from_rotvec(x[:3]).as_matrix()
        s = np.exp(x[6]) if scale else 1.0
        out = []
        for k in ks:
            p = (pts(Eb, k) - C) @ R.T * s + C + x[3:6]
            t = Ea[k, 1] - Ea[k, 0]
            t /= np.linalg.norm(t)
            q = p - Ea[k, 0]
            q = q - (q @ t)[:, None] * t
            out.append(q)
        out = np.array(out)
        return out if full else out.ravel()

    r = least_squares(res, np.zeros(7), loss="soft_l1", f_scale=0.15)
    x = r.x
    q = res(x, True)
    if verbose:
        print(
            f"{b} onto {a}: turn about d {np.degrees(x[0]):+.2f}  up {np.degrees(x[1]):+.2f}  n "
            f"{np.degrees(x[2]):+.2f} deg, move d {x[3]:+.2f} h {x[4]:+.2f} n {x[5]:+.2f}, size {100 * x[6]:+.2f} %, "
            f"left over rms d {np.sqrt((q[..., 0] ** 2).mean()):.2f} h {np.sqrt((q[..., 1] ** 2).mean()):.2f} n "
            f"{np.sqrt((q[..., 2] ** 2).mean()):.2f} mm ({len(ks)} lines)"
        )
    return x, ks, q


if __name__ == "__main__":
    for p in sys.argv[1:]:
        a, b = p.split(":")
        compare(a, b)
        compare(a, b, sel=S2.BLUE)
        compare(a, b, sel=~S2.BLUE)
