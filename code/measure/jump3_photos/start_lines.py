# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Start lines for the last runs of both tracks, from the runs F1 (A) and E1 (B).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/start_lines.py

Input   work/jump3_photos/ba_F1.npz, ba_E1.npz
Output  work/jump3_photos/start_A.npz, start_B.npz. Corners, arrows and joints of B start from the shape of A, moved by
        the shift of the slots between the two tracks.
Time    less than 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.edges as S2

FOLDER = "jump3_photos/"
A = np.load(FOLDER + "ba_F1.npz")
B = np.load(FOLDER + "ba_E1.npz")
EA = A["E"].copy()
EB = B["E"].copy()
N = S2.NAMES
middle = lambda E, n: E[N.index(n)].mean(0)
blue_shift = np.mean([middle(EB, n) - middle(EA, n) for n in ("s1_near", "s1_far", "s2_near", "s2_far", "s4_near")], 0)
green_shift = np.mean([middle(EB, n) - middle(EA, n) for n in ("g1_near", "g1_far", "g2_near", "g2_far")], 0)
side = np.mean([middle(EB, n)[2] - middle(EA, n)[2] for n in ("s1_l", "s1_r", "s2_l", "s2_r")])
sideg = np.mean([middle(EB, n)[2] - middle(EA, n)[2] for n in ("g1_l", "g1_r", "g2_l", "g2_r")])
print("blue shift", blue_shift.round(2), side.round(2), "green", green_shift.round(2), sideg.round(2))
# creases, chevrons and joints of B start from A's shape; A's gc lines from the crease search
for n in N:
    k = N.index(n)
    if n[:2] == "c_":
        EB[k] = EA[k] + np.r_[blue_shift[:2], side]
    if n[:3] == "gc_" or n[:2] in ("c1", "c2"):
        EB[k] = EA[k] + np.r_[green_shift[:2], sideg]
for n, q in dict(
    gc_r1=[[-80.02, 268.66, 19.56], [-57.01, 268.06, 16.96]],
    gc_r2=[[-55.01, 267.84, 16.94], [-33, 267.6, 15.7]],
    gc_r3=[[-32.5, 267.6, 15.67], [-9.99, 267.3, 14.4]],
).items():
    EA[N.index(n)] = q
    EB[N.index(n)] = np.array(q) + np.r_[green_shift[:2], sideg]
np.savez(FOLDER + "start_A.npz", E=EA)
np.savez(FOLDER + "start_B.npz", E=EB)
