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
"""Cuts profiles across the edge of the ramp and the landing edge out of every photo of a run.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/lip_outlines.py <out.pkl> <track>:<run>:<shift>:<shift>

The shifts (d,height,n in mm, first the blue road, then the green ramp) move the guessed lines of A to the other track.
They are 0,0,0:0,0,0 for A and -0.4,0.2,0:-1.5,-1.2,0 for B.

Input   work/jump3_photos/cam_<run>.npz, photos
        HALF (environment variable): 1 or 2 for the runs with half of the photos
Output  work/jump3_photos/<out.pkl>
Time    about 10 seconds per run
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos.jump_frame import FOLDER
from jump3_photos.line_profiles import line_profiles
from jump3_photos.moved_cameras import load


def main():
    out = {}
    for a in sys.argv[2:]:
        tag, cf, b, g = a.split(":")
        L = load(tag, FOLDER + f"cam_{cf}.npz", os.environ.get("HALF", ""))
        sh = dict(b=np.array(list(map(float, b.split(",")))), g=np.array(list(map(float, g.split(",")))))
        for nm, P0, P1, w in (
            ("b", (58.0, 233.0, -34), (58.0, 233.0, 26), (-1, 0.3, 0)),
            ("g", (-3.0, 265.5, -18), (-3.0, 265.5, 14.0), (1, 0.3, 0)),
        ):
            o = sh[nm]
            R = line_profiles(tag, L, np.array(P0) + o, np.array(P1) + o, w, NP=60 if nm == "b" else 64)
            out[tag + nm] = dict(R=R, P0=np.array(P0) + o, P1=np.array(P1) + o)
            print(tag, nm, len(R), "photos")
    pickle.dump(out, open(FOLDER + sys.argv[1], "wb"))


if __name__ == "__main__":
    main()
