"""Shape of the green ramp and its edge, from the photo measurement. Imported by the other scripts of this folder.

Input: work/jump3_photos/geometry.json (jump3_photos/).
"""

import json

import numpy as np

SHAPE = json.load(open("jump3_photos/geometry.json"))["tracks"]


def edge_place(t, n):
    return float(np.interp(n, SHAPE[t]["lips"]["n"], SHAPE[t]["lips"]["green_d"]))


# height in the clips minus height in the photos, in mm
HEIGHT_FIX = dict(A=1.2, B=1.0)
