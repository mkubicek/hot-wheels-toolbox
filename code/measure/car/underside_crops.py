# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Straightened pictures of a part of the car from below, for every calibrated picture of the clips.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/underside_crops.py

Input   the two underside clips (private), work/car/um_f.npz (underside_pictures.py)
Output  the places of the camera in the frame of the car. tail_and_nose.py and wheel_angles_by_frame.py import crops().
Time    about 10 seconds

Frame of the car, in plate units: x forward from the rear axle, y up from the base plate, z to the right.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()

import car.plate_tools as ucal

cv2.setNumThreads(1)
FOLDER = "car/"
z = np.load(FOLDER + "um_f.npz")

CENTRE = ucal.CENTRE
c = z["c"]
s = 20.0
p = z["p"]
f = float(z["f"])
k = float(z["k"])
cs = z["cs"]
CLIP_OF_PICTURE = z["clip"]
PICTURE = z["i"]
R = Ro.from_rotvec(p[:, :3]).as_matrix()
np.set_printoptions(precision=2, suppress=True, linewidth=200)
CAMERA = np.einsum("nji,nj->ni", R, -p[:, 3:])
CAMERA_AT = np.c_[
    23.35 - (CAMERA[:, 1] - c[1]), CAMERA[:, 2], -2.65 - (CAMERA[:, 0] - c[0])
]  # camera in car frame x,y,z
for q in (0, 1):
    a = CAMERA_AT[CLIP_OF_PICTURE == q]
    print(
        "C%d" % (q + 1),
        "frames",
        len(a),
        "camera x %.1f..%.1f (median %.1f) y %.0f..%.0f z %.1f..%.1f (median %.1f)"
        % (
            a[:, 0].min(),
            a[:, 0].max(),
            np.median(a[:, 0]),
            a[:, 1].min(),
            a[:, 1].max(),
            a[:, 2].min(),
            a[:, 2].max(),
            np.median(a[:, 2]),
        ),
    )
CLIP = dict(c1="underside_C1", c2="underside_C2")


def crops(q, xr, zr, y0, st=0.05):  # rectified crops (x along rows) in the plane y0
    J = np.flatnonzero(CLIP_OF_PICTURE == q)
    cap = cv2.VideoCapture(private_file(CLIP["c%d" % (q + 1)]))
    i = -1
    IM = {}
    want = {int(PICTURE[j]): j for j in J}
    while cap.grab():
        i += 1
        if i in want:
            IM[want[i]] = cap.retrieve()[1]
    x = np.arange(*xr, st)
    zz = np.arange(*zr, st)
    gx, gz = np.meshgrid(x, zz, indexing="ij")
    Q = np.stack([c[0] - 2.65 - gz, c[1] + 23.35 - gx, np.full_like(gx, y0)], -1).reshape(-1, 3)
    out = {}
    for j, im in IM.items():
        P = Q @ R[j].T + p[j, 3:]
        a = P[:, :2] / P[:, 2:]
        u = (a * (1 + k * (a**2).sum(1, keepdims=True)) * f + CENTRE + cs[q]).reshape(*gx.shape, 2).astype(np.float32)
        out[j] = cv2.remap(im, u[..., 0], u[..., 1], cv2.INTER_CUBIC)
    return x, zz, out
