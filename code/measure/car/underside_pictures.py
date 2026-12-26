# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Median pictures of both cars from below in one system of coordinates, 0.05 plate units per pixel.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/underside_pictures.py <name> <0|1> <height> [<height> ...]

The published run was "f 1 0 2.3": free centre of the lens, planes at the plate and at the axles.

Input   the two underside clips (private), the files of joint_calibration.py
Output  work/car/um_<name>.npz (calibration for the next scripts), um_<name>_<car>_<height>.png
Time    about 30 seconds per run

A plate unit is the length unit of the calibration, about 0.95 mm (size_in_clips.py).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()

from car.joint_calibration import FOLDER, calibrate
from car.plate_tools import CENTRE

cv2.setNumThreads(1)
tag = sys.argv[1]
r = calibrate(45, cshift=sys.argv[2] == "1", verbose=False)
zs = [float(a) for a in sys.argv[3:]]
CLIP = dict(c1="underside_C1", c2="underside_C2")
s = 20.0
w, h = 900, 1560
c = r["Y"][:, :2].mean(0)
gx, gy = np.meshgrid((np.arange(w) - w / 2) / s + c[0], (np.arange(h) - h / 2 + 20) / s + c[1])
R = Ro.from_rotvec(r["p"][:, :3]).as_matrix()
np.savez(
    FOLDER + f"um_{tag}.npz",
    c=c,
    s=s,
    w=w,
    h=h,
    p=r["p"],
    f=r["f"],
    k=r["k"],
    cs=r["cs"],
    clip=r["clip"],
    i=[a[1] for a in r["S"]],
    Y=r["Y"],
    g=r["g"],
)
for q, n in enumerate(("c1", "c2")):
    J = [j for j in range(len(r["S"])) if r["clip"][j] == q and np.sqrt((r["e"][j] ** 2).mean()) < 0.35]
    idx = {r["S"][j][1]: j for j in J}
    cap = cv2.VideoCapture(private_file(CLIP[n]))
    i = -1
    IM = {}
    while cap.grab():
        i += 1
        if i in idx:
            IM[i] = cap.retrieve()[1][100:1250, 150:900]
    for z in zs:
        X = np.stack([gx, gy, np.full_like(gx, z)], -1).reshape(-1, 3)
        A = []
        for i, j in idx.items():
            P = X @ R[j].T + r["p"][j, 3:]
            a = P[:, :2] / P[:, 2:]
            u = (
                (a * (1 + r["k"] * (a**2).sum(1, keepdims=True)) * r["f"] + CENTRE + r["cs"][q] - [150, 100])
                .reshape(h, w, 2)
                .astype(np.float32)
            )
            A.append(cv2.remap(IM[i], u[..., 0], u[..., 1], cv2.INTER_LINEAR))
        cv2.imwrite(FOLDER + f"um_{tag}_{n}_{z:.1f}.png", np.median(np.array(A), 0).astype(np.uint8))
    print(n, len(idx), "frames")
