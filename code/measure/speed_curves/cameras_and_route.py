"""Cameras of the four launch clips, the list of launches and the typical runs. Imported by the other scripts of this
folder.

Input   clips/launch_list.py, data/render/typical_run_A.csv and typical_run_B.csv
"""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from clips.launch_list import LAUNCH_SECONDS, SCORES

REPOSITORY = Path(__file__).resolve().parents[3]

# Cameras found by clips/clip_cameras.py: rotation vector and shift in mm. The next line: focal length in pixels, lens
# curvature. The matrix after it turns the frame of track B into the frame of track A.
FOCAL_LENGTH, LENS_CURVATURE = 1760.013367416681, 0.06572647113318174
CAMERAS = {
    "A-D-1": [
        -2.908753935248253,
        0.05138745756265782,
        -0.7665208580813553,
        35.139561253941366,
        273.95301260740735,
        1304.1709187554632,
    ],
    "A-E-2": [
        -2.9072983883143695,
        0.05135912516233031,
        -0.7695812412481945,
        36.344999349777176,
        274.3112790425888,
        1301.2048702835625,
    ],
    "B-D-3": [
        -2.8939331275956537,
        0.04622879317525848,
        -0.8488887478655603,
        -49.096811646097876,
        281.25550142396406,
        1323.833511573894,
    ],
    "B-E-4": [
        -2.8929770557209724,
        0.0454847302529705,
        -0.855106426581665,
        -47.98157787301441,
        281.5192206074734,
        1321.7653791099526,
    ],
}
B_TO_A = np.array(
    [
        [1.00346195e00, -3.06904302e-03, -6.16430015e-05, 2.06982771e-01],
        [3.06900358e-03, 1.00346176e00, -6.32264689e-04, -1.62123900e00],
        [6.35764449e-05, 6.32073202e-04, 1.00346645e00, -6.51749457e-01],
        [0, 0, 0, 1],
    ]
)
A_TO_B = np.linalg.inv(B_TO_A)


def launches():
    """all 89 launches in the order of data/launches.csv, with their start in seconds of the video"""
    out = []
    for clip in LAUNCH_SECONDS:
        both = zip(("C1", "C2"), LAUNCH_SECONDS[clip].split("|"), SCORES[clip].split())
        for car, seconds, scores in both:
            assert len(seconds.split()) == len(scores)
            for i, (start, score) in enumerate(zip(seconds.split(), scores)):
                out.append(dict(clip=clip, track=clip[0], car=car, cells=clip[2], i=i, start=float(start), score=score))
    return out


def to_pixels(clip, points):
    """points in the frame of track A in mm -> places in the 1920 x 1080 picture"""
    points = np.asarray(points, float).reshape(-1, 3)
    if clip[0] == "B":
        points = points @ A_TO_B[:3, :3].T + A_TO_B[:3, 3]
    camera = np.array(CAMERAS[clip])
    q = points @ Rotation.from_rotvec(camera[:3]).as_matrix().T + camera[3:]
    a = q[:, :2] / q[:, 2:]
    r2 = (a**2).sum(1)
    return a * (1 + LENS_CURVATURE * r2)[:, None] * FOCAL_LENGTH + [960, 540]


def typical_run(track):
    """one run of car C2: time in s, place along the route in mm, position in mm, direction to the roof"""
    with open(REPOSITORY / f"data/render/typical_run_{track}.csv", newline="") as h:
        rows = list(csv.DictReader(h))
    get = lambda *names: np.array([[float(r[n]) for n in names] for r in rows])
    # 480 rows per second; the times in the file are rounded
    time = np.arange(len(rows)) / 480
    return time, get("place_mm")[:, 0], get("x_mm", "y_mm", "z_mm"), get("up_x", "up_y", "up_z")
