# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed on the green ramp for every launch: one straight line through the places of the rear axle.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/ramp_speed.py

Input   work/jump3_clips/nosetmp.npz, trk6/
Output  a table per group. launch_numbers.py imports rear_axle_places().
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER, KEYS, LAUNCHES
from jump3_clips.nose_places import NOSES, nose_in_mm
from jump3_clips.ramp_tools import pose_on_ramp
from jump3_clips.road_contact import CAR_LENGTH, REAR_AXLE, WHEEL_RADIUS, point_of_car

NOSE_TO_TRACK = {"A-D-1": -0.82, "A-E-2": 0.24, "B-D-3": -1.23, "B-E-4": -1.15}
AXLE_BEHIND_MIDDLE = REAR_AXLE - CAR_LENGTH / 2  # axle distance behind the middle


def rear_axle_places(key):
    """k, place of the rear axle along the ramp from both sources, source flag, place of the middle"""
    out = []
    if f"{key[0]}_{key[1]:02d}" in NOSES.files:
        for r in nose_in_mm(key):
            if r[3] > 0.5 and r[1] < -22:
                h, th = pose_on_ramp(key[0][0], r[1])
                out.append(
                    (
                        r[0],
                        r[1]
                        + NOSE_TO_TRACK[key[0]]
                        - AXLE_BEHIND_MIDDLE * np.cos(th)
                        + (WHEEL_RADIUS - 9.0) * np.sin(th),
                        0,
                        r[1] + NOSE_TO_TRACK[key[0]],
                        np.degrees(th),
                    )
                )
    z = np.load(FOLDER + f"trk6/{key[0]}_{key[1]:02d}.npz")
    for k, p in zip(z["k"], z["P"]):
        dr = point_of_car(p, REAR_AXLE, WHEEL_RADIUS)[0]
        if dr > 1.5:
            break
        out.append((k, dr, 1, p[0], np.degrees(p[2])))
    a = np.array(out)
    # one value per frame: where both exist take the track
    K = sorted(set(a[:, 0]))
    return np.array([a[(a[:, 0] == k)][-1] for k in K])


if __name__ == "__main__":
    for g in (("A", "C2"), ("B", "C2"), ("B", "C1"), ("A", "C1")):
        res = {}
        V = []
        for key in KEYS:
            if (key[0][0], LAUNCHES[key]["car"]) != g or key == ("A-D-1", 11):
                continue
            a = rear_axle_places(key)
            m = a[:, 1] < -6
            p = np.polyfit(a[m, 0], a[m, 1], 1)
            V.append((p[0], np.std(a[m, 1] - np.polyval(p, a[m, 0])), m.sum()))
            for r in a:
                res.setdefault(int(np.floor(r[1] / 6.0)), []).append(r[1] - np.polyval(p, r[0]))
        V = np.array(V)
        print(
            g,
            "v %.2f mm/frame (scatter %.2f), rest %.2f mm, frames %.0f"
            % (
                np.median(V[:, 0]),
                1.48 * np.median(np.abs(V[:, 0] - np.median(V[:, 0]))),
                np.median(V[:, 1]),
                np.median(V[:, 2]),
            ),
        )
        print(
            "   mean rest by place of the rear axle: ",
            " ".join("%d:%.2f(%d)" % (6 * b + 3, np.mean(v), len(v)) for b, v in sorted(res.items()) if len(v) > 4),
        )
