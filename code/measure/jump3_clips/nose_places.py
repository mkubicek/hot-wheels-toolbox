# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Turns the nose places of nose_on_ramp.py from pixels into mm along the ramp and joins them to the track of the car.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/nose_places.py

Input   work/jump3_clips/nosetmp.npz (nose_on_ramp.py), trk6/ (track_outline.py)
Output  noise per picture; difference between track and nose place for every clip. The differences are the numbers
        NOSE_TO_TRACK in ramp_speed.py.
Time    about 7 seconds
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.car_model import read_outline
from jump3_clips.launch_reader import FOLDER, KEYS
from jump3_clips.ramp_tools import pose_on_ramp
from jump3_clips.simple_car import place_points, to_pixels

CAR = read_outline("car_outline.json")
NOSES = np.load(FOLDER + "nosetmp.npz")
MIDDLE_PLACE = -36.0
SIDE_SLOPE = -0.028
NOSE = np.array([[0.0, 0.0, 8.0]])


def pixels_along_ramp(l, slope=SIDE_SLOPE):
    b0 = dict(A=-1.9, B=0.0)[l[0]]
    D = np.arange(-70, 5.0, 0.5)
    u = np.array(
        [
            to_pixels(
                l, place_points(NOSE, CAR, d, *pose_on_ramp(l[0], min(d, -24.0)), b0 + slope * (d - MIDDLE_PLACE))
            )[0]
            for d in D
        ]
    )
    u0 = to_pixels(l, place_points(NOSE, CAR, MIDDLE_PLACE, *pose_on_ramp(l[0], MIDDLE_PLACE), b0))[0]
    return D, u - u0


TABLES = {l: pixels_along_ramp(l) for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4")}


def nose_in_mm(key):
    """rows k, d(ramp), rest, weight"""
    a = NOSES[f"{key[0]}_{key[1]:02d}"]
    D, u = TABLES[key[0]]
    o = np.argsort(u[:, 0])
    d = np.interp(a[:, 1], u[o, 0], D[o])
    return np.c_[a[:, 0], d, a[:, 3], a[:, 4], a[:, 2] - np.interp(a[:, 1], u[o, 0], u[o, 1])]


if __name__ == "__main__":
    np.set_printoptions(linewidth=200, precision=2, suppress=True)
    sd = []
    off = {}
    for key in KEYS:
        if key == ("A-D-1", 11):
            continue
        a = nose_in_mm(key)
        D = {int(r[0]): r for r in a if r[3] > 0.5 and r[1] < -22}
        z = np.load(FOLDER + f"trk6/{key[0]}_{key[1]:02d}.npz")
        T = {int(k): p[0] for k, p in zip(z["k"], z["P"]) if p[0] < 16}
        for k in D:
            if k - 1 in D and k + 1 in D:
                sd.append((D[k + 1][1] - 2 * D[k][1] + D[k - 1][1], D[k][3]))
        k1 = sorted(D)
        k2 = [k for k in sorted(T) if k <= max(k1) + 9][:5]
        if len(k1) >= 3 and len(k2) >= 4:
            v = (np.polyfit(k1, [D[k][1] for k in k1], 1)[0] + np.polyfit(k2, [T[k] for k in k2], 1)[0]) / 2
            off.setdefault(key[0], []).append(
                np.mean([T[k] for k in k2]) - np.mean([D[k][1] for k in k1]) - v * (np.mean(k2) - np.mean(k1))
            )
    sd = np.array(sd)
    print(
        "noise per frame from second differences %.2f mm (n=%d)"
        % (1.48 * np.median(np.abs(sd[:, 0])) / np.sqrt(6), len(sd))
    )
    for l, o in off.items():
        print(
            l,
            "track minus nose place: %.2f, scatter %.2f, n %d"
            % (np.median(o), 1.48 * np.median(np.abs(o - np.median(o))), len(o)),
        )
    print(nose_in_mm(("A-E-2", 18)))
    print(nose_in_mm(("B-E-4", 15)))
