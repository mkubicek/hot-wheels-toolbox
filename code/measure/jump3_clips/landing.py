# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""The landing with roll: median curves per group, and the rear wheels against the edge of the lower road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/landing.py

Input   work/jump3_clips/trk7/ (track_roll.py), scal.pkl
Output  tables: height, pitch (33 to 38 degrees at the touch), yaw and roll (23 to 25 degrees) picture by picture
Time    less than 10 seconds
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER
from jump3_clips.painted_car import DEGREE, rotation
from jump3_clips.road_contact import CAR_LENGTH, WHEEL_RADIUS
from jump3_clips.split_limit import LAUNCH_NUMBERS
from jump3_clips.take_off_speed import MASS_BEHIND_NOSE, MASS_HEIGHT
from jump3_clips.track_roll import road_surface, wheel_places

MASS = np.array([CAR_LENGTH / 2 - MASS_BEHIND_NOSE, 0.0, MASS_HEIGHT - 9.0])
BY_LAUNCH = {o["key"]: o for o in LAUNCH_NUMBERS}


def read_roll_track(key, trk="trk7"):
    f = FOLDER + f"{trk}/{key[0]}_{key[1]:02d}.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    K = z["k"]
    P = z["P"]
    W = np.array([np.stack(wheel_places(p)) for p in P])
    C = np.array([[p[0], p[1], p[4]] + (rotation(p) @ MASS)[[0, 2, 1]] for p in P])
    return dict(
        k=K,
        P=P,
        cen=W[:, 0],
        low=W[:, 1],
        com=C,
        tc=float(z["tc"]),
        se=z["se"],
        cost=z["cost"],
        cost0=z["cost0"],
        Ts=z["Ts"],
    )


def median(x):
    return np.nanmedian(x, 0)


if __name__ == "__main__":
    t = np.arange(-3, 17)
    G = {}
    for key, o in BY_LAUNCH.items():
        if key in (("A-D-1", 11), ("B-D-3", 5)):
            continue
        z = read_roll_track(key)
        if z is None:
            continue
        g = o["track"] + o["car"] + ("M" if o["sc"] == "M" else ("s" if o["sc"] == "B" else "t"))
        T = o["track"]
        air = np.array([[c[1] - WHEEL_RADIUS - road_surface(T, c[0], c[2]) for c in w] for w in z["cen"]])
        f = lambda y: np.where(
            (z["tc"] + t >= z["k"][0] - 0.5) & (z["tc"] + t <= z["k"][-1] + 0.5),
            np.interp(z["tc"] + t, z["k"], y),
            np.nan,
        )
        G.setdefault(g, []).append(
            np.array(
                [
                    f(z["com"][:, 0]),
                    f(z["com"][:, 1]),
                    f(z["P"][:, 2] / DEGREE),
                    f(z["P"][:, 3] / DEGREE),
                    f(z["P"][:, 5] / DEGREE),
                    f(z["cen"][:, 2, 0]),
                    f(air[:, 2]),
                    f(z["cen"][:, 3, 0]),
                    f(air[:, 3]),
                    f(z["P"][:, 4]),
                    f(air[:, 0]),
                    f(air[:, 1]),
                ]
            )
        )
    names = [
        "d com",
        "h com",
        "pitch",
        "yaw",
        "roll",
        "d nearR",
        "air nearR",
        "d farR",
        "air farR",
        "side",
        "air nearF",
        "air farF",
    ]
    for g in ("AC2s", "BC1s", "BC1t", "BC2t", "AC1M", "BC1M", "AC2M"):
        if g not in G:
            continue
        A = np.array(G[g])
        c = np.isfinite(A[:, 0]).sum(0)
        m = median(A)
        dv = median(np.diff(A[:, 0], axis=1))
        print(g, len(A))
        print("   t        ", " ".join("%4d" % x for x in t))
        print("   step com ", " ".join("%4.1f" % x if n > len(A) / 2 else "  . " for x, n in zip(dv, c[1:])))
        for n, y in zip(names, m):
            print("   %-9s" % n, " ".join("%4.0f" % x if q > len(A) / 2 else "  . " for x, q in zip(y, c)))
