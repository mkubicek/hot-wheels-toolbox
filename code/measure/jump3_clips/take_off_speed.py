# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Speed at take-off: one straight line through the centre of mass over ramp and flight, until the first touch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/take_off_speed.py

Input   work/jump3_clips/scal.pkl (launch_numbers.py)
Output  the extra offset of the ramp part per clip (typed into speed_limits.py as RAMP_OFFSET), speed and scatter per
        group
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.road_contact import REAR_AXLE, point_of_car
from jump3_clips.split_limit import LAUNCH_NUMBERS

MASS_BEHIND_NOSE = REAR_AXLE - 21.7
MASS_HEIGHT = 7.0  # centre of mass: a guess from the shape (car/), +-1.6 and +-0.8 mm


def centre_of_mass(o):
    return np.array([point_of_car(p, MASS_BEHIND_NOSE, MASS_HEIGHT) for p in o["P"]])


# offset of the ramp part (nose template) against the track, now with the centre of mass on one straight line (rest
# pattern the same for all)
def ramp_and_flight(o, off):
    c = centre_of_mass(o)[:, 0]
    src = o["P"][:, 5]
    K = o["K"]
    kc = (
        o["t_contact"] + o["t0"]
        if np.isfinite(o["t_contact"])
        else (o["t_height"] + o["t0"] if np.isfinite(o["t_height"]) else o["t_rear_off"] + o["t0"] + 2)
    )
    ok = (src != 1) & (K <= kc + 0.1) & (c > -62)
    y = c.copy()
    y[src == 0] += off
    return K[ok], y[ok], src[ok], o["P"][ok]


if __name__ == "__main__":
    import collections

    off = {}
    for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4"):
        q = []
        for o in LAUNCH_NUMBERS:
            if o["clip"] != l or o["key"] in (("A-D-1", 11), ("B-D-3", 5)):
                continue
            K, y, s, _ = ramp_and_flight(o, 0.0)
            if (s == 0).sum() < 3 or (s == 2).sum() < 4:
                continue
            A = np.c_[K, np.ones(len(K)), (s == 0) * 1.0]
            q.append(-np.linalg.lstsq(A, y, rcond=None)[0][2])
        off[l] = np.median(q)
        print(l, "extra offset of the ramp part %.2f+-%.2f" % (np.median(q), 1.25 * np.std(q) / np.sqrt(len(q))))
    for g in ("AC2", "BC2", "BC1", "AC1"):
        R = collections.defaultdict(list)
        V = []
        for o in LAUNCH_NUMBERS:
            if o["track"] + o["car"] != g or o["key"] in (("A-D-1", 11), ("B-D-3", 5)):
                continue
            K, y, s, P = ramp_and_flight(o, off[o["clip"]])
            if len(K) < 8:
                continue
            c, cv = np.polyfit(K, y, 1, cov=True)
            V.append((c[0], np.sqrt(cv[0, 0]), np.std(y - np.polyval(c, K)), len(K)))
            for k, r in zip(K, y - np.polyval(c, K)):
                R[int(np.floor((k - o["t_rear_off"] - o["t0"]) / 1.0))].append(r)
        V = np.array(V)
        print(
            g,
            "v_com %.2f (scatter %.2f) se %.3f rest %.2f frames %.0f"
            % (
                np.median(V[:, 0]),
                1.48 * np.median(np.abs(V[:, 0] - np.median(V[:, 0]))),
                np.median(V[:, 1]),
                np.median(V[:, 2]),
                np.median(V[:, 3]),
            ),
            " rest by time before the rear axle leaves:",
            " ".join("%d:%.2f" % (k, np.mean(v)) for k, v in sorted(R.items()) if len(v) > 5),
        )
