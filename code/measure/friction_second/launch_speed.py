# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Launch speed and speed in jump 2 of every launch, from the time between the launch mark and jump 2.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/launch_speed.py

Makes the launch speeds in docs/RESULTS.md, chapter 1.6 (launch_statistics.py prints the table).

Input   work/route/launches.json (gather.py), work/photos/ramp.npy, loop.npz
Output  adds vL (launch) and vJ (jump 2), in m/s, to launches.json
Time    about 30 seconds

LOOP_DRAG was read from the output of loop_model.py. JUMP_SCALE puts the model on the speeds measured in jump 2.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import friction_second.loop_model as loop

launches = json.load(open("route/launches.json"))
LOOP_DRAG = dict(C1=0.050, C2=0.041)
JUMP_SCALE = 1.036


def launch_and_jump_speed(d, c=None):
    """launch speed at the mark and jump speed from the time mark -> 60 mm after the edge"""
    c = LOOP_DRAG[d["car"]] if c is None else c
    T = d["tj"] - d["tr"]
    if not np.isfinite(T):
        return np.nan, np.nan
    v = brentq(lambda v: loop.run_loop(v, c)[1][0] - T, 3.4, 5.6, xtol=1e-3)
    return v, loop.run_loop(v, c)[3][0] * JUMP_SCALE


def add_launch_speeds():
    for d in launches:
        d["vL"], d["vJ"] = launch_and_jump_speed(d)
    json.dump(launches, open("route/launches.json", "w"))


if __name__ == "__main__":
    if "vJ" not in launches[0]:
        add_launch_speeds()
