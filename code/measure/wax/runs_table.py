# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT: writes the table of all runs of the wax test, as in data/wax_runs.csv, and compares the two.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/runs_table.py

Input   work/wax/final_0.npz, final_1.npz, air.npz; data/wax_runs.csv for the comparison
Output  work/wax/wax_runs.csv, and a line for every value that differs. Takes one second.

The numbers are the mean of the two cameras. How each run ended was seen in the clip by eye.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.clip_reader import RUN_SECONDS

PUBLISHED = Path(__file__).resolve().parents[3] / "data/wax_runs.csv"
HEAD = [
    "part",
    "run",
    "seconds_in_clip",
    "time_54_cm_of_bend_ms",
    "wall_friction",
    "speed_green_ramp_m_s",
    "speed_before_bend_percent",
    "result",
]
RESULTS = {
    10: "came back, motor already off",
    11: "crossed the third jump, stopped in the lower bend",
    14: "stopped just before the motor, pushed on by hand",
    33: "not counted: car tipped onto its side in the bend; motor off when it came back",
}
both = [np.load(f"wax/final_{camera}.npz") for camera in (0, 1)]
times = (both[0]["T"] + both[1]["T"]) / 2
friction = (both[0]["std"][:, 1] + both[1]["std"][:, 1]) / 2
air = np.load("wax/air.npz")["v"]
column = lambda place: int((place - 1740) / 10)

table = []
for j, seconds in enumerate(RUN_SECONDS):
    numbers = ["", "", "", ""]
    if j < 33:
        numbers = [
            "%.1f" % (times[j, column(2300)] - times[j, column(1760)]),
            "%.3f" % friction[j],
            "%.3f" % (60 / (times[j, column(2360)] - times[j, column(2300)])),
            "%.0f" % (100 * air[j] / air[:11].mean()),
        ]
    part, run = ("before", j + 1) if j < 11 else ("after", j - 10)
    table.append([part, str(run), str(seconds), *numbers, RESULTS.get(j, "full lap")])
with open("wax/wax_runs.csv", "w", newline="") as h:
    csv.writer(h).writerows([HEAD, *table])

with open(PUBLISHED, newline="") as h:
    published = list(csv.reader(h))[1:]
different = 0
for new, old in zip(table, published):
    for name, a, b in zip(HEAD, new, old):
        if a != b and name != "result":
            different += 1
            print(f"{new[0]} {new[1]}, {name}: {a}, published {b}")
print(len(table), "runs,", different, "numbers differ from data/wax_runs.csv")
