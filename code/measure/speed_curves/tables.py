# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Writes launches.csv and speed_curves.csv as they are in data/, and compares them with the published files.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/speed_curves/tables.py

Input   work/speed_curves/speeds.npz; data/launches.csv, data/speed_curves.csv for the comparison
Output  work/speed_curves/launches.csv, speed_curves.csv, and how many values differ. Takes one second.

The scores were given by eye from the clips, see clips/launch_list.py.
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


DATA = Path(__file__).resolve().parents[3] / "data"
MEANING = {
    "R": "full lap",
    "Y": "stopped at the roller entrance",
    "X": "fell off at the exit of the lower bend",
    "B": "stalled on the lower road",
    "M": "missed the landing of jump 3",
    "-": "not scored, motor already off",
}
HEAD = [
    "launch",
    "clip",
    "number_in_clip",
    "track",
    "cells",
    "car",
    "score",
    "meaning",
    "stayed_on_lower_road",
    "got_round_lower_bend",
    "seconds_after_first_launch",
    "speed_after_rollers_m_s",
    "speed_loop_top_m_s",
    "speed_before_upper_bend_m_s",
    "speed_end_of_upper_bend_m_s",
    "speed_edge_jump_3_m_s",
    "time_rollers_to_jump_3_ms",
    "scatter_pictures",
]
z = np.load("speed_curves/speeds.npz")
places, speed, time = z["places"].astype(float), z["V"] / 1000, z["t"]
rows, count, first = [], {}, {}
for j in range(len(speed)):
    clip = int(str(z["clip"][j])[-1])
    count[clip] = count.get(clip, 0) + 1
    first.setdefault(clip, z["start"][j])
    at = lambda values, place: float(np.interp(place, places, values[j]))
    score = str(z["score"][j])
    rows.append(
        [f"{clip}-{count[clip]:02d}", clip, count[clip], z["track"][j], z["cells"][j], z["car"][j], score]
        + [MEANING[score], "no" if score == "M" else "yes", "yes" if score in "RYX-" else "no"]
        + [f"{(z['start'][j] - first[clip]) / 5:.1f}"]  # the clips are slowed down five times
        + [f"{at(speed, place):.3f}" for place in (370, 980, 1700, 2250, 2350)]
        + [f"{1000 * (at(time, 2350) - at(time, 370)):.0f}", f"{z['scatter'][j]:.2f}"]
    )
keep = (places >= 60) & (places <= 2352)
curves = [[f"{p:.0f}", *(f"{v:.3f}" for v in row)] for p, row in zip(places[keep], speed[:, keep].T)]

for name, table in (
    ("launches.csv", [HEAD, *rows]),
    ("speed_curves.csv", [["place_mm", *(r[0] for r in rows)], *curves]),
):
    with open(f"speed_curves/{name}", "w", newline="") as h:
        csv.writer(h, lineterminator="\n").writerows(table)
    with open(DATA / name, newline="") as h:
        published = list(csv.reader(h))
    table = [[str(v) for v in row] for row in table]
    different = [(a, b) for new, old in zip(table, published) for a, b in zip(new, old) if a != b]
    same_size = [len(r) for r in table] == [len(r) for r in published]
    print(name, len(table) - 1, "rows,", len(different), "values differ,", "same size" if same_size else "OTHER SIZE")
    print(*different[:5])
