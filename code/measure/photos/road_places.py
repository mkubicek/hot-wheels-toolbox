# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""The flat pieces of road that road_pieces.py measures; places read by hand.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/road_places.py

Input   work/photos/joints.json
Output  work/photos/places.json
Time    less than 1 second
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


joints = json.load(open("photos/joints.json"))
places = dict(
    loop_end=dict(at=[-112.5, -37.5], y=316, dir=[-0.52, -0.854]),
    bend_entry=dict(at=[-181, -136], y=281, dir=[0.56, 0.828]),
    green_end=dict(at=[-106, -74], y=276, dir=[-0.87, 0.493]),
    lower_start=dict(at=[-158, -42], y=235, dir=[0.85, -0.527]),
)
for k, n in (("1st blue", "j1"), ("2nd blue", "j2"), ("3rd blue", "j3"), ("to green", "j4")):
    places[n] = dict(at=[joints[k]["at"][0], joints[k]["at"][2]], y=joints[k]["at"][1], dir=joints[k]["dir"])
json.dump(places, open("photos/places.json", "w"))
print(places)
