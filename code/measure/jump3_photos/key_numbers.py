# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""RESULT: the numbers of jump 3 with their total errors, chapter 1.4 of docs/RESULTS.md.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/key_numbers.py

Input   work/jump3_photos/geometry.json (geometry_file.py)
Output  work/jump3_photos/result.json and a list on the screen; geometry.json gets the total errors
Time    some seconds

Gap and drop are calculated here. The other numbers of the list were typed from the outputs of smooth_surfaces.py,
zone_surface.py and geometry_file.py. The published gap (A 60.0, B 60.9 mm) and drop (30.3 and 29.3 mm) are those along
the path of the car, "side_view_along_the_car_path" in geometry.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


FOLDER = "jump3_photos/"
J = json.load(open(FOLDER + "geometry.json"))
NUMBERS = []


def add(name, v, sd, unit, how):
    NUMBERS.append(
        dict(name=name, value=round(float(v), 3), sd=None if sd is None else round(float(sd), 3), unit=unit, how=how)
    )


total_error = lambda a, *b: float(np.sqrt(a * a + sum(x * x for x in b)))
for t in "AB":
    T = J["tracks"][t]
    P = {"A": "58-66 photos per line", "B": "20-28 photos per line"}[t]
    for n, k in (("-12", "left"), ("+0", "middle"), ("+12", "right")):
        q = T["gap_drop"][n]
        q["gap_sd_total"] = round(total_error(q["gap_sd"], 0.007 * q["gap"]), 2)
        q["drop_sd_total"] = round(total_error(q["drop_sd"], 0.007 * q["drop"], q["gap"] * np.radians(0.3)), 2)
        add(
            f"{t} jump 3 gap at n={int(n)}",
            q["gap"],
            q["gap_sd_total"],
            "mm",
            f"measured: both lips as straight edges, sub-pixel, locally adjusted cameras; repeatability between runs "
            f"and photo halves {q['gap_sd']} mm, rest is the common scale error 0.7 %",
        )
        add(
            f"{t} jump 3 drop at n={int(n)}",
            q["drop"],
            q["drop_sd_total"],
            "mm",
            f"measured as the gap; repeatability {q['drop_sd']} mm, rest is scale 0.7 % and vertical direction 0.3 deg",
        )
for n, v, sd, u, h in [
    (
        "B minus A: gap in the middle",
        1.0,
        0.3,
        "mm",
        "measured; 0.1-0.25 mm of it may be scale, because the same moulded parts measure 0.3-0.65 % larger on B",
    ),
    ("B minus A: drop in the middle", -1.0, 0.35, "mm", "measured"),
    ("B minus A: height of the lower road at its front edge", 0.1, 0.2, "mm", "measured"),
    (
        "B minus A: height of the lower road at slot 1 (d 117-126)",
        -1.7,
        0.35,
        "mm",
        "measured, confirmed with the untouched global cameras (-1.5); B mesh is 1-2 mm too high here",
    ),
    (
        "A ramp slope at the edge, middle (downhill negative)",
        -1.9,
        0.35,
        "deg",
        "measured, smooth surface through all ramp lines",
    ),
    (
        "B ramp slope at the edge, middle",
        -1.7,
        0.8,
        "deg",
        "measured, best run and spread between runs (mean of all runs -1.3)",
    ),
    ("A ramp mean slope over the last 45 mm", -2.45, 0.2, "deg", "measured"),
    ("B ramp mean slope over the last 45 mm", -2.25, 0.4, "deg", "measured"),
    ("A ramp mean slope d -80 to edge", -2.9, 0.2, "deg", "measured"),
    ("B ramp mean slope d -80 to edge", -3.0, 0.3, "deg", "measured"),
    (
        "A ramp cross slope at the edge (right side higher)",
        3.4,
        0.3,
        "deg",
        "measured; at d -85 it is -1.9, the ramp is twisted",
    ),
    ("B ramp cross slope at the edge (right side higher)", 1.8, 0.5, "deg", "measured; at d -85 about 0 to -0.9"),
    ("A green edge skewed (right end further forward)", 3.7, 0.3, "deg", "measured from the lip line"),
    ("B green edge skewed (right end further forward)", 3.2, 0.7, "deg", "measured, runs give 2.5 to 4"),
    (
        "ramp axis points to the left of the d direction",
        2.8,
        0.8,
        "deg",
        "measured from the floor corners, last 65 mm, both tracks",
    ),
    ("A sideways position n of the ramp middle at the edge", -2.6, 0.6, "mm", "measured"),
    ("B sideways position n of the ramp middle at the edge", -0.4, 0.8, "mm", "measured"),
    ("ramp floor width at the edge", 33.1, 0.9, "mm", "measured, right corner sharp, left corner soft; 34.7 at d -66"),
    ("ramp left wall height", 23.3, 0.7, "mm", "measured"),
    ("ramp right wall height at the edge", 12.3, 0.7, "mm", "measured; 10.5 at d -86"),
    (
        "radius of the upper edge of both lips",
        0.5,
        0.4,
        "mm",
        "measured from the brightness profile in close-ups, same for ramp and lower road",
    ),
    ("thickness of the lower road at its front edge", 1.2, 0.2, "mm", "measured in close-ups"),
    ("thickness of the ramp plate at its edge", 1.75, 0.3, "mm", "estimated from close-ups"),
    ("A lower road slope, front edge to slot 1, middle", -1.4, 0.15, "deg", "measured"),
    ("B lower road slope, front edge to slot 1, middle", -3.0, 0.3, "deg", "measured"),
    ("A lower road height at front edge, middle", 234.64, 0.3, "mm", "measured, frame height y"),
    ("A lower road height at slot 1, middle", 233.15, 0.3, "mm", "measured"),
    ("A lower road height at the joint, middle", 232.3, 0.35, "mm", "measured"),
    ("B lower road height at front edge, middle", 234.74, 0.35, "mm", "measured"),
    ("B lower road height at slot 1, middle", 231.6, 0.35, "mm", "measured"),
    ("B lower road height at the joint, middle", 230.9, 0.4, "mm", "measured"),
    (
        "A lower road cross slope at slot 1 (right side lower)",
        2.7,
        0.3,
        "deg",
        "measured; 0 at the front edge, 5.9 at the joint",
    ),
    (
        "B lower road cross slope at slot 1 (right side lower)",
        3.5,
        0.4,
        "deg",
        "measured; 1.3 at the front edge, 6.3 at the joint",
    ),
    ("lower road floor width at the front edge", 61.0, 1.0, "mm", "measured"),
    (
        "lower road floor width at slot 1",
        50.5,
        1.0,
        "mm",
        "measured; left corner triangulated from the darkest line and read on a mm grid",
    ),
    ("lower road floor width at the joint", 41.0, 1.0, "mm", "measured"),
    (
        "lower road left wall height",
        20.5,
        0.7,
        "mm",
        "measured; 20 at the front, 21.8 at the joint; leans 1 mm (front) to 6 mm (joint) in over the road",
    ),
    (
        "lower road right wall height at the front edge",
        13.5,
        0.6,
        "mm",
        "measured; 10 at the joint; leans 8 mm outward",
    ),
    (
        "slot 1 starts behind the front edge",
        59.7,
        0.3,
        "mm",
        "measured, both tracks; slots 8.7, 8.7 and 6.6 mm long, 13 wide, starting 59.7, 78.5, 95.5 behind the edge",
    ),
    (
        "first road joint behind the front edge, middle",
        115.5,
        0.4,
        "mm",
        "measured, both tracks; open gap 0.55-0.65 mm",
    ),
    (
        "A step at the first joint (down in driving direction)",
        0.05,
        0.15,
        "mm",
        "measured on the right half; left half only to 0.5 mm",
    ),
    ("B step down at the first joint at n=+13 to +17", 0.3, 0.15, "mm", "measured; none at n=+6"),
    (
        "floor width behind the joint",
        38.0,
        1.5,
        "mm",
        "measured right corner, left corner triangulated from the shading",
    ),
    (
        "radius of the road middle behind the joint",
        128.0,
        8.0,
        "mm",
        "derived from the right corner line, bend to the right",
    ),
    (
        "mean bank behind the joint (right side lower)",
        9.5,
        2.0,
        "deg",
        "derived: left corner 6.5 (sd 1.2) mm above the right one over 38 mm",
    ),
    ("smooth length of the lower road before slot 1", 59.4, 0.3, "mm", "measured"),
    (
        "free height under a strip that sticks out into the gap",
        35.0,
        5.0,
        "mm",
        "measured from mesh and photos: green arms at h 160-203",
    ),
    ("plain free underside behind the front edge", 45.0, 5.0, "mm", "seen in photos from below"),
    (
        "room between a car on jump 3 and the wheels of a car on jump 2",
        6.5,
        3.0,
        "mm",
        "derived: jump-2 line at 3.3 m/s about 30 mm above the ramp, car roof 22-25 mm above its wheels; matters "
        "only if two cars cross",
    ),
]:
    add(n, v, sd, u, h)
json.dump(J, open(FOLDER + "geometry.json", "w"), indent=1)
json.dump(
    dict(
        units="mm, deg",
        frame=J["frame"],
        numbers=NUMBERS,
        along_the_path_of_the_car="A gap 60.05 drop 30.35, B gap 60.86 drop 29.33; ramp slope about 0.04 near the "
        "edge; lower road slope 0.024 (A) and 0.052 (B) up to slot 1; floor 61 mm wide at "
        "the landing, 50 at slot 1, 41 at the joint. Ready-made side views: geometry.json "
        "tracks.<A|B>.side_view_along_the_car_path",
        files={
            "geometry.json": "profiles, lips, lines, slots, joint, errors",
            "sections_A.npz / sections_B.npz": "cross-sections [station, 13 points, (d,h,n)]: left wall top, left "
            "corner, 9 floor points, right corner, right wall top; keys ramp, "
            "road, back",
            "zone_A.obj / zone_B.obj": "the same as a surface without thickness and without slots",
            "ba_I1.npz / ba_H1.npz + cam_I1.npz / cam_H1.npz": "all measured edges and the adjusted cameras (A / B)",
        },
    ),
    open(FOLDER + "result.json", "w"),
    indent=1,
)
print(len(NUMBERS))
print("\n".join(f"{q['name']}: {q['value']} +- {q['sd']} {q['unit']}" for q in NUMBERS))
