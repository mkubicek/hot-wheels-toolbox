# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10"]
# ///
"""Check: do the wheels turn the right way in the FINISHED pictures? It looks at the pictures, not at the 3D scene.

    blender -b --factory-startup -P code/render/opener.py -- --wheel-points
    uv run code/render/check_wheels.py out/render/opener --pictures 80-150

Input    the pictures of the film (all of them, one after the other) and wheel_points.json, both from opener.py
Output   text only
Time     5 seconds

How it works: the brightness of a wheel along a ring looks like a bar code. The code of one picture is shifted
against the code of the next one until both fit best. The shift is the turn between the two pictures.
The wheel nearest to the camera is used. Works for turns below 36 degrees per picture, in steps of 2 degrees.
If the codes do not fit (below 0.5, 1 is perfect), the picture is counted as unreadable.

Only pictures in which the wheel is large and fully visible mean something. These are the numbers in the command
above. In the other pictures the wheel is behind a wall or seen from its edge. There the result is chance.

Use pictures of the finished size (1280 px). In test pictures of 480 px about one result in ten is wrong.
"""

import argparse
import json
import pathlib

import cv2
import numpy as np

import render_data as data

RINGS, POINTS = 3, 180  # as written by stage.wheel_rings: 180 points per ring, one every 2 degrees
LARGEST_SHIFT = 18  # points, so 36 degrees
WORST_FIT = 0.5  # below this the two bar codes do not belong together: wheel hidden, too small or out of the picture


def bar_code(picture, wheel, scale):
    """Brightness along the rings of one wheel, every ring with mean 0 and spread 1."""
    x, y = (np.array(wheel["points"], np.float32).reshape(RINGS, POINTS, 2) * scale).transpose(2, 0, 1)
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)
    brightness = cv2.remap(grey, x, y, cv2.INTER_LINEAR)
    middle, spread = brightness.mean(1, keepdims=True), brightness.std(1, keepdims=True)
    return (brightness - middle) / (spread + 1e-3)


def turn_between(before, after):
    """Best shift in degrees (minus: the top of the wheel moves forward) and how well it fits (1 = perfect)."""
    shifts = np.arange(-LARGEST_SHIFT, LARGEST_SHIFT + 1)
    fits = [float(np.mean(before * np.roll(after, -shift, axis=1))) for shift in shifts]
    best = int(np.argmax(fits))
    return int(shifts[best]) * 360 // POINTS, fits[best]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=pathlib.Path, nargs="?", default=data.OUT / "opener", help="pictures of a film")
    parser.add_argument("--pictures", default="", help="only these, for example 80-150; without it all of them")
    parser.add_argument("--list", action="store_true", help="print every single picture")
    parser.add_argument("--points", type=pathlib.Path, help="wheel_points.json, if it is not in the same folder")
    chosen = parser.parse_args()
    points_file = chosen.points or chosen.folder / "wheel_points.json"
    if not points_file.exists():
        parser.error(f"{points_file} is missing, start the Blender script with --wheel-points first")
    table = json.loads(points_file.read_text())
    entries = table["pictures"]
    if chosen.pictures:
        wanted = data.picture_numbers(chosen.pictures, 0)
        entries = [entry for entry in entries if entry["picture"] in wanted]

    turns = []
    unreadable = 0
    before = None  # number of the picture, name of the wheel, bar code
    for entry in entries:
        number = entry["picture"]
        picture = cv2.imread(str(chosen.folder / f"{number:04d}.png"))
        if picture is None:
            before = None
            continue
        wheel = min(entry["wheels"], key=lambda w: w["distance"])
        code = bar_code(picture, wheel, picture.shape[1] / table["width"])
        if before and before[:2] == (number - 1, wheel["wheel"]):
            turn, fit = turn_between(before[2], code)
            if fit >= WORST_FIT:
                turns.append(turn)
            else:
                unreadable += 1
            if chosen.list:
                print(f"picture {number}, {wheel['wheel']}: {turn} degrees, fit {fit:.2f}")
        before = number, wheel["wheel"], code
    if not turns:
        parser.error(f"no two readable pictures that follow each other in {chosen.folder}")
    turns = np.array(turns)
    print(f"{len(turns)} pictures compared with the one before, median turn {np.median(turns):.0f} degrees per picture")
    print(f"top of the wheel moves forward in {np.sum(turns < 0)}, backward in {np.sum(turns > 0)}, ", end="")
    print(f"no turn found in {np.sum(turns == 0)}, unreadable: {unreadable}")


if __name__ == "__main__":
    main()
