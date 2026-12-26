# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "pillow>=10.1"]
# ///
"""Film "one lap with names", step 2 of 2: writes each name when the car is there and joins the pictures to a film.

    uv run code/render/lap_with_names_text.py
    uv run code/render/lap_with_names_text.py --pictures 124,193,346

Input    out/render/lap_with_names/: the pictures and places.npz from lap_with_names.py
Output   out/render/films/lap_with_names.mp4, 1080 x 1080 pixels, 11.6 seconds, no sound (figures/lap_with_names.mp4)
         with --pictures: no film, only these pictures with their names, out/render/lap_with_names_text/0124.png ...
Time     40 seconds for the film. The program ffmpeg must be installed

Motor, jump 1 and jump 2 are named only while the car is there. The upper bend and jump 3 keep their names, because this
is where track A goes wrong: in the bend the car loses the most speed, at jump 3 it falls or gets stuck. Jump 4 has no
name in this film. It makes no trouble, and the car is there when it is hardest to follow.
"""

import argparse
import pathlib

import cv2
import numpy as np

import render_data as data
from cut_films import existing
from lettering import RATE, SIZE, Film, write

LETTERS = 72  # pixels
# Name, where the car is when it comes and when it goes (mm of way, 0 = at the motor), left end and base line of the
# word, where its thin line begins, radius of the ring round the place (all in pixels)
NAMES = [
    ("Motor", -150, 300, (64, 640), (258, 658), 40),
    ("Jump 1", 250, 545, (770, 170), (758, 172), 44),
    ("Jump 2", 1440, 1760, (770, 170), (758, 172), 44),
    ("Upper bend", 1720, 2330, (622, 890), (800, 818), 9),
    ("Jump 3", 2350, 2700, (770, 170), (758, 172), 44),
]
STAY = ("Upper bend", "Jump 3")  # these two do not go, they only get quieter until the lap is over
QUIET = 0.55  # how strongly they are seen then, 0 to 1


def strength_of(name, comes, goes, number, table):
    """How strongly a name is seen in this picture, 0 to 1."""
    second = number / RATE
    comes, goes = np.interp([comes, goes], table["passes_mm"], table["passes_s"])  # from places to times
    strength = data.smooth_step((second - comes) / 0.16)
    if name in STAY:
        quiet = data.smooth_step((second - goes) / 0.4) * (1 - table["dimmed"][number])
        return strength * (1 - (1 - QUIET) * quiet)
    return min(strength, data.smooth_step((goes - second) / 0.2))


def draw_mark(picture, begin, place, radius, strength):
    """A ring round a place and a thin line from the word to this ring, white with a soft shadow like the words."""
    end = place + (begin - place) * radius / np.linalg.norm(begin - place)
    begin, place, end = (np.round(16 * np.array(point)).astype(int).tolist() for point in (begin, place, end))
    cover = np.zeros((SIZE, SIZE), np.uint8)
    cv2.line(cover, begin, end, 255, 3, cv2.LINE_AA, shift=4)  # shift: the places are given in 1/16 pixels
    cv2.circle(cover, place, 16 * radius, 255, 3, cv2.LINE_AA, shift=4)
    shadow = cv2.GaussianBlur(cover, (0, 0), 5)
    light = picture * (1 - 0.85 * strength * shadow[..., None] / 255)
    light += (255 - light) * strength * cover[..., None] / 255
    picture[:] = light.astype(np.uint8)


def with_names(file, table):
    """One picture from step 1 with the names that belong to it."""
    number = int(file.stem)
    picture = cv2.resize(cv2.imread(str(file)), (SIZE, SIZE))  # small test pictures get larger
    places = dict(zip(table["names"].tolist(), table["places"][number] * SIZE))
    for name, comes, goes, word, line, radius in NAMES:
        strength = strength_of(name, comes, goes, number, table)
        if strength > 0:
            draw_mark(picture, line, places[name], radius, strength)
            write(picture, name, LETTERS, *word, strength=strength)
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pictures", help="no film, only these pictures as PNG files, for example 124,193 or 0-60")
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT / "lap_with_names", help="from step 1")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT, help="folder for films/ or lap_with_names_text/")
    chosen = parser.parse_args()
    if not (chosen.folder / "places.npz").exists():
        parser.error(f"no pictures in {chosen.folder}, run lap_with_names.py first")
    table = dict(np.load(chosen.folder / "places.npz"))
    numbers = data.picture_numbers(chosen.pictures or "all", len(table["places"]))
    files = existing([chosen.folder / f"{number:04d}.png" for number in numbers], "lap_with_names.py")
    if chosen.pictures:
        folder = chosen.out / "lap_with_names_text"
        folder.mkdir(parents=True, exist_ok=True)
        for file in files:
            cv2.imwrite(str(folder / file.name), with_names(file, table))
        print(f"{len(files)} pictures written to {folder}")
    else:
        with Film(chosen.out / "films" / "lap_with_names.mp4") as film:
            for file in files:
                film.add(with_names(file, table))


if __name__ == "__main__":
    main()
