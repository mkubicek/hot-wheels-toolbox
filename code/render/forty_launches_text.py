# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "pillow>=10.1"]
# ///
"""Film "forty launches", step 2 of 2: adds the cars that got stuck, the words and both counters and makes the film.

    uv run code/render/forty_launches_text.py
    uv run code/render/forty_launches_text.py --pictures 0,150,300

Input    out/render/forty_launches/ from forty_launches.py, data/render/forty_launches.npz, data/launches.csv
Output   out/render/films/forty_launches.mp4, 1080 x 1080 pixels, 11.5 seconds, no sound (figures/forty_launches.mp4)
         with --pictures: no film, only these pictures with their words, out/render/forty_launches_text/0150.png ...
Time     30 seconds for the film. The program ffmpeg must be installed

A counter goes up in the picture in which one sees how a launch ends. "Got stuck" are the launches that stayed on the
lower road in data/launches.csv, 17 of the 40. The other 23 fell in.
A car that got stuck keeps a white outline. When the next car needs its place, it turns into a see-through copy. Where
8 of the 17 stand is only estimated: 4 of them share one place and 3 another one, so 17 cars show only 12 outlines.
At the end everything fades, so that the film can begin again.
"""

import argparse
import functools
import pathlib

import cv2
import numpy as np

import render_data as data
from cut_films import existing
from lettering import SIZE, Film, write

STILL, END = 60, 9  # pictures after the last launch: everything stands still, then it fades
FILL, FILL_LATER = 0.62, 0.36  # how strongly a see-through copy is seen when its car is counted, and later
LINE, LINE_LATER = 1.0, 0.5  # the same for its outline
CALM = 26  # pictures from the first strength to the second
STAND = np.s_[400:, 360:]  # the part of the picture in which the cars stand. Nothing else is touched, that saves time


def load(path):
    """A picture from step 1. Small test pictures get larger."""
    picture = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return picture if len(picture) == SIZE else cv2.resize(picture, (SIZE, SIZE))


def see_through_copy(folder, name):
    """A car that got stuck, as four layers: its colours, how much it covers each point, how much its outline does, and
    how much one sees of what is behind it. All but the colours from 0 to 1."""
    car, shape = existing([folder / part / f"{name}.png" for part in ("stuck", "outline")], "forty_launches.py")
    picture = load(car).astype(np.float32)
    colours, cover = picture[..., :3], picture[..., 3] / 255
    behind = 1 - np.clip(1.03 * cv2.GaussianBlur(cover, (0, 0), 0.6), 0, 1)
    shape = cv2.resize(cv2.imread(str(shape), cv2.IMREAD_UNCHANGED)[..., 3], (2 * SIZE, 2 * SIZE))
    shape = (shape > 127).astype(np.uint8)
    line = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) - shape
    line = cv2.resize(line.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return [layer[STAND] for layer in (colours, cover, line, behind)]


class Pictures:
    """Puts any picture of the film together."""

    def __init__(self, folder):
        self.folder = folder
        table = np.load(data.DATA / "render" / "forty_launches.npz")
        clock = table["clock_s"]
        self.last = len(clock) - 1  # number of the last picture in which something moves
        self.count = len(clock) + STILL + END
        stayed = {row["launch"] for row in data.read_rows("launches.csv") if row["stayed_on_lower_road"] == "yes"}
        self.stuck = np.array([name in stayed for name in table["launch"]])
        # number of the picture, with a fraction, in which one sees how a launch ends
        self.seen = np.interp(table["start_s"] + table["counted_s"], clock, np.arange(len(clock)))
        ahead = (table["position_mm"][:, -1] - data.EDGE_3) @ data.FORWARD_3
        self.nearest_first = [launch for launch in np.argsort(-ahead, kind="stable") if self.stuck[launch]]
        self.copies = {launch: see_through_copy(folder, table["launch"][launch]) for launch in self.nearest_first}

    @functools.lru_cache(2)
    def without_numbers(self, number):
        """The toy, all cars and the words, for the pictures in which something moves."""
        name = f"{number:04d}.png"
        file, shape = existing([self.folder / name, self.folder / "cover" / name], "forty_launches.py")
        picture = load(file)
        part = picture[STAND].astype(np.float32)
        free = 1 - load(shape)[STAND][..., 3].astype(np.float32) / 255  # what no car on the way hides
        outlines = np.zeros_like(free)
        for launch in self.nearest_first:  # like a hand of cards: each car hides those that stand behind it
            if self.seen[launch] <= number + 0.5:
                colours, cover, line, behind = self.copies[launch]
                calm = data.smooth_step((number - self.seen[launch]) / CALM)
                part += (colours - part) * (free * cover * (FILL + (FILL_LATER - FILL) * calm))[..., None]
                outlines = np.maximum(outlines, free * line * (LINE + (LINE_LATER - LINE) * calm))
                free = free * behind
        part += (255 - part) * outlines[..., None]
        picture[STAND] = part.clip(0, 255).astype(np.uint8)
        write(picture, "Track A, 40 launches", 84, 60, 128)
        write(picture, "fell in", 64, 150, 872)
        write(picture, "got stuck", 64, 1024, 462, "r")
        return picture

    def finished(self, number):
        """Any picture of the film, with both numbers."""
        moving = min(number, self.last)
        picture = self.without_numbers(moving).copy()
        counted = self.seen <= moving + 0.5
        fell, stuck, strength = sum(counted & ~self.stuck), sum(counted & self.stuck), 1
        fading = number - self.last - STILL
        if fading > 0:
            empty = data.smooth_step(fading / (END + 1))
            picture = cv2.addWeighted(picture, 1 - empty, self.without_numbers(0), empty, 0)
            strength = 1 - data.smooth_step(fading / (END - 1))
        if fading == END:
            fell, stuck, strength = 0, 0, 1  # as in the first picture
        write(picture, str(fell), 150, 144, 806, strength=strength)
        write(picture, str(stuck), 150, 1030, 396, "r", strength=strength)
        return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pictures", help="no film, only these pictures as PNG files, for example 0,150 or 0-60")
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT / "forty_launches", help="from step 1")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT, help="folder for the results")
    chosen = parser.parse_args()
    pictures = Pictures(chosen.folder)
    numbers = data.picture_numbers(chosen.pictures or "all", pictures.count)
    if chosen.pictures:
        folder = chosen.out / "forty_launches_text"
        folder.mkdir(parents=True, exist_ok=True)
        for number in numbers:
            cv2.imwrite(str(folder / f"{number:04d}.png"), pictures.finished(number))
        print(f"{len(numbers)} pictures written to {folder}")
    else:
        names = [f"{number:04d}.png" for number in range(pictures.last + 1)]
        existing([chosen.folder / part / name for part in ("", "cover") for name in names], "forty_launches.py")
        with Film(chosen.out / "films" / "forty_launches.mp4", quality=16) as film:
            for number in numbers:
                film.add(pictures.finished(number))


if __name__ == "__main__":
    main()
