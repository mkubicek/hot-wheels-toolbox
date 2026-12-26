# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "pillow>=10.1", "scipy>=1.13"]
# ///
"""Film "1,000 simulated jumps", step 2 of 2: writes the words and puts 40 filmed jumps of the real car below the field.

    uv run code/render/thousand_jumps_text.py
    uv run code/render/thousand_jumps_text.py --pictures 30,200,359

Input    out/render/thousand_jumps/ (pictures and field.json) from thousand_jumps.py
         data/edge_speed_fitted.csv and data/launches.csv, the filmed jumps
Output   out/render/films/thousand_jumps_simulated.mp4, 1080 x 1080 pixels, 12 seconds, no sound, and its last picture
         thousand_jumps_simulated.png (figures/ has both)
         with --pictures: no film, only these pictures with their words, out/render/thousand_jumps_text/0030.png ...
Time     20 seconds for the film on an Apple M3 Max. The program ffmpeg must be installed

The field is SIMULATED. The 40 dots below it are FILMED: car C2 on both tracks, with each set of batteries the first
ten launches. Their speeds are fitted. Light green: the car got past jump 3 and round the next bend.
The white line stands in the middle between the fastest dot that failed and the slowest one that got past. It is our
estimate of the speed that this car needs. The arrow begins at the mean speed on track A.
"""

import argparse
import json
import pathlib

import cv2
import numpy as np
from PIL import ImageColor
from scipy.optimize import linear_sum_assignment

import render_data as data
import style
from cut_films import existing
from lettering import RATE, SIZE, Film, write

COUNT, MOVING = 360, 249  # pictures of the film, and pictures from step 1: the last one stays
# When it comes, in seconds of the film. The speeds of the first two cars are there from the beginning and go
FIRST_SPEEDS_GO, TITLE, REAL, DOTS, LIMIT, ARROW = 2.5, 4.75, 8.2, 8.4, 9.55, 10.0
ALL_DOTS = 1.0  # seconds from the first dot to the last one, slow to fast
LESS_LIGHT, SHARE = (2.65, 3.1, 4.6, 5.0), 0.65  # seconds: begins to go down, is down, begins to go up, is up again

WHITE, PALE, GREY, LIGHT_GREEN = (255, 255, 255), (225, 225, 225), (128, 126, 124), (152, 217, 120)
TRACK_A, TRACK_B = ImageColor.getrgb(style.TRACK_A), ImageColor.getrgb(style.TRACK_B)
LARGE, SMALL = 84, 60  # size of the words, pixels
SPEEDS, FIRST_ROW, ROW, RADIUS = 646, 770, 25, 11  # pixels: line of the speeds, first row of dots, their distance, size


def filmed_jumps(track):
    """[(speed in mm/s, got past)] at jump 3 for 20 launches of car C2 on this track, slow to fast.

    The table with the fitted speeds does not say which launch a speed belongs to. launches.csv does, on another scale.
    So the rows of both are matched: same score, and the smallest possible sum of all differences. This only decides
    which 6 of the 46 speeds are left out, because their launches come after the first ten. In one place two choices are
    equally good: a dot of track B could also stand at 998 instead of 1001."""
    jumps = []
    for cells in "DE":
        fitted, launches = (
            [row for row in data.read_rows(name) if (row["track"], row["car"], row["cells"]) == (track, "C2", cells)]
            for name in ("edge_speed_fitted.csv", "launches.csv")
        )
        speeds, others = (
            np.array([float(row["speed_edge_jump_3_m_s"]) for row in rows]) for rows in (fitted, launches)
        )
        others *= np.median(speeds) / np.median(others)
        other_score = np.array([[row["score"] != launch["score"] for launch in launches] for row in fitted])
        rows, partners = linear_sum_assignment(abs(speeds[:, None] - others) + other_score)
        speed_of = dict(zip(partners, speeds[rows]))
        jumps += [(round(1000 * speed_of[k]), launches[k]["got_round_lower_bend"] == "yes") for k in range(10)]
    return sorted(jumps)


class Page:
    """What is written on the pictures, and where. field: what step 1 says about the field in the last picture."""

    def __init__(self, field):
        self.field = field
        on_a, on_b = filmed_jumps("A"), filmed_jumps("B")
        fastest_failure = max(speed for speed, got_past in on_a + on_b if not got_past)
        slowest_success = min(speed for speed, got_past in on_a + on_b if got_past)
        self.limit = (fastest_failure + slowest_success) / 2
        self.mean_a, self.mean_b = (np.mean([speed for speed, _ in jumps]) for jumps in (on_a, on_b))
        self.dots = []  # pixel column, row, got past
        for jumps in (on_a, on_b):
            heap = []  # every dot stands at its speed, in the highest row with room for it
            for speed, got_past in jumps:
                x, row = self.across(speed), 0
                while any(there == row and x - before < ROW for before, there, _ in heap):
                    row += 1
                heap.append((x, row, got_past))
            self.dots += heap

    def across(self, speed):
        """Pixel column of a speed (mm/s): the scale of the field, which goes on straight at both ends."""
        side = slice(0, 2) if speed < self.field["speeds_mm_s"][1] else slice(1, 3)
        (slow, fast), (left, right) = self.field["speeds_mm_s"][side], self.field["columns_px"][side]
        return left + (speed - slow) * (right - left) / (fast - slow)

    def letter(self, picture, second):
        """Writes into a picture (BGR) everything that is seen at this moment."""

        def seen(comes):
            return float(np.clip((second - comes) / 0.12, 0, 1))

        left, _, right = self.field["columns_px"]
        mean_a, mean_b, limit = map(self.across, (self.mean_a, self.mean_b, self.limit))
        for speed, line in zip(self.field["first_two_mm_s"], (684, 330)):  # below the front track, above the other one
            write(picture, f"{speed / 10:.0f} cm/s", LARGE, 60, line, strength=1 - seen(FIRST_SPEEDS_GO))
        write(picture, "1,000 simulated jumps", LARGE, 60, 128, strength=seen(TITLE))
        write(picture, "slow", SMALL, left, SPEEDS, "l", PALE, seen(TITLE))
        write(picture, "fast", SMALL, right, SPEEDS, "r", PALE, seen(TITLE))

        write(picture, f"{len(self.dots)} real jumps", 66, 60, 734, strength=seen(REAL))
        for number, (x, row, got_past) in enumerate(self.dots):
            since = round(second - DOTS - ALL_DOTS * number / len(self.dots), 6)
            if since >= 0:
                radius = RADIUS * (1 + 0.35 * max(0, 1 - since / 0.12))  # a new dot is a bit larger
                place, colour = (round(16 * x), 16 * (FIRST_ROW + row * ROW)), LIGHT_GREEN if got_past else GREY
                cv2.circle(picture, place, round(16 * radius), colour[::-1], -1, cv2.LINE_AA, 4)  # 1/16 pixels
        write(picture, "Track A", SMALL, mean_a, 948, "m", TRACK_A, seen(DOTS + 0.2))
        write(picture, "Track B", SMALL, mean_b, 948, "m", TRACK_B, seen(DOTS + 0.7))

        upright = [(limit, self.field["top_px"], limit, 585), (limit, 746, limit, 895)]
        draw_lines(picture, upright, WHITE, 5, seen(LIMIT))
        write(picture, f"{self.limit / 10:.0f}", SMALL, limit, SPEEDS, "m", WHITE, seen(LIMIT))
        write(picture, "cm/s", SMALL, limit + 50, SPEEDS, "l", WHITE, seen(LIMIT))
        tip = mean_a + 14 + (limit - mean_a - 23) * data.smooth_step((second - ARROW) / 0.35)  # the arrow grows
        arrow = [(mean_a, 864, mean_a, 894), (mean_a, 879, tip, 879)]
        arrow += [(tip, 879, tip - 15, 866), (tip, 879, tip - 15, 892)]
        draw_lines(picture, arrow, TRACK_A, 7, seen(ARROW))
        missing = f"{(self.limit - self.mean_a) / 10:.0f} cm/s too slow"
        write(picture, missing, SMALL, mean_a, 1021, "m", TRACK_A, seen(ARROW + 0.15))


def draw_lines(picture, lines, colour, width, strength):
    """Lines (x, y, x, y) in a picture (BGR). strength: 0 to 1, for a quick fade."""
    if strength > 0:
        drawn = picture.copy()
        for line in lines:
            x1, y1, x2, y2 = (round(8 * value) for value in line)  # 1/8 pixels
            cv2.line(drawn, (x1, y1), (x2, y2), colour[::-1], width, cv2.LINE_AA, 3)
        cv2.addWeighted(drawn, strength, picture, 1 - strength, 0, picture)


def dimmed(picture, second):
    """Less light while the camera flies back: in full light the bright columns that race by would flicker."""
    down, is_down, up, is_up = LESS_LIGHT
    less = data.smooth_step((second - down) / (is_down - down)) - data.smooth_step((second - up) / (is_up - up))
    values = np.arange(256) / 255
    light = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4) * (1 - (1 - SHARE) * less)
    values = np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)
    return cv2.LUT(picture, np.round(255 * values).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pictures", help="no film, only these pictures as PNG files, for example 30,200 or 0-60")
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT / "thousand_jumps", help="from step 1")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT, help="folder for the results")
    chosen = parser.parse_args()
    if not (chosen.folder / "field.json").exists():
        parser.error(f"no pictures in {chosen.folder}, run thousand_jumps.py first")
    page = Page(json.loads((chosen.folder / "field.json").read_text()))
    numbers = data.picture_numbers(chosen.pictures or "all", COUNT)
    files = [chosen.folder / f"{min(number, MOVING - 1):04d}.png" for number in numbers]
    existing(sorted(set(files)), "thousand_jumps.py")

    def finished(number, file):
        picture = cv2.resize(cv2.imread(str(file)), (SIZE, SIZE))  # small test pictures get larger
        picture = dimmed(picture, number / RATE)
        page.letter(picture, number / RATE)
        return picture

    if chosen.pictures:
        folder = chosen.out / "thousand_jumps_text"
        folder.mkdir(parents=True, exist_ok=True)
        for number, file in zip(numbers, files):
            cv2.imwrite(str(folder / f"{number:04d}.png"), finished(number, file))
        print(f"{len(numbers)} pictures written to {folder}")
    else:
        with Film(chosen.out / "films" / "thousand_jumps_simulated.mp4") as film:
            for number, file in zip(numbers, files):
                picture = finished(number, file)
                film.add(picture)
        cv2.imwrite(str(film.path.with_suffix(".png")), picture)


if __name__ == "__main__":
    main()
