# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "pillow>=10.1", "scipy>=1.13"]
# ///
"""Film "where the speed goes", step 2 of 2: two cars, the pink road, a falling box plot for each track, and the words.

    uv run code/render/upper_bend_text.py
    uv run code/render/upper_bend_text.py --pictures 0,60,120,180,305

Input    out/render/upper_bend/ from upper_bend.py, data/launches.csv, data/speed_curves.csv, data/route.csv
Output   out/render/films/upper_bend.mp4, 1080 x 1080 pixels, 10.2 seconds, no sound (figures/upper_bend.mp4)
         with --pictures: no film, only these pictures, out/render/upper_bend_text/0060.png ...
Time     1 minute for the film on an Apple M3 Max. The program ffmpeg must be installed

Shown are the first ten launches of each combination of track, car and batteries: 40 on track A, 40 on track B. In the
film all of them pass the beginning of the bend at the same moment: 1700 mm of way, right behind the landing of jump 2.
The film stops them 0.40 s of real time later. It is about 19 times slower than reality.

Cars     Each is at the average place of the 40 launches of its track. They are drawn at 0.4 times their size and in two
         lanes, so that both can be seen. The lanes are made up.
Boxes    The speeds of the 40 launches at this moment. Box: the middle half, white line: the middle, thin lines: the
         slowest and the fastest. Pale: where the box began. The spread inside a track is measured, the level of each
         track is fitted, see data/README.md.
Number   How far the white line of track A has fallen. The loss of 1.8 m/s is counted from 1700 to 2300 mm of way.
         Track B loses 1.64 to 1.67 m/s, depending on where the bend is said to end. That could be 1.6 or 1.7, so it has
         no number.
Pink     The road where the cars have passed. The more speed a centimetre takes, the brighter. The colour comes from
         step 1, the strength from the average of all 80 launches. The brightness is not true to scale.
"""

import argparse
import pathlib

import cv2
import numpy as np
from PIL import ImageColor
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import render_data as data
import style
from all_launches_film import tone
from lettering import RATE, SIZE, Film, write

WAIT, DRIVE, STAY = 0.5, 7.5, 2.2  # seconds of the film: the cars wait at the line, drive, stand still
NUMBER_COMES = 0.35  # seconds after the drive until the number is fully there
REAL_TIME = 0.40  # seconds that the drive takes in reality
LINE = 1700  # mm of way, here all launches start together
WAY = np.arange(1540, 2401, 2.0)  # mm of way, all places that matter here: from jump 2 to behind the bend

ORANGE, BLUE = ImageColor.getrgb(style.TRACK_A), ImageColor.getrgb(style.TRACK_B)
WHITE, GREY, DARK = (255, 255, 255), (205, 212, 222), (16, 19, 24)
# colour, how far beside the middle of the road the car drives (mm, plus is the inner side), middle of the box (pixels)
TRACKS = {"B": (BLUE, -7, 632), "A": (ORANGE, 9, 462)}  # orange last, so it lies on top
GAP = 589, 738  # pixels from the upper edge: here the orange arrow opens for the number


def read_launches(track):
    """Speeds (m/s) of the 40 launches of a track at all places of WAY, and when they get there (seconds after LINE)."""
    groups = {}
    for row in data.read_rows("launches.csv"):
        if row["track"] == track:
            groups.setdefault((row["car"], row["cells"]), []).append(row["launch"])
    names = [name for group in groups.values() for name in group[:10]]
    table = data.read_rows("speed_curves.csv")
    places = [float(row["place_mm"]) for row in table]
    # the table ends at 2352 mm. The four cars that get further keep their last speed for these few millimetres
    curves = np.array([np.interp(WAY, places, [float(row[name]) for row in table]) for name in names])
    steps = np.diff(WAY) / 1000 / ((curves[:, 1:] + curves[:, :-1]) / 2)
    clocks = np.c_[np.zeros(len(names)), steps.cumsum(1)]
    return curves, clocks - clocks[:, WAY == LINE]


# ---------------------------------------------------------------- drawing
# All places are pixels of the film. The canvas is twice as large, that gives clean edges.
# Colours are red, green, blue. On the canvas they are the other way round, as OpenCV wants them.


def bar(canvas, left, top, right, bottom, colour, strength=1.0):
    left, top, right, bottom = (round(2 * v) for v in (left, top, right, bottom))
    spot = canvas[top:bottom, left:right]
    spot += (np.float32(colour[::-1]) - spot) * strength


def polygon(canvas, corners, colour, strength=1.0):
    corners = 2 * np.asarray(corners, float)
    left, top = np.floor(corners.min(0)).astype(int) - 1
    right, bottom = np.ceil(corners.max(0)).astype(int) + 2
    spot = canvas[top:bottom, left:right]
    painted = spot.copy()
    corners = np.round((corners - (left, top)) * 16).astype(np.int32)  # OpenCV takes 1/16 pixels as whole numbers
    cv2.fillPoly(painted, [corners], colour[::-1], shift=4)
    spot += (painted - spot) * strength


def height(speed):
    """Where a speed (m/s) stands in the chart, pixels from the upper edge."""
    return 330 + 227.3 * (3 - speed)


def box_plot(canvas, x, speeds, colour, strength=1.0):
    slowest, lower, middle, upper, fastest = height(np.percentile(speeds, [0, 25, 50, 75, 100]))
    bar(canvas, x - 2, fastest, x + 2, upper, colour, strength)
    bar(canvas, x - 2, lower, x + 2, slowest, colour, strength)
    for y in (slowest, fastest):
        bar(canvas, x - 28, y - 2, x + 28, y + 2, colour, strength)
    if lower - upper < 8:  # a flat box stays visible
        lower, upper = (lower + upper) / 2 + 4, (lower + upper) / 2 - 4
    bar(canvas, x - 56, upper, x + 56, lower, colour, strength)
    half = np.interp(lower - upper, (8, 24), (1.5, 2.5))  # of the white line, it is thinner in a flat box
    bar(canvas, x - 58, middle - half, x + 58, middle + half, WHITE, strength)


def arrow(canvas, x, top, tip, colour, opened):
    """From the pale box down to the box of now. opened: 0 to 1, how free the gap for the number is."""
    strength = 0.85 * data.smooth_step((tip - top - 36) / 40)
    head = tip - 28
    for begin, end, share in ((top, GAP[0], 1), (*GAP, 1 - opened), (GAP[1], head, 1)):
        bar(canvas, x - 3, begin, x + 3, min(end, head), colour, strength * share)
    polygon(canvas, [(x - 17, head), (x + 17, head), (x, tip)], colour, strength)


def draw_chart(canvas, first, speeds, pale, opened):
    """first, speeds: of all launches at the line and now, for each track. pale: strength of the box at the line."""
    for speed in (1, 2, 3):
        bar(canvas, 378, height(speed) - 1, 700, height(speed) + 1, (150, 160, 175), 0.55)
    for track, (colour, _, x) in TRACKS.items():
        box_plot(canvas, x, first[track], colour, pale)
        top, tip = height(np.median(first[track])) + 3, height(speeds[track].max()) - 5
        arrow(canvas, x, top, tip, colour, opened if track == "A" else 0)
        box_plot(canvas, x, speeds[track], colour)


def write_words(picture, lost, strength):
    """lost: speed that track A has taken, m/s. strength: how clearly this number is seen, 0 to 1."""
    write(picture, "Track A", 68, 515, 75, "r", ORANGE)
    write(picture, "Track B", 68, 581, 75, "l", BLUE)
    for speed in (1, 2, 3):
        write(picture, str(speed), 50, 367, height(speed) + 17, "r", GREY)
    write(picture, "m/s", 44, 367, height(3) + 65, "r", GREY)
    write(picture, f"−{lost:.1f}", 80, 452, 661, "m", strength=strength)
    write(picture, "m/s", 60, 462, 722, "m", strength=strength)


def car_shapes(colour):
    """A small car seen from above, 28 mm long: [(corners in mm ahead and to the side, colour)], the lowest first."""
    angle = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    x, y = np.cos(angle), np.sin(angle)
    body = np.stack([14.06 * np.sign(x) * np.abs(x) ** 0.62, 5.62 * np.sign(y) * np.abs(y) ** 0.5], 1)
    rim = body / np.linalg.norm(body / (2.2, 1), axis=1, keepdims=True)  # wider at both ends than at the sides
    front = np.array([(6.7, -3.7), (6.7, 3.7), (2.2, 4.6), (2.2, -4.6)])
    rear = np.array([(-8.9, -3.6), (-8.9, 3.6), (-5.6, 4.4), (-5.6, -4.4)])
    windows = [(front, (22, 26, 34)), (rear, (22, 26, 34))]
    return [(body + 2.4 * rim, (10, 12, 14)), (body + 1.5 * rim, WHITE), (body, colour), *windows]


# ---------------------------------------------------------------- the film


class Bend:
    """Everything that stays the same from picture to picture."""

    def __init__(self, folder):
        self.track, self.pink = (
            cv2.resize(np.load(folder / name).astype(np.float32), (SIZE, SIZE)) for name in ("track.npy", "pink.npy")
        )
        self.camera = np.load(folder / "camera.npy")
        route = data.read_numbers("route.csv")
        self.road = route[np.isin(route[:, 0], WAY), 1:].T  # x, y, z and the direction upwards, at all places of WAY
        rows, columns = np.mgrid[0:SIZE, 0:SIZE] + 0.5
        # for each pixel the place of the road that is closest to it in the picture, mm of way
        closest = cKDTree(self.to_picture(self.road[:3].T)).query(np.stack([columns, rows], 2))[1]
        self.place = cv2.GaussianBlur(WAY[closest].astype(np.float32), (0, 0), 1.5)
        # inside the ring it gets darker, so that the chart is easy to read
        away = (np.abs((columns - 545) / 262) ** 3.2 + np.abs((rows - 575) / 305) ** 3.2) ** (1 / 3.2)
        shade = 0.72 * (1 - data.smooth_step((away - 0.86) / 0.24))
        self.shade = cv2.resize(shade.astype(np.float32), None, fx=2, fy=2)[..., None]

        self.launches = {track: read_launches(track) for track in TRACKS}
        average = np.concatenate([curves for curves, _ in self.launches.values()]).mean(0)
        loss = -100 * np.gradient(gaussian_filter1d(average, 18), WAY)  # m/s per 10 cm, smoothed over 18 places
        # so close to jump 2 the smooth curve still feels the hard landing, that is why the pink begins softly
        self.brightness = 0.85 * np.clip(loss, 0, None) ** 1.2 * data.smooth_step((WAY - 1690) / 36)

    def state(self, seconds):
        """Places (mm of way) and speeds (m/s) of the 40 cars of each track, so many real seconds after the line."""
        places, speeds = {}, {}
        for track, (curves, clocks) in self.launches.items():
            places[track] = np.array([np.interp(seconds, clock, WAY) for clock in clocks])
            speeds[track] = np.array([np.interp(seconds, clock, curve) for clock, curve in zip(clocks, curves)])
        return places, speeds

    def to_picture(self, places):
        """Places of the model (mm) -> pixels of the film."""
        x, y, z = places.T
        flat = np.stack([x, -z, y, np.full(len(x), 100)], 1) @ self.camera.T  # Blender's frame, 1 unit is 100 mm
        return (flat[:, :2] / flat[:, 3:] * (0.5, -0.5) + 0.5) * SIZE

    def draw_road(self, places):
        """The toy, pink where the cars have passed. places: of all cars, mm of way."""
        passed = (places[:, None] >= WAY).mean(0)  # share of the cars, for every place
        glow = np.interp(self.place, WAY, data.smooth_step(passed) * self.brightness).astype(np.float32)
        return tone(self.track + self.pink * glow[..., None])[..., ::-1] * 255

    def draw_car(self, canvas, place, beside, colour):
        """place: mm of way, beside: mm from the middle of the road."""
        behind, here, ahead = (np.array([np.interp(place + d, WAY, v) for v in self.road]) for d in (-4, 0, 4))
        middle, up = here[:3], here[3:]
        forward = (ahead - behind)[:3]
        forward /= np.linalg.norm(forward)
        side = np.cross(forward, up)
        side /= np.linalg.norm(side)
        for corners, ink in car_shapes(colour):
            corners = middle + 7 * up + corners[:, :1] * forward + (corners[:, 1:] + beside) * side
            polygon(canvas, self.to_picture(corners), ink)

    def draw(self, second):
        """The picture at this second of the film."""
        places, speeds = self.state(REAL_TIME * np.clip((second - WAIT) / DRIVE, 0, 1))
        first = self.state(0)[1]
        number = data.smooth_step((second - WAIT - DRIVE) / NUMBER_COMES)  # how strongly it is seen, 0 to 1
        canvas = cv2.resize(self.draw_road(np.concatenate(list(places.values()))), None, fx=2, fy=2)
        for track, (colour, beside, _) in TRACKS.items():
            self.draw_car(canvas, places[track].mean(), beside, colour)
        canvas += (np.float32(DARK[::-1]) - canvas) * self.shade
        draw_chart(canvas, first, speeds, 0.42 * data.smooth_step((second - WAIT) / 0.2), number)
        picture = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
        write_words(picture, np.median(first["A"]) - np.median(speeds["A"]), number)
        return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pictures", help="no film, only these pictures as PNG files, for example 0,60 or 240-251")
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT / "upper_bend", help="from step 1")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT, help="folder for the results")
    chosen = parser.parse_args()
    if not (chosen.folder / "pink.npy").exists():
        parser.error(f"no layers in {chosen.folder}, run upper_bend.py first")
    bend = Bend(chosen.folder)
    count = round((WAIT + DRIVE + STAY) * RATE)
    if chosen.pictures:
        folder = chosen.out / "upper_bend_text"
        folder.mkdir(parents=True, exist_ok=True)
        for number in data.picture_numbers(chosen.pictures, count):
            cv2.imwrite(str(folder / f"{number:04d}.png"), bend.draw(number / RATE))
        print("pictures written to", folder)
    else:
        last_change = np.ceil((WAIT + DRIVE + NUMBER_COMES) * RATE)
        with Film(chosen.out / "films" / "upper_bend.mp4") as film:
            for number in range(count):
                if number <= last_change:  # all later pictures are the same
                    picture = bend.draw(number / RATE)
                film.add(picture)


if __name__ == "__main__":
    main()
