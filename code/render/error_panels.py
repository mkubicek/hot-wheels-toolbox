# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "embreex>=4.4",
#     "libigl>=2.6",
#     "numpy>=2",
#     "opencv-python-headless>=4.10",
#     "pillow>=11",
# ]
# ///
"""Film: how far off are phone LiDAR, photogrammetry and the refined model? The outline of the toy shows it in colour.

    uv run code/render/error_panels.py --pictures 0,30,134

Input    lidar_closeup_A.glb, photo_mesh_A.glb and jfd12_track_and_car.glb in models/; outline_points.npz and
         outline_in_box.csv in benchmarks/lidar_against_photos/results/, both written by outline_in_box.py
Output   out/render/error_panels/0000.png to 0134.png, 1280 x 720 pixels, 30 pictures per second
Time     finished film (all pictures, 3 processes): 5 to 10 minutes on an Apple M3 Max; one picture alone: 10 seconds

Three models of track A turn slowly, all cut to the box of the LiDAR close-up. The refined model is the clean
model of the other scripts. Then the outline of the toy lights up, as it was measured in eight photos that no model was
made from. Every point has the colour of the error that the model has there. Errors above 12 mm look like 12 mm.

The large number is the middle error (median) of a photo, averaged over the eight photos. It counts up from 0, so take
it only from picture 48 on. Below it stand the best and the worst of these photos. Single points can be further off, so
there are red points even where the worst photo has a small number.

What to keep in mind:
- Only the colour is the error, not the gap between a point and the grey model. In the test every model had its own best
  camera, here all three stand at the same place.
- A photo has no depth. So a point is drawn on the outline of the refined model or of the photo mesh, whichever was
  closer to it. It has the same place in all three panels. Points behind the refined model are left out.
- The points come from four of the eight photos. The other four show track B, so their points do not belong to the
  grey models. The numbers come from all eight.
- Many red points of the refined model are not its fault: they are shadows, labels and things behind the toy, and they
  are just as red in the photo mesh.
"""

import argparse
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from PIL import Image, ImageColor, ImageDraw

import render_data as data
import style

# the benchmark knows how to read and how to draw these models
sys.path.append(str(data.REPO / "benchmarks" / "lidar_against_photos"))
import meshes
import side_by_side

# all words in the pictures
TITLE = "How far off is the middle part?"
SECOND_LINE = "Typical outline error in 8 extra test photos."
MODELS = [  # file in models/ without .glb, name in the picture, name in the results of outline_in_box.py
    ("lidar_closeup_A", "Scaniverse LiDAR", "LiDAR close-up"),
    ("photo_mesh_A", "Object Capture", "photo mesh"),
    ("jfd12_track_and_car", "Refined, redrawn", "clean model"),
]
TYPICAL_ERROR = "{:.1f} mm"
MIN_MAX = "per photo: {:.1f} to {:.1f}"

TRACK_A_PHOTOS = 1, 2, 3, 4  # the other four show track B

COUNT = 135  # pictures of the whole film
# between which two pictures the points light up, the numbers count up from 0, "min" and "max" appear
POINTS_COME, NUMBERS_RUN, MIN_MAX_COME = (14, 40), (14, 48), (44, 58)
TURN = 116, 86  # from which side to look, degrees, in the first and in the last picture
FROM_ABOVE = 14  # how far from above to look, degrees

WIDTH, HEIGHT = 1280, 720
PANEL = 416, 365  # pixels, width and height
LEFT, TOP = (8, 432, 856), 102  # upper left corners of the three panels
CENTRE = np.array([-100.0, 240.0, -89.0])  # mm, this place is in the middle of each panel
SCALE = 1.4  # mm per pixel

ERROR_STEPS = [0, 1.5, 4, 8, 12]  # mm, the colours in between are mixed
ERROR_COLOURS = np.array([[70, 200, 255], [90, 225, 190], [255, 214, 80], [255, 120, 60], [255, 50, 75]], float)
BACKGROUND = np.array(ImageColor.getrgb(style.BACKGROUND), float)
GREY, LIGHT_GREY = (182, 182, 178), (206, 206, 202)  # lighter than in the charts, for small screens


# ---------------------------------------------------------------- small helpers


def share_of(picture, pictures):
    """0 before the first of two pictures, 1 after the second one, a soft curve in between."""
    first, last = pictures
    return float(data.smooth_step((picture - first) / (last - first)))


def error_colour(error):
    """Errors in mm -> red, green, blue from 0 to 255."""
    return np.stack([np.interp(error, ERROR_STEPS, ERROR_COLOURS[:, c]) for c in range(3)], -1)


def faded(colour, share):
    """A colour for Pillow that comes out of the background: share 0 is the background, 1 the colour itself."""
    return tuple(int(v) for v in np.rint(BACKGROUND + (np.asarray(colour) - BACKGROUND) * share))


def typical_errors():
    """Average, best and worst photo for each model, in mm."""
    rows = meshes.read_rows("outline_in_box.csv")
    result = []
    for _, _, model in MODELS:
        errors = {row["photo"]: float(row["median_mm"]) for row in rows if row["model"] == model}
        average = errors.pop("all photos")
        result.append((average, min(errors.values()), max(errors.values())))
    return result


# ---------------------------------------------------------------- one picture


class FastRayCaster(side_by_side.RayCaster):
    """The one of side_by_side.py with Embree instead of libigl. It needs about a fifth of the processor time."""

    def __init__(self, mesh):
        super().__init__(mesh)
        self.scene = rtcore_scene.EmbreeScene()
        self.mesh = TriangleMesh(self.scene, mesh.points[mesh.triangles].astype(np.float32))

    def first_hit(self, start, direction):
        start, direction = (np.ascontiguousarray(rays, np.float32) for rays in (start, direction))
        found = self.scene.run(start, direction, output=True)
        return found["primID"], found["tfar"].astype(float), np.column_stack([found["u"], found["v"]]).astype(float)


def add_points(panel, column, row, colours, strength):
    """Draws each point as a small bright spot with a soft glow around it. strength: 0 to 1."""
    spots = np.zeros((*panel.shape[:2], 4))  # for each pixel the sum of the colours and the number of the points
    values = np.c_[colours, np.ones(len(colours))]
    left, top = np.floor(column).astype(int), np.floor(row).astype(int)
    for x, y in ((left, top), (left + 1, top), (left, top + 1), (left + 1, top + 1)):
        share = (1 - abs(column - x)) * (1 - abs(row - y))  # of the four pixels around a point the nearest gets most
        np.add.at(spots, (y, x), share[:, None] * values)
    sharp, glow = (cv2.GaussianBlur(spots, (0, 0), size) for size in (0.75, 4))  # pixels
    colour, number = sharp[..., :3], sharp[..., 3:]
    cover = np.clip(1.5 * number, 0, 1) * strength
    panel = panel * (1 - cover) + colour / np.maximum(number, 1e-6) * cover
    return panel + np.minimum(0.35 * glow[..., :3], 60) * strength


def write_texts(page, picture, errors):
    """Title, the name and the errors of each model below its panel, and the colour scale.

    The two lower corners stay free: there X puts the time and the button for the sound.
    """
    pen = ImageDraw.Draw(page)
    pen.text((40, 54), TITLE, font=style.font(52, True), fill=style.INK, anchor="ls")
    pen.text((40, 97), SECOND_LINE, font=style.font(35), fill=GREY, anchor="ls")

    bar = error_colour(np.linspace(ERROR_STEPS[0], ERROR_STEPS[-1], 230))
    page.paste(Image.fromarray(np.tile(np.rint(bar), (16, 1, 1)).astype(np.uint8)), (525, 664))
    pen.text((511, 681), f"error  {ERROR_STEPS[0]}", font=style.font(33), fill=GREY, anchor="rs")
    pen.text((769, 681), f"{ERROR_STEPS[-1]}+ mm", font=style.font(33), fill=GREY, anchor="ls")

    for (_, name, _), left, (typical, best, worst) in zip(MODELS, LEFT, errors):
        middle = left + PANEL[0] / 2
        number = TYPICAL_ERROR.format(typical * share_of(picture, NUMBERS_RUN))
        colour = faded(error_colour(typical), share_of(picture, POINTS_COME))
        light = faded(LIGHT_GREY, share_of(picture, MIN_MAX_COME))
        pen.text((middle, 492), name, font=style.font(33, True), fill=style.INK, anchor="ms")
        pen.text((middle, 549), number, font=style.font(62, True), fill=colour, anchor="ms")
        pen.text((middle, 594), MIN_MAX.format(best, worst), font=style.font(34), fill=light, anchor="ms")


class Film:
    """Everything that stays the same from picture to picture. Worked out once in every process."""

    def __init__(self, samples):
        self.samples = samples
        self.casters = [FastRayCaster(meshes.load(file)) for file, _, _ in MODELS]
        points = np.load(meshes.RESULTS / "outline_points.npz")
        here = np.isin(points["photo"], TRACK_A_PHOTOS)  # only points of the toy that is drawn below them
        self.places = points["place_hundredth_mm"][here] / 100
        colours = error_colour(points["error_hundredth_mm"][here] / 100)  # points x models x 3
        columns = [points["model"].tolist().index(model) for _, _, model in MODELS]
        self.colours = [colours[:, column] for column in columns]
        self.errors = typical_errors()

    def seen_points(self, turn):
        """Which points can be seen, and their columns and rows in a panel."""
        right, up, to_viewer = side_by_side.view(turn, FROM_ABOVE)
        column = (self.places - CENTRE) @ right / SCALE + PANEL[0] / 2 - 0.5  # 0 is the middle of the first pixel
        row = PANEL[1] / 2 - (self.places - CENTRE) @ up / SCALE - 0.5
        inside = (column > 3) & (column < PANEL[0] - 3) & (row > 3) & (row < PANEL[1] - 3)
        start = self.places + 2.5 * to_viewer  # mm in front of the surface, so that it does not hide its own points
        refined = self.casters[-1]  # the last one in MODELS
        is_free = refined.first_hit(start, np.broadcast_to(to_viewer, start.shape))[0] < 0
        seen = inside & is_free
        return seen, column[seen], row[seen]

    def draw(self, picture):
        """One finished picture."""
        turn = TURN[0] + (TURN[1] - TURN[0]) * picture / (COUNT - 1)
        seen, column, row = self.seen_points(turn)
        strength = share_of(picture, POINTS_COME)
        page = Image.new("RGB", (WIDTH, HEIGHT), style.BACKGROUND)
        for caster, colours, left in zip(self.casters, self.colours, LEFT):
            panel = 255 * side_by_side.draw(caster, turn, FROM_ABOVE, self.samples, PANEL, CENTRE, SCALE)
            panel = BACKGROUND + (panel - BACKGROUND) * (1 - 0.42 * strength)  # darker, so that the points stand out
            panel = add_points(panel, column, row, colours[seen], strength)
            page.paste(Image.fromarray(np.rint(panel.clip(0, 255)).astype(np.uint8)), (left, TOP))
        write_texts(page, picture, self.errors)
        return page


# ---------------------------------------------------------------- work in several processes

film = None  # one Film per process


def prepare(samples):
    global film
    cv2.setNumThreads(1)
    film = Film(samples)


def draw_and_save(job):
    picture, folder = job
    film.draw(picture).save(folder / f"{picture:04d}.png")
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pictures", default="all", help="which pictures: all, 0-134 or 0,30,134")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT / "error_panels", help="folder for the pictures")
    parser.add_argument("--samples", type=int, default=2, help="rays across a pixel, 1 is rough and quick")
    parser.add_argument("--processes", type=int, default=3, help="pictures at the same time, each needs about 1 GB")
    chosen = parser.parse_args()
    chosen.out.mkdir(parents=True, exist_ok=True)
    jobs = [(picture, chosen.out) for picture in data.picture_numbers(chosen.pictures, COUNT)]
    # this kind of pool stops with an error if a process cannot start, the older one would try again for ever
    with ProcessPoolExecutor(min(chosen.processes, len(jobs)), None, prepare, (chosen.samples,)) as pool:
        for picture in pool.map(draw_and_save, jobs):
            print(f"picture {picture}", flush=True)


if __name__ == "__main__":
    main()
