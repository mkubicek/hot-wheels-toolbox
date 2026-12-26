# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.13", "scipy>=1.13"]
# ///
"""Film scene "bundle adjustment", step 2 of 2: lines of sight first miss the matched points, then they meet there.

    JFD12_PRIVATE=<folder> blender -b --factory-startup -P code/render/reconstruction.py -- --hold
    JFD12_PRIVATE=<folder> uv run code/render/lines_of_sight.py

NEEDS PRIVATE DATA from the photo reconstruction of track A, three files:
    camera_positions_A.npz   C: where the camera stood for each photo in mm (n x 3), R: its directions (n x 3 x 3)
    matched_points_A.npz     X: points in mm that were found in more than one photo (n x 3)
    point_cloud_A.npz        X: points in mm (n x 3), used here only to pick matched points that lie on the toy
They are not in this repository, because the points show parts of a room. All places are in the frame of the clean 3D
model: y points up, the table top lies at y = 20.5.

Input    out/render/reconstruction_hold/ (pictures and views.json from step 1), the three files
Output   out/render/lines_of_sight/0000.png to 0079.png, 30 pictures per second
Time     about 15 seconds for all pictures

In a bundle adjustment the software moves all cameras and all points together, until the lines of sight from all photos
meet as well as they can. This scene explains the idea. It does not show the calculation, which is in
code/measure/photos/calibrate_photos.py and has 25,669 points of its own.

What is measured: the places of the cameras and of the 11 points where the lines meet. Both come from the photo map, see
code/capture/tools/mapper.py.

What is only a drawing:
- How far the lines miss at the start: 30 to 75 mm, so that everybody can see it. The real ones missed by a few
  millimetres at most, because code/measure/photos/match_points.py only takes matches within 16 pixels. In which
  direction the lines of a camera miss is chosen by chance.
- How they come together: here the cameras and the points stand still, and the lines tremble and swing. In the
  calculation the cameras and the points move.
- Which cameras look at a point: 12 chosen by chance from all that have it inside their picture. Nobody checked whether
  the photo really shows the point. Some lines go through a part of the toy.
"""

import argparse
import json
import math
import pathlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

import render_data as data

POINTS, LINES = 11, 12  # matched points in the scene, lines of sight for each of them
MISS = 30, 75  # mm, smallest and largest miss of a camera at the start
HALF_WIDTH, HALF_HEIGHT = 0.49, 0.65  # half the size of a photo at a distance of 1, like the pyramids of step 1
LINE_COLOUR, POINT_COLOUR = np.array([190, 226, 255.0]), np.array([160, 240, 255.0])  # blue, green, red


def rise(time, start, length):
    """0 until start, 1 from start + length on, a soft step in between. Times are shares of the scene, 0 to 1."""
    return float(data.smooth_step((time - start) / length))


# ---------------------------------------------------------------- which points, which cameras


def points_on_toy(matched, cloud):
    """Matched points all over the toy: first the highest one, then always the one farthest from those before."""
    distance = cKDTree(cloud).query(matched)[0]
    on_toy = matched[(distance < 3) & (matched[:, 1] > 60)]  # mm; the table top is at 20.5
    points = [on_toy[on_toy[:, 1].argmax()]]
    while len(points) < POINTS:
        gaps = np.linalg.norm(on_toy[:, None] - np.array(points), axis=2)
        points.append(on_toy[gaps.min(1).argmax()])
    return np.array(points)


def cameras_towards(point, places, directions):
    """Numbers of all cameras that have the point inside their picture. What stands in front of it does not count."""
    right, down, ahead = np.einsum("nji,nj->in", directions, point - places)
    inside = (np.abs(right) < HALF_WIDTH * ahead) & (np.abs(down) < HALF_HEIGHT * ahead)
    return np.flatnonzero(inside & (ahead > 0))


# ---------------------------------------------------------------- the pictures


class View:
    """What Blender's camera saw in one picture of step 1. It says where in the picture a place lies."""

    def __init__(self, eye, target, lens, shape):
        """lens: its length divided by the width of the sensor; shape: height and width of the picture in pixels"""
        self.height, self.width = shape[:2]
        self.eye = np.array(eye)
        self.ahead = np.array(target) - self.eye
        self.ahead /= np.linalg.norm(self.ahead)
        self.right = np.cross(self.ahead, [0, 1, 0])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.ahead)
        self.lens = lens * self.width

    def to_picture(self, places):
        """Places (mm) -> pixels and distance from the camera."""
        way = places - self.eye
        distance = way @ self.ahead
        x = self.width / 2 + self.lens * (way @ self.right) / distance
        y = self.height / 2 - self.lens * (way @ self.up) / distance
        return np.stack([x, y], 1), distance


class Scene:
    """The matched points and their lines of sight."""

    def __init__(self, places, directions, points):
        self.places, self.points = places, points
        dice = np.random.default_rng(12)
        self.lines = []  # (number of the point, number of the camera)
        for number, point in enumerate(points):
            cameras = cameras_towards(point, places, directions)
            self.lines += [(number, camera) for camera in dice.choice(cameras, min(LINES, len(cameras)), False)]
        direction = dice.normal(size=(len(places), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        self.misses = direction * dice.uniform(*MISS, (len(places), 1))

    def draw_lines(self, view, time, met, miss):
        """miss: how much of its full miss each line still has.

        The lines are not smoothed. OpenCV before version 4.13 draws a quarter of their pixels one pixel off.
        """
        layer = np.zeros((view.height, view.width), np.float32)
        thickness = max(1, round(view.width / 1280))
        for point, camera in self.lines:
            start = self.places[camera]
            goal = self.points[point] + miss * self.misses[camera]
            way = (goal - start) * (1.15 - 0.1 * met)  # a line goes on a little behind its point
            length = rise(time, 0.02 + 0.1 * point / POINTS, 0.1)  # it grows out of the camera, point after point
            ends, distance = view.to_picture(start + way * np.array([[0.03], [length]]))
            if distance.min() > 50:  # mm; a line that comes too close would shoot across the whole picture
                eighths = np.round(ends * 8).astype(int).tolist()  # OpenCV takes parts of a pixel as whole numbers
                cv2.line(layer, *eighths, 0.42 + 0.2 * met, thickness, cv2.LINE_8, 3)
        return layer

    def draw_points(self, view, brightness, radius):
        layer = np.zeros((view.height, view.width), np.float32)
        for spot in view.to_picture(self.points)[0]:
            eighths = [int(v * 8) for v in spot]
            cv2.circle(layer, eighths, int(radius * 8), brightness, -1, cv2.LINE_8, 3)
        return layer

    def draw(self, picture, time, view):
        """Draws lines and points over one picture, so nothing in it can hide them."""
        shown = rise(time, 0, 0.16)  # the picture gets darker and the lines come in
        met = rise(time, 0.28, 0.42)  # 0 while the lines miss their points, 1 when they meet there
        miss = (1 - met) * (1 + 0.25 * math.sin(43.45 * time) * (1 - met))  # trembles until the lines meet
        lit = rise(met, 0.82, 0.18)  # the points appear when the lines have almost met
        flash = max(0.0, 1 - abs(time - 0.74) / 0.09)  # and light up shortly after that
        scale = view.width / 1280  # all sizes here are meant for 1280 pixels

        lines = self.draw_lines(view, time, met, miss)
        lines += 0.9 * cv2.GaussianBlur(lines, (0, 0), 3.5 * scale)
        points = self.draw_points(view, lit, (3.2 + 3.5 * flash) * scale)
        points += (1.6 + 2.5 * flash) * cv2.GaussianBlur(points, (0, 0), 9 * scale)
        result = picture.astype(np.float32) * (1 - 0.38 * shown)
        result += lines[..., None] * LINE_COLOUR * shown
        result += points[..., None] * POINT_COLOUR
        return result.clip(0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=pathlib.Path, default=data.OUT / "reconstruction_hold", help="from step 1")
    parser.add_argument("--out", type=pathlib.Path, default=data.OUT / "lines_of_sight", help="folder to write")
    chosen = parser.parse_args()
    cameras = np.load(data.private_file("camera_positions_A", "places of the camera"))
    matched = np.load(data.private_file("matched_points_A", "points found in more than one photo"))["X"]
    cloud = np.load(data.private_file("point_cloud_A", "points from the photos"))["X"]
    files = sorted(chosen.folder.glob("[0-9][0-9][0-9][0-9].png"))
    if not files or not (chosen.folder / "views.json").exists():
        parser.error(f"no pictures with views.json in {chosen.folder}, run reconstruction.py with --hold first")

    step_1 = json.loads((chosen.folder / "views.json").read_text())
    scene = Scene(cameras["C"], cameras["R"], points_on_toy(matched, cloud))
    last = len(step_1["views"]) - 1  # all pictures of the scene are in there, even if step 1 has drawn only some
    chosen.out.mkdir(parents=True, exist_ok=True)
    for file in files:
        picture = cv2.imread(str(file))
        seen = step_1["views"][file.stem]
        view = View(seen["eye_mm"], seen["target_mm"], step_1["lens_mm"] / step_1["sensor_mm"], picture.shape)
        cv2.imwrite(str(chosen.out / file.name), scene.draw(picture, int(file.stem) / last, view))
    print(f"{len(files)} pictures with {len(scene.lines)} lines of sight written to {chosen.out}")


if __name__ == "__main__":
    main()
