"""Knows the object: where a picture was taken from, which parts it shows, and which views are still wanted.

Part of the capture app (see README.md), used by server.py, engine.py and tools/make_map.py. Not started by itself.

Lengths, frames and poses: see geometry.py.

The guide folder is made by tools/build_guide.py:

    plan.json    the wanted views, in the order in which they are asked for
    shape.npz    points on the surface, and how far one can look from each of them in 642 directions
    mesh.bin     light 3D model for the phone, only read by the web page
    points.npz   places on the object that can be recognised in a picture. Made from first photos of the object by
                 tools/make_map.py. Without this file the app cannot tell where the phone is.
"""

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from geometry import BEND, Surface, angle_between, camera_position, focal_length
from PIL import Image

LONGEST_LIVE_SIDE = 2000  # live pictures have 720 pixels; much larger ones are refused


def find_features(gray, count, largest_first=False):
    """Finds up to `count` spots that are easy to recognise. Returns their positions and descriptions (RootSIFT)."""
    detector = cv2.SIFT_create(nfeatures=count, contrastThreshold=0.012, edgeThreshold=12)
    spots, description = detector.detectAndCompute(gray, None)
    if description is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    positions = np.array([spot.pt for spot in spots], np.float32)
    description = np.sqrt(description / np.maximum(description.sum(1, keepdims=True), 1e-6)).astype(np.float32)
    if largest_first:
        order = np.argsort([-spot.size for spot in spots])
        return positions[order], description[order]
    return positions, description


class Guide:
    def __init__(self, folder):
        folder = Path(folder)

        plan = json.loads((folder / "plan.json").read_text())
        self.middle = np.array(plan["middle"], float)  # the point the rounds look at
        self.table = plan["table"]  # its height
        self.scale = plan["distance"] / 850  # the limits in locate() and find() were set for photos from 850 mm away
        self.views = plan["views"]
        for view in self.views:
            view["eye"] = np.array(view["eye"], float)
            view["at"] = np.array(view["at"], float)

        shape = np.load(folder / "shape.npz")
        self.surface = Surface(shape["parts"], shape["normals"], shape["free"], shape["directions"], plan["distance"])
        self.wanted = shape["wanted"]  # from how many directions each part should be seen
        self.hidden = shape["hidden"]  # parts that cannot be seen from anywhere

        self.has_map = (folder / "points.npz").exists()
        if self.has_map:
            self._load_map(np.load(folder / "points.npz"))

    def _load_map(self, stored):
        self.points = stored["points"].astype(np.float32)  # 3D points on the object
        self.point_of = stored["point_of"]  # description number -> point number. A point has several descriptions,
        self.seen_from = stored["seen_from"]  # one for each side it was seen from
        descriptions = stored["descriptions"].astype(np.float32) / 255
        self.descriptions = (descriptions / np.linalg.norm(descriptions, axis=1, keepdims=True)).T.copy()

        # Descriptions that belong to the same spot (a cube of 5 mm) do not compete with each other in locate().
        cubes = np.round(self.points / 5).astype(int)
        self.spot_of = np.unique(cubes, axis=0, return_inverse=True)[1].ravel()[self.point_of]
        order = np.argsort(self.spot_of, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(self.spot_of[order])) + 1]
        rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
        first_twelve = rank < 12
        nobody = len(order)
        self.neighbours = np.full((self.spot_of.max() + 1, 12), nobody)
        self.neighbours[self.spot_of[order][first_twelve], rank[first_twelve]] = order[first_twelve]

    # ---------- where was it taken? ----------

    def locate(self, positions, descriptions, size, focal, near=None, tolerance=6.0, least=16):
        """Finds the pose of a picture from its features, or None.

        near = rough camera position, if known: then only the sides visible from there are compared. Faster and safer.
        tolerance = allowed error in pixels, least = how many features must agree.
        """
        use = np.arange(len(self.point_of))
        if near is not None:
            to_camera = near - self.points[self.point_of]
            facing = (to_camera * self.seen_from).sum(1) > 0.72 * np.linalg.norm(to_camera, axis=1)
            use = np.flatnonzero(facing)
        if len(use) < 50 or len(descriptions) < 12:
            return None

        # Compare every feature with every description of the map. The last column stands for "nobody".
        likeness = np.hstack(
            [descriptions @ self.descriptions[:, use], np.full((len(descriptions), 1), -1, np.float32)]
        )
        row = np.arange(len(descriptions))
        best = likeness.argmax(1)
        best_score = likeness[row, best]

        # The runner-up must come from another spot on the object: blank out the best one and its neighbours.
        column_of = np.full(len(self.point_of) + 1, len(use))
        column_of[use] = np.arange(len(use))
        likeness[row[:, None], column_of[self.neighbours[self.spot_of[use[best]]]]] = -1
        likeness[row, best] = -1
        second_score = likeness.max(1)
        best_distance = np.sqrt(np.maximum(0, 2 - 2 * best_score))
        second_distance = np.sqrt(np.maximum(1e-9, 2 - 2 * second_score))
        clear = (best_score > 0.72) & (best_distance < 0.9 * second_distance)
        if clear.sum() < 12:
            return None

        width, height = size
        camera = pycolmap.Camera(
            model="SIMPLE_RADIAL",
            width=int(width),
            height=int(height),
            params=[focal, width / 2, height / 2, BEND],
        )
        options = pycolmap.AbsolutePoseEstimationOptions()
        options.ransac.max_error = tolerance
        options.ransac.min_inlier_ratio = 0.04
        options.ransac.max_num_trials = 4000
        options.ransac.confidence = 0.999
        matched = self.point_of[use[best[clear]]]
        result = pycolmap.estimate_and_refine_absolute_pose(
            positions[clear].astype(float), self.points[matched].astype(float), camera, options
        )
        if result is None or result["num_inliers"] < least:
            return None
        agreeing = result["inlier_mask"]
        if len(np.unique(matched[agreeing])) < least * 0.7:
            return None

        pose = result["cam_from_world"].matrix()
        place = camera_position(pose)
        above_table = place[1] > self.table - 70.5
        in_the_room = np.linalg.norm(place - self.middle) < 3000 * self.scale
        if not (above_table and in_the_room):
            return None
        return {
            "pose": pose,
            "place": place,
            "agree": int(result["num_inliers"]),
            "features": np.flatnonzero(clear)[agreeing],
        }

    def find(self, positions, descriptions, size, focal, near=None, tolerance=6.0):
        """Like locate, but a second, identical object may stand in the picture. The one in front is meant."""
        if not self.has_map:
            return None
        result = self.locate(positions, descriptions, size, focal, near, tolerance) if near is not None else None
        result = result or self.locate(positions, descriptions, size, focal, None, tolerance)
        if result is None:
            return None

        def distance(found):
            return float(np.linalg.norm(self.middle - found["place"]))

        off_centre = angle_between(result["pose"][2, :3], self.middle - result["place"])
        if distance(result) > 1300 * self.scale or (distance(result) > 650 * self.scale and off_centre > 20):
            rest = np.setdiff1d(np.arange(len(positions)), result["features"])
            other = self.locate(positions[rest], descriptions[rest], size, focal, None, tolerance)
            if other and distance(other) < distance(result) - 150 * self.scale:
                result = other
        return result

    def look(self, jpeg, near=None):
        """Finds the pose of one small live picture, or None."""
        try:  # read the size first, so that a tiny file cannot unpack into a gigantic picture
            size = Image.open(io.BytesIO(jpeg), formats=["JPEG"]).size
        except (OSError, Image.DecompressionBombError):
            return None
        if max(size) > LONGEST_LIVE_SIDE:
            return None
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        height, width = gray.shape
        positions, descriptions = find_features(gray, 1100)
        return self.find(positions, descriptions, (width, height), focal_length(width, height), near)

    # ---------- what does it show? ----------

    def shows(self, pose, size):
        """Which parts a photo shows well, and from which direction: two lists of equal length."""
        return self.surface.shows(pose, size)

    def cover(self, shown):
        """0 to 255 for each part: how completely the photos show it. `shown` holds the results of shows()."""
        got = np.zeros((len(self.surface.parts), len(self.surface.directions)), bool)
        for part, direction in shown:
            got[part, direction] = True
        return np.minimum(255, 255 * got.sum(1) / self.wanted).astype(np.uint8)

    def fulfils(self, view, pose):
        """Is a photo with this pose good enough for the wanted view?"""
        wide = view["wide"]
        real = camera_position(pose) - view["at"]
        ideal = view["eye"] - view["at"]
        distance_ratio = np.linalg.norm(real) / np.linalg.norm(ideal)
        target = pose[:, :3] @ view["at"] + pose[:, 3]
        aim_error = np.degrees(np.arctan2(np.hypot(target[0], target[1]), target[2]))
        return (
            0.66 < distance_ratio < 1.45
            and target[2] > 0
            and aim_error < (18 if wide else 20)
            and angle_between(real, ideal) <= (10 if wide else 15)
        )
