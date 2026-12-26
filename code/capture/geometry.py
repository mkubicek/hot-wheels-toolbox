"""Camera and visibility calculations, shared by the app and the tools. Needs only numpy. Not started by itself.

All lengths are millimetres in the object's own frame, y points up. A `pose` is a 3 x 4 matrix [R | t] that turns a
point of this frame into the frame of the camera: x to the right, y down, z into the picture.
"""

import numpy as np

# The camera of the phone. Measured with tools/mapper.py from 184 photos of one phone (its main camera, "26 mm").
FOCAL_35MM = 26.0  # used when a picture does not say what lens it was taken with
FOCAL_FACTOR = 1.0192  # real focal length / the one given in the photo
BEND = 0.0102  # how much the lens bends straight lines (first radial term)
DIAGONAL_35MM = 43.2666  # diagonal of a 24 x 36 mm picture

PHOTO_SIDE = 4032  # longer side of a 12 megapixel photo. Coverage is counted for photos of this size.


def focal_length(width, height, focal_35mm=None):
    """Focal length in pixels."""
    return (focal_35mm or FOCAL_35MM) / DIAGONAL_35MM * float(np.hypot(width, height)) * FOCAL_FACTOR


def camera_position(pose):
    return -pose[:, :3].T @ pose[:, 3]


def look_at(eye, target):
    """Pose of a camera that is held level and aims at the target."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    return np.c_[rotation, -rotation @ eye]


def on_sphere(target, distance, turn, height):
    """The point at this distance from the target, turned round the upright axis and raised, both in degrees."""
    a, e = np.radians([turn, height])
    return target + distance * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])


def angle_between(a, b):
    """In degrees."""
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


class Surface:
    """The surface of the object as points ("parts"), and what hides them."""

    def __init__(self, parts, normals, free, directions, distance):
        self.parts = parts  # points spread evenly over the surface
        self.normals = normals  # the direction each part faces
        self.free = free  # part x direction -> distance to the first thing in the way
        self.directions = directions  # 642 unit vectors, evenly spread
        self.fine_enough = 2.5 * 850 / distance  # pixels for each millimetre. distance = that of the wide photos

    def shows(self, pose, size):
        """Which parts a photo shows well, and from which direction: two lists of equal length.

        Well means: inside the frame, not hidden, not too slanted, and from not much further away than planned. For
        the track that is 2.5 pixels for each millimetre, if this were a 12 megapixel photo.
        """
        width, height = size
        focal = focal_length(width, height) * PHOTO_SIDE / max(width, height)
        width, height = width * PHOTO_SIDE / max(size), height * PHOTO_SIDE / max(size)

        seen = self.parts @ pose[:, :3].T + pose[:, 3]
        depth = np.maximum(seen[:, 2], 1)
        x, y = seen[:, 0] / depth * focal, seen[:, 1] / depth * focal
        to_camera = camera_position(pose) - self.parts
        distance = np.linalg.norm(to_camera, axis=1)
        to_camera /= distance[:, None]
        direction = (to_camera @ self.directions.T).argmax(1)

        in_frame = (seen[:, 2] > 60) & (np.abs(x) < 0.48 * width) & (np.abs(y) < 0.48 * height)
        not_slanted = (to_camera * self.normals).sum(1) > 0.42
        not_hidden = self.free[np.arange(len(direction)), direction] > distance - 15
        good = in_frame & not_slanted & not_hidden & (focal / distance > self.fine_enough)
        return np.flatnonzero(good), direction[good]
