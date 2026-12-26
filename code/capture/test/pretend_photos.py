# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "scipy==1.18.1",
#     "trimesh==5.2.6",
#     "embreex==4.4.0.post1",
# ]
# ///
"""Takes pretend photos, so that everything in this folder can be tried without a phone and without a real photo.

The raw 3D model of track A stands on a table. Model and table are painted with a pattern of small random blocks, and
the picture is what the main camera of the phone would see from a given place. The pattern is much richer than plain
plastic. So these photos test the software, not how well it copes with a real toy.

input:   models/photo_mesh_A.glb of this repository
output:  <folder>/photos/pretend_0001.jpg ...
         <folder>/model/            what Object Capture (tools/recon.swift) would make from them if it made no errors:
                                    model.ply and poses.json. Like the real one it has no known size and is not level.
         <folder>/true_poses.json   where each photo was really taken
run:     uv run test/pretend_photos.py <folder> [--count 60]
time:    1 to 3 s for each photo
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import ExifTags, Image
from scipy.spatial.transform import Rotation
from trimesh.ray.ray_pyembree import RayMeshIntersector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from geometry import BEND, FOCAL_35MM, camera_position, focal_length, look_at, on_sphere  # noqa: E402

MODEL = HERE.parents[2] / "models" / "photo_mesh_A.glb"
MOVE = np.array([-26.95, 20.5, 36.36])  # from the origin of the model file to the origin used in objects/jfd12.json, mm
TABLE = 20.5  # height of the table, mm
MIDDLE = np.array([-95.0, 200.0, -35.0])  # the point most photos aim at, mm

BLUE, GREY = np.array([70, 165, 235]), np.array([190, 185, 175])  # colours of the toy and of the table


def blocks(points, size, seed):
    """A random grey value 0..1 for each cube of this size. Fixed in space, so all photos see the same pattern."""
    cell = np.floor(points / size).astype(np.int64)
    mixed = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791) ^ (seed * 2654435761)
    mixed = (mixed ^ (mixed >> 13)) * 1274126177
    return ((mixed ^ (mixed >> 16)) & 255).astype(np.float32) / 255


class PretendCamera:
    def __init__(self):
        toy = trimesh.load(MODEL, force="mesh", process=False)
        self.toy = trimesh.Trimesh(np.asarray(toy.vertices) * 1000 + MOVE, toy.faces, process=False)
        scene = trimesh.util.concatenate([self.toy, self.table(3000)])
        self.rays = RayMeshIntersector(scene)
        self.corner = scene.triangles[:, 0].astype(np.float32)
        self.normal = scene.face_normals.astype(np.float32)

    @staticmethod
    def table(half_width):
        near, far = -half_width, half_width
        corners = [[near, TABLE, near], [far, TABLE, near], [far, TABLE, far], [near, TABLE, far]]
        return trimesh.Trimesh(corners, [[0, 2, 1], [0, 3, 2]], process=False)

    @staticmethod
    def paint(points, normals, on_toy):
        """The colour of these points, 0 to 255."""
        pattern = 0.45 * blocks(points, 20, 1) + 0.35 * blocks(points, 8, 2) + 0.2 * blocks(points, 3, 3)
        light = 0.55 + 0.45 * np.abs(normals @ np.array([0.35, 0.85, 0.4]))
        strength = np.where(on_toy, 1.0, 0.8)
        shade = light * (1 - strength + strength * (0.35 + 1.1 * pattern))
        return np.clip(np.where(on_toy[:, None], BLUE, GREY) * shade[:, None], 0, 255)

    def picture(self, pose, width, height):
        """What the camera sees, as an upright RGB picture."""
        rotation = pose[:, :3]
        eye = camera_position(pose)
        x, y = np.meshgrid(np.arange(width) + 0.5 - width / 2, np.arange(height) + 0.5 - height / 2)
        seen = np.c_[x.ravel(), y.ravel()] / focal_length(width, height)
        straight = seen.copy()
        for _ in range(3):  # take the bend of the lens out again
            straight = seen / (1 + BEND * (straight**2).sum(1, keepdims=True))
        direction = np.c_[straight, np.ones(len(straight))] @ rotation
        direction = (direction / np.linalg.norm(direction, axis=1, keepdims=True)).astype(np.float32)

        first = self.rays.intersects_first(np.broadcast_to(eye.astype(np.float32), direction.shape), direction)
        hit = first >= 0
        face = first[hit]
        normal = self.normal[face]
        distance = ((self.corner[face] - eye) * normal).sum(1) / (normal * direction[hit]).sum(1)
        point = eye + distance[:, None] * direction[hit]

        colour = np.full((len(direction), 3), [205, 210, 215], np.float32)  # the wall behind the table
        colour[hit] = self.paint(point, normal, face < len(self.toy.faces))
        return colour.reshape(height, width, 3).astype(np.uint8)


def save_photo(file, picture, sideways=False):
    """Writes a JPEG with the focal length in it. sideways = as phones do it: turned pixels plus a note to turn them."""
    details = Image.Exif()
    details[ExifTags.Base.Orientation] = 6 if sideways else 1
    details.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = int(FOCAL_35MM)
    pixels = np.rot90(picture) if sideways else picture
    Image.fromarray(np.ascontiguousarray(pixels)).save(file, "JPEG", quality=92, exif=details)


def places(count, seed=0):
    """Camera poses for a first set of photos: three rounds and some close-ups, all a little off, as by hand."""
    chance = np.random.default_rng(seed)
    kinds = [(850, 8, 0.32), (850, 31, 0.32), (850, 56, 0.2), (420, 45, 0.16)]  # distance mm, height deg, share
    poses = []
    for distance, height, share in kinds:
        number = round(count * share)
        for i in range(number):
            target = MIDDLE + chance.normal(0, 25, 3)
            if distance < 500:
                target = target + chance.uniform([-250, -60, -180], [250, 60, 180])
            turn = (i + chance.uniform(-0.2, 0.2)) * 360 / number
            eye = on_sphere(target, distance * chance.uniform(0.93, 1.07), turn, height + chance.normal(0, 2))
            poses.append(look_at(eye, target))
    return poses


def save_model(folder, camera, photos):
    """Writes the model and the camera positions as Object Capture would: another size, another origin, not level."""
    size = 0.00137
    tilt = Rotation.from_euler("yxz", [70, 0.8, -0.5], degrees=True).as_matrix()
    shift = np.array([0.31, -0.22, 0.05])

    def into_model(points):
        return size * points @ tilt.T + shift

    table = camera.table(700)
    for _ in range(5):
        table = table.subdivide()
    parts = trimesh.util.concatenate([camera.toy, table])
    on_toy = np.arange(len(parts.vertices)) < len(camera.toy.vertices)
    colours = camera.paint(np.asarray(parts.vertices), np.asarray(parts.vertex_normals), on_toy)
    vertices = into_model(np.asarray(parts.vertices))
    model = trimesh.Trimesh(vertices, parts.faces, vertex_colors=colours.astype(np.uint8), process=False)
    folder.mkdir(parents=True, exist_ok=True)
    model.export(folder / "model.ply")

    poses = {}
    for name, (pose, sideways) in photos.items():
        axes = pose[:, :3].T  # of the upright picture: right, down, forward
        if sideways:
            axes = np.c_[axes[:, 1], -axes[:, 0], axes[:, 2]]  # the sensor lies a quarter turn to the left
        axes = tilt @ axes * [1, -1, -1]  # Object Capture counts right, up, backwards
        poses[name] = [*into_model(camera_position(pose)).tolist(), *Rotation.from_matrix(axes).as_quat().tolist()]
    (folder / "poses.json").write_text(json.dumps(poses))


def main():
    options = argparse.ArgumentParser(description="Render pretend photos of the painted track.")
    options.add_argument("folder", type=Path)
    options.add_argument("--count", type=int, default=60)
    options.add_argument("--long-side", type=int, default=2016, help="pixels of the longer side")
    args = options.parse_args()

    (args.folder / "photos").mkdir(parents=True, exist_ok=True)
    camera = PretendCamera()
    width, height = args.long_side * 3 // 4, args.long_side
    photos = {}
    for number, pose in enumerate(places(args.count), 1):
        name, sideways = f"pretend_{number:04d}", number % 2 == 0
        save_photo(args.folder / "photos" / f"{name}.jpg", camera.picture(pose, width, height), sideways)
        photos[name] = pose, sideways
    truth = {name: np.round(pose, 6).tolist() for name, (pose, _) in photos.items()}
    (args.folder / "true_poses.json").write_text(json.dumps(truth))
    save_model(args.folder / "model", camera, photos)
    print(f"{len(photos)} photos in {args.folder / 'photos'}, the model in {args.folder / 'model'}")


if __name__ == "__main__":
    main()
