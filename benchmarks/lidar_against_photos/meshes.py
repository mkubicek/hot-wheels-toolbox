"""Reads the 3D models of this repository, measures distances between them and lays one onto another.

Not a script of its own, the other scripts in this folder import it.

All places are millimetres in the frame of the clean 3D model: y points up, the table top lies at y = 20.5.
"""

import csv
import json
import pathlib
import struct
from typing import NamedTuple

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
MODELS = REPO / "models"
RESULTS = HERE / "results"  # the numbers of our own run
OUT = REPO / "out" / "benchmarks" / "lidar_against_photos"  # new results go here; git ignores this folder

# From the frame of the photo meshes, which the LiDAR close-ups share, to the frame of the clean model.
OFFSET = np.array([-29.015, 20.5, 33.678])

NAMES = {
    "photo_mesh_A": "photo mesh A",
    "photo_mesh_B": "photo mesh B",
    "lidar_closeup_A": "LiDAR close-up A",
    "lidar_closeup_B": "LiDAR close-up B",
    "jfd12_track_and_car": "clean model",
}


class Mesh(NamedTuple):
    points: np.ndarray  # n x 3, mm
    triangles: np.ndarray  # m x 3, numbers of points


class Placement(NamedTuple):
    """Moves points: new = size * turn * old + shift."""

    turn: np.ndarray
    shift: np.ndarray
    size: float = 1.0

    def move(self, points):
        return self.size * points @ self.turn.T + self.shift


# ---------------------------------------------------------------- reading


def read_glb(path, without=()):
    """A GLB file as one mesh, mm. `without`: names of parts that are left out.

    Reads the plain files of this repository (one buffer, nothing compressed). It is not a general glTF reader.
    """
    data = pathlib.Path(path).read_bytes()
    (length,) = struct.unpack_from("<I", data, 12)
    tree = json.loads(data[20 : 20 + length])
    body = 20 + length + 8

    def numbers(index):
        accessor = tree["accessors"][index]
        view = tree["bufferViews"][accessor["bufferView"]]
        kind = {5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
        start = body + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(data, kind, accessor["count"] * width, start).reshape(-1, width)

    points, triangles = [], []

    def walk(index, frame):
        node = tree["nodes"][index]
        if node["name"] in without:
            return
        if "matrix" in node:
            frame = frame @ np.array(node["matrix"]).reshape(4, 4).T
        if "mesh" in node:
            for shape in tree["meshes"][node["mesh"]]["primitives"]:
                place = numbers(shape["attributes"]["POSITION"]).astype(float) @ frame[:3, :3].T + frame[:3, 3]
                triangles.append(numbers(shape["indices"]).reshape(-1, 3).astype(np.int64) + sum(map(len, points)))
                points.append(place * 1000)
        for child in node.get("children", []):
            walk(child, frame)

    for root in tree["scenes"][0]["nodes"]:
        walk(root, np.eye(4))
    return Mesh(np.concatenate(points), np.concatenate(triangles))


def load(name):
    """One model of the folder models/, only the track, without car and background, in the frame of the clean model."""
    points, triangles = read_glb(MODELS / f"{name}.glb", without=("car",))
    if name == "jfd12_track_and_car":
        return Mesh(points, triangles)
    background = json.loads((HERE / "background_triangles.json").read_text()).get(name, [])
    return Mesh(points + OFFSET, np.delete(triangles, background, axis=0))


def scan_axes(track):
    """A function that turns points back into the axes in which the scan app stored a LiDAR close-up."""
    box = json.loads((HERE / "scan_boxes.json").read_text())[track]
    turn, shift = np.array(box["turn"]), np.array(box["shift_mm"]) + OFFSET
    return lambda points: (points - shift) @ turn


def scan_limits(track):
    """Lowest and highest corner of the box that a LiDAR close-up covers, in the axes of the scan app."""
    box = json.loads((HERE / "scan_boxes.json").read_text())[track]
    return np.array(box["low_mm"]), np.array(box["high_mm"])


def scan_box(track):
    """A function that says which points lie inside the box of a LiDAR close-up, at least 8 mm off its walls."""
    to_scan = scan_axes(track)
    low, high = scan_limits(track)
    return lambda points: ((to_scan(points) > low + 8) & (to_scan(points) < high - 8)).all(1)


def read_rows(name):
    """A CSV file of the folder results/ as a list of dictionaries, all values as text."""
    with open(RESULTS / name, newline="", encoding="utf8") as file:
        return list(csv.DictReader(file))


def write_rows(name, rows):
    """Writes a list of dictionaries as a CSV file into the folder for new results."""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("written:", (OUT / name).relative_to(REPO))


# ---------------------------------------------------------------- distances


def spread_points(mesh, count, seed):
    """Random points, spread evenly over the surface of a mesh."""
    corners = mesh.points[mesh.triangles]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    dice = np.random.default_rng(seed)
    chosen = dice.choice(len(area), count, p=area / area.sum())
    weights = dice.random((count, 2))
    outside = weights.sum(1) > 1
    weights[outside] = 1 - weights[outside]
    weights = np.c_[1 - weights.sum(1), weights]
    return (corners[chosen] * weights[:, :, None]).sum(1)


class Surface:
    """Finds the nearest place on a mesh with the search tree of libigl."""

    def __init__(self, mesh):
        import igl

        self.points = np.asfortranarray(mesh.points)
        self.triangles = np.asfortranarray(mesh.triangles)
        corners = mesh.points[mesh.triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
        self.tree = igl.AABB()
        self.tree.init(self.points, self.triangles)

    def nearest(self, points):
        """Distance in mm, number of the triangle and place on the surface for every point."""
        squared, triangle, place = self.tree.squared_distance(self.points, self.triangles, np.asfortranarray(points))
        return np.sqrt(np.maximum(squared, 0)), np.asarray(triangle).ravel(), place


# ---------------------------------------------------------------- laying one model onto another

STANDARD_LIMITS = [25] * 4 + [12] * 8 + [6] * 20


def lay_on(points, surface, limits, start=None, free_size=False):
    """Turns and shifts points until they lie on a surface as well as possible (point-to-plane ICP).

    limits      one entry for each round, mm: points further off than this do not count, nearer ones count more
    start       the Placement to begin with
    free_size   also lets the size change; by default it never does
    """
    turn, shift, size = start or Placement(np.eye(3), np.zeros(3))
    for limit in limits:
        moved = size * points @ turn.T + shift
        distance, triangle, place = surface.nearest(moved)
        error = moved - place
        # very close to the surface the direction of the error is only noise, so there the normal is used
        far = (distance > 0.3)[:, None]
        direction = np.where(far, error / np.maximum(distance, 1e-9)[:, None], surface.normals[triangle])
        weight = near_counts_more(distance, limit)
        middle = (weight[:, None] * moved).sum(0) / weight.sum()
        arm = moved - middle
        columns = [np.cross(arm, direction), direction]
        if free_size:
            columns.append((arm * direction).sum(1))
        slope = np.column_stack(columns)
        matrix = (slope * weight[:, None]).T @ slope
        matrix += 1e-12 * np.trace(matrix) * np.eye(len(matrix))
        step = np.linalg.solve(matrix, -(slope * weight[:, None]).T @ (error * direction).sum(1))
        small_turn = turn_about(step[:3])
        growth = 1 + step[6] if free_size else 1.0
        turn = small_turn @ turn
        shift = growth * small_turn @ (shift - middle) + middle + step[3:6]
        size *= growth
    return Placement(turn, shift, size)


def near_counts_more(distance, limit):
    """Weight 1 at distance 0, falling smoothly to 0 at the limit (Tukey's rule)."""
    share = np.clip(np.abs(distance) / limit, 0, 1)
    return (1 - share**2) ** 2


def turn_about(vector):
    """Rotation matrix; the vector points along the axis, its length is the angle in radians."""
    angle = np.linalg.norm(vector)
    if angle < 1e-15:
        return np.eye(3)
    x, y, z = vector / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def track_b_on_a():
    """How the models of track B are moved so that photo mesh B lies on photo mesh A."""
    points = spread_points(load("photo_mesh_B"), 30_000, seed=4)
    return lay_on(points, Surface(load("photo_mesh_A")), STANDARD_LIMITS)
