"""Shape of the track and the car, and the route of the car on track B, from files of this repository.

Imported by the other scripts of this folder.

Input   models/jfd12_track_and_car.glb, data/render/typical_run_B.csv

The clean model shows track A, the wax clip shows track B. The two are so alike that the model fits the picture of B
with a median error of 1.3 pixels at its edges.
"""

import csv
from pathlib import Path

import numpy as np
import trimesh

REPOSITORY = Path(__file__).resolve().parents[3]


def triangles(is_wanted, frame=None):
    """corners of the triangles in mm, three rows for each triangle, and the colour name of each triangle"""
    scene = trimesh.load(REPOSITORY / "models/jfd12_track_and_car.glb")
    back = np.eye(4) if frame is None else np.linalg.inv(scene.graph.get(frame)[0])
    corners, colours = [], []
    for node in sorted(scene.graph.nodes_geometry):
        if not is_wanted(node):
            continue
        matrix, name = scene.graph.get(node)
        mesh = scene.geometry[name]
        points = trimesh.transform_points(mesh.vertices, back @ matrix) * 1000
        corners.append(points[mesh.faces].reshape(-1, 3))
        colours += [node.split("_", 2 if node.startswith("motor") else 1)[-1]] * len(mesh.faces)
    return np.vstack(corners), colours


def track_triangles():
    return triangles(lambda node: not node.startswith("car"))


def car_triangles():
    """the car in its own frame: x to the nose, y to the roof, z sideways, origin on the road between the axles"""
    return triangles(lambda node: node.startswith("car"), frame="car")[0]


def typical_run():
    """one run of car C2 on track B: s = place along the route in mm, p = position, f = to the nose, u = to the roof"""
    with open(REPOSITORY / "data/render/typical_run_B.csv", newline="") as h:
        rows = list(csv.DictReader(h))
    get = lambda names: np.array([[float(r[n]) for n in names] for r in rows])
    return dict(
        s=get(["place_mm"])[:, 0],
        p=get(["x_mm", "y_mm", "z_mm"]),
        f=get(["forward_x", "forward_y", "forward_z"]),
        u=get(["up_x", "up_y", "up_z"]),
    )
