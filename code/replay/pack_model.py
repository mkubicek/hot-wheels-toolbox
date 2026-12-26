# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "trimesh>=4.4"]
# ///
"""Packs the 3D model for the page of the ghost replay: adds soft shadows and stores everything in as few bytes as it can.

Input   models/jfd12_track_and_car.glb, or another GLB file with the same layout, made by ../model/build.py
Output  out/replay/model.bin below the repository folder, for build_page.py --model
Run     uv run code/replay/pack_model.py [file.glb]
Time    about 20 seconds

Soft shadows: 48 rays start from every corner point, most of them steeply, a few of them flat. What they meet nearby
takes light away. The page multiplies the colour with the light that is left, so notches and inner corners look darker.

What the output file holds:
  4 bytes   length of the header
  header    JSON with four entries. table: height of the table top. colors: colour and roughness by name.
            groups: all pieces of one colour that move together, see below. ground: soft shadow of the track on the table,
            n times n values of 1 byte for a square of the given size with its corner at x, z.
  zeros     up to the next multiple of 8
  numbers   one block after the other, every block starts at a multiple of 8

A group has the names of its moving part and its colour (node, mat), the number of its points and of its triangle corners
(nv, ni) and four blocks: pos, the points, 3 numbers of 2 bytes each, a number n stands for min + n * step in mm;
nor, the normals, 3 numbers of 1 byte each, 127 stands for 1; ao, the light that is left, 1 byte, 255 is full light;
idx, the triangles, 3 point numbers of 4 bytes each. The entry of a block says where it starts, off does so for the ground.
Wheels also have centre, and r (radius) or axis and dir (which way it turns).
"""

import argparse
import json
import pathlib
import struct
import sys

import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

REPOSITORY = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPOSITORY / "code" / "model"))

import glb  # noqa: E402  (needs the line above)

TABLE = 20.5  # height of the table top, mm
SHADOW_TABLE = 20.4  # for the rays the table is slightly lower, so that the feet on it do not touch it
RAYS = 48

# how far away a thing still takes light away, mm
REACH_ON_TRACK = 130.0
REACH_ON_CAR = 22.0
REACH_ON_TABLE = 260.0

CLEAR_PLASTIC = "car_clear"  # colour name of the shell of the car

# the square of the table with a soft shadow: values along one side, length of a side and corner in mm
GROUND = {"n": 320, "size": 1500.0, "x": -690.0, "z": -640.0}


def ray_directions(count):
    """Directions round the z axis: dense near it (as strong as the light from there counts), spread by the golden angle."""
    share = (np.arange(count) + 0.5) / count
    turn = np.pi * (1 + 5**0.5) * np.arange(count)
    return np.c_[np.sqrt(share) * np.cos(turn), np.sqrt(share) * np.sin(turn), np.sqrt(1 - share)]


def open_sky(points, normals, obstacles, reach, table=False):
    """Share of the light from all sides that arrives at each point, 0 to 1."""
    helper = np.where(np.abs(normals[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]])
    side = np.cross(helper, normals)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    other_side = np.cross(normals, side)
    starts = points + normals * 0.35  # a little above the surface, so that no ray meets the triangle it starts from
    lost = np.zeros(len(points))
    for x, y, z in ray_directions(RAYS):
        rays = side * x + other_side * y + normals * z
        places, numbers, _ = obstacles.intersects_location(starts, rays, multiple_hits=False)
        distance = np.linalg.norm(places - starts[numbers], axis=1)
        dark = np.zeros(len(points))
        dark[numbers] = np.clip(1 - distance / reach, 0, 1) ** 0.7
        if table:  # the bright table takes less light away than the track does
            down = rays[:, 1] < -1e-3
            distance = np.where(down, (SHADOW_TABLE - starts[:, 1]) / np.minimum(rays[:, 1], -1e-3), 1e9)
            dark = np.maximum(dark, np.where(down, 0.55 * np.clip(1 - distance / reach, 0, 1) ** 0.7, 0))
        lost += dark
    return 1 - lost / RAYS


def one_mesh(pieces):
    """Joins pieces to one mesh that rays can be shot at."""
    first = np.cumsum([0] + [len(piece.points) for piece in pieces])
    points = np.vstack([piece.points for piece in pieces])
    triangles = np.vstack([piece.triangles + start for piece, start in zip(pieces, first)])
    return RayMeshIntersector(trimesh.Trimesh(points, triangles, process=False))


def web_colour(linear):
    """Linear colour values, 0 to 1, as text such as #fb4a14."""
    linear = np.asarray(linear)
    values = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{round(value * 255):02x}" for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "model", nargs="?", type=pathlib.Path, default=REPOSITORY / "models" / "jfd12_track_and_car.glb"
    )
    parser.add_argument("--out", type=pathlib.Path, default=REPOSITORY / "out" / "replay" / "model.bin")
    options = parser.parse_args()
    if not options.model.exists():
        sys.exit(f"There is no file {options.model}")

    pieces = glb.read(options.model)
    for piece in pieces:
        piece.points = piece.points + piece.pivot  # the points of a wheel are measured from its centre
        piece.on_car = piece.parent.startswith("car")

    # the car has its own frame and drives, so it gets only its own shadows; its clear shell takes no light away
    around_track = one_mesh([piece for piece in pieces if not piece.on_car])
    around_car = one_mesh([piece for piece in pieces if piece.on_car and piece.colour != CLEAR_PLASTIC])
    for piece in pieces:
        if piece.on_car:
            piece.light = open_sky(piece.points, piece.normals, around_car, REACH_ON_CAR)
        else:
            piece.light = open_sky(piece.points, piece.normals, around_track, REACH_ON_TRACK, table=True)

    numbers = bytearray()

    def store(array):
        numbers.extend(b"\0" * (-len(numbers) % 8))
        start = len(numbers)
        numbers.extend(array.tobytes())
        return start

    groups = []
    for piece in pieces:
        low = piece.points.min(0)
        step = float((piece.points.max(0) - low).max() / 65535)
        light = np.clip(0.22 + 0.78 * piece.light**0.9, 0, 1)  # never quite black
        group = {
            "node": "static" if piece.parent == "track" else piece.parent,
            "mat": piece.colour,
            "nv": len(piece.points),
            "ni": piece.triangles.size,
            "min": low.tolist(),
            "step": step,
            "pos": store(np.round((piece.points - low) / step).astype("<u2")),
            "nor": store(np.round(np.clip(piece.normals, -1, 1) * 127).astype("i1")),
            "ao": store(np.round(255 * light).astype("u1")),
            "idx": store(piece.triangles.astype("<u4")),
        }
        if "wheel" in piece.parent:
            wheel = np.vstack([other.points for other in pieces if other.parent == piece.parent])
            group["centre"] = piece.pivot.tolist()
            if piece.on_car:
                group["r"] = float((wheel.max(0) - wheel.min(0))[:2].max() / 2)
            else:
                group |= {"axis": [0, 1, 0], "dir": 1 if piece.parent.endswith("L") else -1}
        groups.append(group)

    middles = (np.arange(GROUND["n"]) + 0.5) / GROUND["n"] * GROUND["size"]
    places = np.array([[GROUND["x"] + x, SHADOW_TABLE, GROUND["z"] + z] for z in middles for x in middles])
    light = open_sky(places, np.tile([0, 1.0, 0], (len(places), 1)), around_track, REACH_ON_TABLE)
    header = {
        "table": TABLE,
        "groups": groups,
        "colors": {piece.colour: {"c": web_colour(piece.look[0]), "r": piece.look[2]} for piece in pieces},
        "ground": GROUND | {"off": store(np.round(255 * np.clip(light, 0, 1)).astype("u1"))},
    }

    text = json.dumps(header).encode()
    data = struct.pack("<I", len(text)) + text
    data += b"\0" * (-len(data) % 8) + bytes(numbers)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_bytes(data)
    triangles = sum(len(piece.triangles) for piece in pieces)
    print(f"{options.out}: {triangles:,} triangles, {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
