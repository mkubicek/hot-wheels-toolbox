"""Reads what the pictures are made of: 3D models, typical runs, tables. NumPy only, so it works inside Blender too.

Not a script of its own, the other scripts in this folder import it.

All places are millimetres in the frame of the clean 3D model: y points up, the table top lies at y = 20.5.
"""

import csv
import json
import os
import pathlib
import struct
import sys
from types import SimpleNamespace

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
DATA = REPO / "data"
MODELS = REPO / "models"
OUT = REPO / "out" / "render"  # pictures and films go here if no other folder is given; git ignores this folder

ROWS_PER_SECOND = 480  # time steps in typical_run_A.csv, typical_run_B.csv and launches_at_jump_3.npz
WHEEL_RADIUS = 6.26  # of the car in the clean model, mm

# Jump 3 of track A: edge of the green ramp, driving direction and the direction to the right, seen from above.
EDGE_3 = np.array([-103.99, 264.73, -71.71])
FORWARD_3 = np.array([-3.0, 0.0, 2.0]) / np.sqrt(13)
RIGHT_3 = np.array([-2.0, 0.0, -3.0]) / np.sqrt(13)

# Colours of the heat ribbon from "nothing lost" to "most lost", as linear light.
HEAT_COLOURS = np.array(
    [[0.05, 0.004, 0.06], [0.30, 0.010, 0.26], [0.80, 0.05, 0.46], [1.0, 0.30, 0.68], [1.0, 0.86, 0.95]]
)


# ---------------------------------------------------------------- models


def read_glb(path):
    """Pieces of a GLB file, one for every colour of every part.

    Each piece has: part, colour, look (linear colour, metal, roughness), points (mm), normals, triangles, pivot (mm).
    The points of a wheel are measured from its pivot, the middle of the wheel. All other pivots are zero.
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

    pieces = []

    def walk(index, part, pivot):
        node = tree["nodes"][index]
        if "mesh" in node:
            for shape in tree["meshes"][node["mesh"]]["primitives"]:
                material = tree["materials"][shape["material"]]
                look = material["pbrMetallicRoughness"]
                pieces.append(
                    SimpleNamespace(
                        part=part,
                        colour=material["name"],
                        look=(look["baseColorFactor"][:3], look["metallicFactor"], look["roughnessFactor"]),
                        points=numbers(shape["attributes"]["POSITION"]).astype(float) * 1000,
                        normals=numbers(shape["attributes"]["NORMAL"]).astype(float),
                        triangles=numbers(shape["indices"]).reshape(-1, 3).astype(np.int32),
                        pivot=pivot,
                    )
                )
        if "wheel" in node["name"] and "matrix" in node:
            pivot = np.array(node["matrix"][12:15]) * 1000
        for child in node.get("children", []):
            walk(child, node["name"], pivot)

    for root in tree["scenes"][0]["nodes"]:
        walk(root, tree["nodes"][root]["name"], np.zeros(3))
    return pieces


def clean_model():
    """The pieces of the clean model. Parts: track, motor_wheelL/R, car, car_wheelFL/FR/RL/RR."""
    return read_glb(MODELS / "jfd12_track_and_car.glb")


# ---------------------------------------------------------------- tables


def read_rows(name):
    """A CSV file of the data folder as a list of dictionaries, all values as text."""
    with open(DATA / name, newline="", encoding="utf8") as file:
        return list(csv.DictReader(file))


def read_numbers(name):
    """A CSV file of the data folder that holds only numbers, as an array without the header line."""
    return np.loadtxt(DATA / name, delimiter=",", skiprows=1)


def typical_run(track):
    """The typical run of car C2 on track A or B: way on the route, position, forward, up, speed. 480 rows per second."""
    table = read_numbers(f"render/typical_run_{track}.csv")
    return SimpleNamespace(
        way=table[:, 1], position=table[:, 2:5], forward=table[:, 5:8], up=table[:, 8:11], speed=table[:, 11]
    )


def moment(run, seconds):
    """The state of a typical run at one moment, on a straight line between the two nearest rows."""
    last = len(run.way) - 1
    row = min(max(seconds * ROWS_PER_SECOND, 0), last)
    before = int(row)
    after = min(before + 1, last)
    share = row - before
    return SimpleNamespace(**{key: v[before] * (1 - share) + v[after] * share for key, v in vars(run).items()})


def speed_loss():
    """Where the typical run on A loses speed: for each part of the route its places, directions and the loss.

    Loss: m/s per 10 cm of road, the effect of height taken out; NaN where it is not known.
    """
    parts = {}
    for row in read_rows("render/speed_loss_A.csv"):
        parts.setdefault(row["part"], []).append([float(v or "nan") for v in list(row.values())[1:]])
    result = {}
    for part, rows in parts.items():
        table = np.array(rows)
        result[part] = SimpleNamespace(
            place=table[:, 0], position=table[:, 1:4], side=table[:, 4:7], up=table[:, 7:10], loss=table[:, 10]
        )
    return result


def simulated_jumps():
    """The 1,000 simulated jumps, see code/simulate/load_jumps.py, which knows the format of the file."""
    folder = str(REPO / "code" / "simulate")
    if folder not in sys.path:
        sys.path.append(folder)
    from load_jumps import load_jumps

    return load_jumps(DATA / "simulated_1000_jumps.npz")


def private_file(stem, what):
    """A recording or raw measurement that is not in this repository. Ends the script with one sentence if missing."""
    folder = os.environ.get("JFD12_PRIVATE")
    found = sorted(pathlib.Path(folder).glob(stem + ".*")) if folder else []
    if not found:
        sys.exit(f"Needs private data ({what}): set JFD12_PRIVATE to a folder that holds a file named {stem}.*")
    return found[0]


# ---------------------------------------------------------------- small helpers


def smooth_step(x):
    """0 below 0, 1 above 1, a soft S curve in between."""
    x = np.clip(x, 0, 1)
    return x**2 * (3 - 2 * x)


def heat_share(loss):
    """Loss of speed -> 0 to 1 on the colour scale. The root lifts the small losses, else only jump 3 would show."""
    return np.clip(loss / 1.75, 0, 1) ** 0.55


def heat_colour(share):
    """0 to 1 -> linear colour of the heat ribbon."""
    steps = np.linspace(0, 1, len(HEAT_COLOURS))
    return np.stack([np.interp(np.clip(share, 0, 1), steps, HEAT_COLOURS[:, c]) for c in range(3)], -1)


def picture_numbers(text, count):
    """'all', '0-239' or '0,60,120' -> list of picture numbers"""
    if text == "all":
        return list(range(count))
    numbers = []
    for piece in text.split(","):
        first, _, last = piece.partition("-")
        numbers += range(int(first), int(last or first) + 1)
    return numbers
