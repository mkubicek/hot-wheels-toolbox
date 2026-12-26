"""Builds the clean 3D model of track A and the car from the part scripts and writes it as one GLB file.

Input   parts/*.py (the shapes) and data/*.json (measured numbers)
Output  out/model/jfd12_track_and_car.glb below the repository folder: metres, y up, plain colours, no pictures
        (with --pieces: out/model/pieces.glb)
Run     blender -b --factory-startup -P code/model/build.py
        blender -b --factory-startup -P code/model/build.py -- --help
Time    about 15 seconds, no graphics chip needed. Tested with Blender 5.0.1.

The file has the same layout as models/jfd12_track_and_car.glb: a node "track" with one mesh for every colour and the
two rollers of the motor as nodes of their own, and a node "car" with its four wheels. With --pieces every piece of the
model keeps its own node and its name instead. compare.py needs that.
"""

import argparse
import importlib
import pathlib
import re
import sys
import time
from types import SimpleNamespace

import bpy
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "parts"))

import glb  # noqa: E402  (needs the line above)
import shapes  # noqa: E402

PARTS = ("bends", "loop", "base", "motor", "frame", "car")
OUT = HERE.parent.parent / "out" / "model"

# The car stands on the launch ramp, as at the start of the ghost replay: place (mm), nose, roof.
CAR_PLACE = (44.13, 34.6, 199.9)
CAR_FORWARD = (-0.5746, 0.002, -0.8185)
CAR_UP = (0.0011, 1.0, 0.0016)


def read_options():
    parser = argparse.ArgumentParser(prog="build.py", description=__doc__.split("\n")[0])
    parser.add_argument("--parts", default=",".join(PARTS), help="only some parts, for example bends,car")
    parser.add_argument("--out", type=pathlib.Path, help="the GLB file to write")
    parser.add_argument("--pieces", action="store_true", help="keep every piece of the model as its own node")
    parser.add_argument("--car-at-origin", action="store_true", help="do not put the car on the launch ramp")
    options = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    options.out = options.out or OUT / ("pieces.glb" if options.pieces else "jfd12_track_and_car.glb")
    return options


def triangles_of(obj):
    """The triangles of one object, split by colour: (colour, corners, normals), three rows for every triangle."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    matrix = np.array(obj.matrix_world)

    def numbers(collection, attribute, kind, count):
        values = np.empty(count, kind)
        collection.foreach_get(attribute, values)
        return values

    places = numbers(mesh.vertices, "co", float, len(mesh.vertices) * 3).reshape(-1, 3)
    places = shapes.from_blender(places @ matrix[:3, :3].T + matrix[:3, 3])
    normals = numbers(mesh.corner_normals, "vector", np.float32, len(mesh.loops) * 3).reshape(-1, 3)
    normals = normals @ matrix[:3, :3].T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    normals = np.c_[normals[:, 0], normals[:, 2], -normals[:, 1]]
    point_of_corner = numbers(mesh.loops, "vertex_index", np.int32, len(mesh.loops))
    corners = numbers(mesh.loop_triangles, "loops", np.int32, len(mesh.loop_triangles) * 3).reshape(-1, 3)
    colours = numbers(mesh.loop_triangles, "material_index", np.int32, len(mesh.loop_triangles))
    for index in np.unique(colours):
        chosen = corners[colours == index].ravel()
        name = mesh.materials[int(index)].name.split(".")[0]
        yield name, places[point_of_corner[chosen]].astype(np.float32), normals[chosen].astype(np.float32)


def build_part(name):
    """Runs one part script in an empty scene and returns its pieces."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    begin = time.time()
    importlib.import_module(name).build()
    pieces = [
        SimpleNamespace(part=name, name=obj.name, colour=colour, points=points, normals=normals)
        for obj in list(bpy.data.objects)
        if obj.type == "MESH" and len(obj.data.polygons)
        for colour, points, normals in triangles_of(obj)
    ]
    looks = {piece.colour: look_of(piece.colour) for piece in pieces}
    count = sum(len(piece.points) for piece in pieces) // 3
    print(f"{name:6} {len(pieces):3} pieces {count:6} triangles {time.time() - begin:5.1f} s", flush=True)
    return pieces, looks


def look_of(colour):
    values = shapes.shader(bpy.data.materials[colour]).inputs
    metal = round(values["Metallic"].default_value, 2)
    return shapes.linear(shapes.COLOURS[colour]), metal, round(values["Roughness"].default_value, 2)


def weld(pieces):
    """Melts equal corner points: closer than about 0.02 mm and nearly the same direction. Drops empty triangles."""
    points = np.vstack([piece.points for piece in pieces]).astype(float)
    normals = np.vstack([piece.normals for piece in pieces]).astype(float)
    steps = np.c_[np.round(points / 0.02).astype(np.int64), np.round(normals * 100).astype(np.int64)]
    _, first, number = np.unique(steps, axis=0, return_index=True, return_inverse=True)
    triangles = number.ravel().reshape(-1, 3)
    a, b, c = triangles.T
    return points[first], normals[first], triangles[(a != b) & (b != c) & (a != c)]


def turning_node(name):
    """Name of the node that turns, if the piece belongs to a wheel or a roller, else None."""
    found = re.match(r"car_wheel(FL|FR|RL|RR)|motor_wheel(L|R)", name)
    return found.group(0) if found else None


def write(pieces, looks, options):
    """Sorts the pieces into nodes and saves the file. Returns the number of triangles."""
    groups = {}  # (node that turns or None, track or car, name of the mesh, colour) -> pieces
    for piece in pieces:
        turning, root = turning_node(piece.name), "car" if piece.part == "car" else "track"
        colour = piece.colour.removeprefix("car_") if root == "car" else piece.colour
        name = f"{piece.name}_{colour}" if options.pieces and not turning else f"{turning or root}_{colour}"
        groups.setdefault((turning, root, name, piece.colour), []).append(piece)
    meshes = {key: weld(members) for key, members in groups.items()}

    writer = glb.Writer("hot-wheels-toolbox code/model/build.py")
    nodes = {"track": writer.node("track")}
    if options.car_at_origin:
        nodes["car"] = writer.node("car")
    else:
        forward = shapes.unit(CAR_FORWARD)
        up = np.array(CAR_UP) - forward * (np.array(CAR_UP) @ forward)
        up /= np.linalg.norm(up)
        nodes["car"] = writer.node("car", place=CAR_PLACE, axes=[forward, up, np.cross(forward, up)])
    pivots = {}
    for (turning, root, name, colour), (points, normals, triangles) in meshes.items():
        parent, pivot = nodes[root], 0.0
        if turning:
            if turning not in nodes:  # the pivot is the middle of all colours of a wheel
                whole = np.vstack([mesh[0] for key, mesh in meshes.items() if key[0] == turning])
                pivots[turning] = (whole.min(0) + whole.max(0)) / 2
                nodes[turning] = writer.node(turning, parent, place=pivots[turning])
            parent, pivot = nodes[turning], pivots[turning]
        material = writer.material(colour, *looks[colour])
        writer.node(name, parent, writer.mesh(name, points - pivot, unit_or_up(normals), triangles, material))
    size = writer.save(options.out)
    count = sum(len(triangles) for _, _, triangles in meshes.values())
    print(f"{options.out}: {len(pieces)} pieces, {count} triangles, {size / 1e6:.1f} MB", flush=True)


def unit_or_up(normals):
    """length 1; the few points without a direction point upwards"""
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(length > 0.5, normals / np.maximum(length, 0.5), [0.0, 1.0, 0.0])


def main():
    options = read_options()
    pieces, looks = [], {}
    for name in options.parts.split(","):
        new, colours = build_part(name)
        pieces += new
        looks |= colours
    write(pieces, looks, options)


if __name__ == "__main__":
    main()
