"""Writes and reads GLB files (glTF 2.0, binary). NumPy only, so it works inside Blender too.

Not a script of its own, build.py, compare.py and ../replay/pack_model.py import it.
The reader understands the plain files of this repository: one buffer, nothing compressed, no pictures.
It is not a general glTF reader.
"""

import json
import pathlib
import struct
from types import SimpleNamespace

import numpy as np

MM = 0.001  # the files are in metres, the scripts work in millimetres
KINDS = {"<u4": 5125, "<f4": 5126}  # number types that glTF knows by a code
POINTS, TRIANGLES = 34962, 34963  # what a block of numbers is for


class Writer:
    """Collects nodes, meshes and materials, then saves everything as one file."""

    def __init__(self, generator):
        self.tree = {
            "asset": {"version": "2.0", "generator": generator},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "materials": [],
            "accessors": [],
            "bufferViews": [],
        }
        self.body = bytearray()

    def add(self, group, entry):
        self.tree[group].append(entry)
        return len(self.tree[group]) - 1

    def numbers(self, array, kind, use):
        """Stores an array and returns its number in the file."""
        array = np.ascontiguousarray(array, kind)
        view = self.add(
            "bufferViews", {"buffer": 0, "byteOffset": len(self.body), "byteLength": array.nbytes, "target": use}
        )
        self.body += array.tobytes()
        entry = {"bufferView": view, "componentType": KINDS[kind], "count": len(array)}
        if array.ndim == 1:
            entry["type"] = "SCALAR"
        else:
            entry |= {"type": "VEC3", "min": array.min(0).tolist(), "max": array.max(0).tolist()}
        return self.add("accessors", entry)

    def material(self, name, colour, metal, roughness):
        """One plain colour (linear light). The same name is stored only once."""
        for number, known in enumerate(self.tree["materials"]):
            if known["name"] == name:
                return number
        look = {
            "baseColorFactor": [round(float(value), 6) for value in colour] + [1.0],
            "metallicFactor": metal,
            "roughnessFactor": roughness,
        }
        return self.add("materials", {"name": name, "pbrMetallicRoughness": look})

    def mesh(self, name, points, normals, triangles, material):
        """points in mm, triangles as rows of three point numbers"""
        shape = {
            "attributes": {
                "POSITION": self.numbers(np.asarray(points) * MM, "<f4", POINTS),
                "NORMAL": self.numbers(normals, "<f4", POINTS),
            },
            "indices": self.numbers(np.ravel(triangles), "<u4", TRIANGLES),
            "material": material,
        }
        return self.add("meshes", {"name": name, "primitives": [shape]})

    def node(self, name, parent=None, mesh=None, place=None, axes=None):
        """A named place in the scene, below another one if parent is given.

        place: its origin in mm. axes: its x, y and z direction (rows)."""
        entry = {"name": name}
        if mesh is not None:
            entry["mesh"] = mesh
        if place is not None:
            matrix = np.eye(4)
            matrix[3, :3] = np.asarray(place, float) * MM
            if axes is not None:
                matrix[:3, :3] = axes
            entry["matrix"] = matrix.ravel().tolist()  # glTF stores the columns one after the other
        number = self.add("nodes", entry)
        if parent is None:
            self.tree["scenes"][0]["nodes"].append(number)
        else:
            self.tree["nodes"][parent].setdefault("children", []).append(number)
        return number

    def save(self, path):
        self.tree["buffers"] = [{"byteLength": len(self.body)}]
        head = json.dumps(self.tree, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 4)
        body = bytes(self.body) + b"\0" * (-len(self.body) % 4)
        total = 12 + 8 + len(head) + 8 + len(body)
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<I4s", len(head), b"JSON")
            + head
            + struct.pack("<I4s", len(body), b"BIN\0")
            + body
        )
        return total


def read(path):
    """All meshes of a GLB file as a list of pieces.

    Each piece has: name (its node), parent (name of the node above it), colour, look (linear colour, metal, roughness),
    points (mm, in the frame of the parent), normals, triangles, and pivot (mm): the origin of the parent if that is
    a wheel, else zero. The points of a wheel are measured from its pivot."""
    data = pathlib.Path(path).read_bytes()
    (length,) = struct.unpack_from("<I", data, 12)
    tree = json.loads(data[20 : 20 + length])
    body = 20 + length + 8

    def numbers(index):
        accessor = tree["accessors"][index]
        view = tree["bufferViews"][accessor["bufferView"]]
        kind = {code: kind for kind, code in KINDS.items()}[accessor["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
        start = body + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(data, kind, accessor["count"] * width, start).reshape(-1, width)

    pieces = []

    def walk(index, parent, pivot):
        node = tree["nodes"][index]
        for shape in tree["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            colour = tree["materials"][shape["material"]]
            look = colour["pbrMetallicRoughness"]
            pieces.append(
                SimpleNamespace(
                    name=node["name"],
                    parent=parent,
                    colour=colour["name"],
                    look=(look["baseColorFactor"][:3], look["metallicFactor"], look["roughnessFactor"]),
                    points=numbers(shape["attributes"]["POSITION"]).astype(float) / MM,
                    normals=numbers(shape["attributes"]["NORMAL"]).astype(float),
                    triangles=numbers(shape["indices"]).reshape(-1, 3).astype(np.int64),
                    pivot=pivot,
                )
            )
        if "wheel" in node["name"] and "matrix" in node:
            pivot = np.array(node["matrix"][12:15]) / MM
        for child in node.get("children", ()):
            walk(child, node["name"], pivot)

    for root in tree["scenes"][0]["nodes"]:
        walk(root, "", np.zeros(3))
    return pieces
