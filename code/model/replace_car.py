"""Puts a newly built car into the finished model. The track stays as it is, byte for byte.

Input   a car file, built by  blender -b --factory-startup -P code/model/build.py -- --parts car --car-at-origin
        --out out/model/car.glb  and the finished model models/jfd12_track_and_car.glb
Output  out/model/jfd12_track_and_car.glb below the repository folder
Run     uv run code/model/replace_car.py out/model/car.glb
Time    less than a second. Needs only Python, no packages.

Some input files of the track were lost, so a new build of the whole model differs a little from the finished one
(see README.md). To change only the car, use this script. The newly built car stands at the same place.
"""

import argparse
import json
import pathlib
import struct

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
FINISHED = REPO / "models" / "jfd12_track_and_car.glb"
OUT = REPO / "out" / "model" / "jfd12_track_and_car.glb"


def read(path):
    """the two parts of a GLB file: the description and the numbers"""
    data = path.read_bytes()
    (length,) = struct.unpack_from("<I", data, 12)
    return json.loads(data[20 : 20 + length]), data[20 + length + 8 :]


def write(path, tree, body):
    tree["buffers"] = [{"byteLength": len(body)}]
    head = json.dumps(tree, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    body += b"\0" * (-len(body) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 12 + 8 + len(head) + 8 + len(body)
    start = struct.pack("<4sIII4s", b"glTF", 2, total, len(head), b"JSON")
    path.write_bytes(start + head + struct.pack("<I4s", len(body), b"BIN\0") + body)


def number_of(tree, name):
    """number of the node with this name that hangs on nothing"""
    return next(root for root in tree["scenes"][0]["nodes"] if tree["nodes"][root]["name"] == name)


class Copy:
    """Collects nodes of several files in a new one, with everything they need."""

    def __init__(self, start):
        self.tree = {key: value for key, value in start.items() if key in ("asset", "scene")}
        self.tree |= {key: [] for key in ("nodes", "meshes", "materials", "accessors", "bufferViews")}
        self.tree["scenes"] = [{"nodes": []}]
        self.body = bytearray()

    def add(self, group, entry):
        self.tree[group].append(entry)
        return len(self.tree[group]) - 1

    def numbers(self, tree, body, index):
        entry = dict(tree["accessors"][index])
        view = dict(tree["bufferViews"][entry["bufferView"]])
        start = view.get("byteOffset", 0)
        view["byteOffset"] = len(self.body)
        self.body += body[start : start + view["byteLength"]]
        self.body += b"\0" * (-len(self.body) % 4)
        entry["bufferView"] = self.add("bufferViews", view)
        return self.add("accessors", entry)

    def material(self, entry):
        """the same name is stored only once and must mean the same look"""
        for number, known in enumerate(self.tree["materials"]):
            if known["name"] == entry["name"]:
                if known != entry:
                    raise SystemExit(f"colour {entry['name']} looks different in both files")
                return number
        return self.add("materials", entry)

    def mesh(self, tree, body, index):
        entry = dict(tree["meshes"][index], primitives=[])
        for shape in tree["meshes"][index]["primitives"]:
            shape = dict(shape, material=self.material(tree["materials"][shape["material"]]))
            shape["attributes"] = {key: self.numbers(tree, body, i) for key, i in shape["attributes"].items()}
            shape["indices"] = self.numbers(tree, body, shape["indices"])
            entry["primitives"].append(shape)
        return self.add("meshes", entry)

    def node(self, tree, body, index, matrix=None):
        """a node with everything that hangs on it; matrix: another place for it"""
        entry = {key: value for key, value in tree["nodes"][index].items() if key != "children"}
        if matrix:
            entry["matrix"] = matrix
        if "mesh" in entry:
            entry["mesh"] = self.mesh(tree, body, entry["mesh"])
        number = self.add("nodes", entry)
        children = [self.node(tree, body, child) for child in tree["nodes"][index].get("children", ())]
        if children:
            entry["children"] = children
        return number


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("car", type=pathlib.Path, help="GLB file with the newly built car")
    parser.add_argument("--finished", type=pathlib.Path, default=FINISHED, help="GLB file whose track is kept")
    parser.add_argument("--out", type=pathlib.Path, default=OUT, help="the GLB file to write")
    options = parser.parse_args()
    old_tree, old_body = read(options.finished)
    new_tree, new_body = read(options.car)
    place = old_tree["nodes"][number_of(old_tree, "car")].get("matrix")
    copy = Copy(old_tree)
    for root in old_tree["scenes"][0]["nodes"]:
        if old_tree["nodes"][root]["name"] == "car":
            number = copy.node(new_tree, new_body, number_of(new_tree, "car"), place)
        else:
            number = copy.node(old_tree, old_body, root)
        copy.tree["scenes"][0]["nodes"].append(number)
    write(options.out, copy.tree, bytes(copy.body))
    print(f"{options.out}: {options.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
