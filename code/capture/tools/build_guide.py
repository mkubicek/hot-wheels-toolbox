# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "scipy==1.18.1",
#     "trimesh==5.2.6",
#     "embreex==4.4.0.post1",
#     "fast-simplification==0.2.0",
# ]
# ///
"""Builds the guide folder for the capture app: the wanted views, what each of them shows, and a light 3D model.

input:   an object file (.json) that names a 3D model of the object. objects/jfd12.json is the track. For another
         object tools/make_map.py writes one.
output:  a guide folder with plan.json, shape.npz, mesh.bin and, if the object file names a map, points.npz
run:     uv run tools/build_guide.py objects/jfd12.json --out ~/my-capture/guide
time:    20 to 40 s

All lengths are millimetres, y points up. What an object file can say (only "model" is needed):

    name                  what the page calls the object, e.g. "track"
    model                 .npz from make_map.py, or a .glb, .obj or .ply file
    millimetres_per_unit  size of one unit in the model file (.glb files are in metres: 1000)
    move                  added to all points of the model after that
    table                 height of the table
    colours_from          another model of the same object, in metres and already in place, that has the colours
    map                   .npz from make_map.py: what can be recognised on the object. Without it, no live position.
    middle, distance      what the wide photos aim at, and from how far away
    rounds                circles of wide photos: name, hint, height_angle in degrees, views, shift (0.5 = half a step)
    places                spots that need photos from close by, from all sides: name, hint, at, distance, views
    close_ups             name, hint, distance, at_most: views the program picks itself, where the rest shows too little.
                          important = {at, size}: an ellipsoid whose surface counts three times
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import Surface, look_at, on_sphere  # noqa: E402

DIRECTIONS = trimesh.creation.icosphere(3).vertices.astype(np.float32)  # 642 unit vectors, evenly spread
PARTS = 4200  # points on the surface. The page has room for 8192.
PHOTO = (3024, 4032)  # an upright 12 megapixel photo
FREE = 65535  # nothing in the way
PLAIN_COLOUR = [80, 165, 235]  # for models without any colour

ROUNDS = [
    {"name": "Low round", "hint": "Phone just above the table", "height_angle": 6, "views": 20, "shift": 0},
    {"name": "Middle round", "hint": "Phone higher, tilted down", "height_angle": 31, "views": 20, "shift": 0.5},
    {"name": "High round", "hint": "Phone high up, looking steeply down", "height_angle": 58, "views": 12, "shift": 0},
]
CLOSE_UPS = {"name": "Close-ups", "hint": "About 30 cm away", "distance": 320, "at_most": 24}


# ---------- the object ----------


def srgb(linear):
    """Colours in .glb files are linear, 0 to 255. Screens want them brighter in the dark part."""
    part = np.asarray(linear, float) / 255
    return 255 * np.where(part <= 0.0031308, 12.92 * part, 1.055 * part ** (1 / 2.4) - 0.055)


def colours_of(file, vertices):
    """For each vertex the colour of the closest point of another model. Metres in the file, millimetres here."""
    points, colours = [], []
    scene = trimesh.load(file)
    for node in scene.graph.nodes_geometry:
        place, name = scene.graph[node]
        part = scene.geometry[name]
        points.append(trimesh.transform_points(part.vertices, place) * 1000)
        colours.append(np.tile(srgb(part.visual.material.baseColorFactor[:3]), (len(part.vertices), 1)))
    nearest = cKDTree(np.concatenate(points)).query(vertices)[1]
    return np.concatenate(colours)[nearest]


def load_object(file):
    """Reads the object file and its model. Returns the settings with all gaps filled, the mesh and its colours."""
    settings = json.loads(file.read_text())
    model = file.parent / settings["model"]
    if model.suffix == ".npz":
        stored = np.load(model)
        vertices, faces, colours = stored["vertices"], stored["faces"], stored["colours"]
    else:
        loaded = trimesh.load(model, force="mesh", process=False)
        vertices = np.asarray(loaded.vertices) * settings.get("millimetres_per_unit", 1)
        vertices = vertices + settings.get("move", [0, 0, 0])
        faces = loaded.faces
        colours = np.tile(PLAIN_COLOUR, (len(vertices), 1))
    if "colours_from" in settings:
        colours = colours_of(file.parent / settings["colours_from"], vertices)
    colours = np.round(colours).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices, faces, vertex_colors=colours, process=False)

    low, high = mesh.bounds
    radius = np.linalg.norm(high - low) / 2
    settings.setdefault("name", "object")
    settings.setdefault("table", float(low[1]))
    settings.setdefault("middle", [round(float(v), 1) for v in (low + high) / 2])
    settings.setdefault("distance", int(np.clip(round(2 * radius, -1), 250, 1500)))
    settings.setdefault("rounds", ROUNDS)
    settings.setdefault("places", [])
    settings.setdefault("close_ups", CLOSE_UPS if settings["distance"] >= 450 else None)
    return settings, mesh, colours


# ---------- what can be seen from where ----------


def distance_to_obstacles(mesh, table, parts, normals, offset=2.5):
    """For each part and direction: how far one can look, 65535 = free, 0 = seen too slanted to be of use."""
    corners = [[-3000, table, -3000], [3000, table, -3000], [3000, table, 3000], [-3000, table, 3000]]
    floor = trimesh.Trimesh(np.array(corners), [[0, 2, 1], [0, 3, 2]], process=False)
    rays = RayMeshIntersector(trimesh.util.concatenate([mesh, floor]))

    part, direction = np.where(normals @ DIRECTIONS.T > 0.3)
    start = parts[part] + offset * normals[part]  # just above the surface, so that a part does not hide itself
    hit, ray, _ = rays.intersects_location(start, DIRECTIONS[direction], multiple_hits=False)
    distance = np.full(len(part), float(FREE))
    distance[ray] = np.linalg.norm(hit - start[ray], axis=1)

    free = np.zeros((len(parts), len(DIRECTIONS)), np.uint16)
    free[part, direction] = np.minimum(distance, FREE).astype(np.uint16)
    return free


class Planner:
    """Chooses the views that together show the whole surface."""

    def __init__(self, settings, surface, chance):
        self.settings = settings
        self.chance = chance
        self.surface = surface
        self.table = settings["table"]
        self.tree = cKDTree(surface.parts)
        self.middle = np.array(settings["middle"], float)
        self.groups = []
        self.views = []

    def shows(self, view):
        return self.surface.shows(look_at(view["eye"], view["at"]), PHOTO)

    def has_room(self, eye):
        """Is there space for a phone: 9 cm above the table and 17 cm from the object?"""
        return eye[1] >= self.table + 90 and self.tree.query(eye)[0] >= 170

    def clear(self, eye, at):
        """Does the phone fit there, and does it see at least 45 % of what faces it around the point it aims at?"""
        if not self.has_room(eye):
            return False
        close = np.linalg.norm(self.surface.parts - at, axis=1) < 110
        parts, normals = self.surface.parts[close], self.surface.normals[close]
        nearby = Surface(parts, normals, self.surface.free[close], DIRECTIONS, self.settings["distance"])
        seen, _ = nearby.shows(look_at(eye, at), PHOTO)
        facing = ((eye - parts) * normals).sum(1) > 0
        return len(seen) > 0.45 * max(facing.sum(), 1)

    def add_group(self, group):
        self.groups.append({"name": group["name"], "hint": group["hint"]})
        return len(self.groups) - 1

    def add_rounds(self):
        for round_ in self.settings["rounds"]:
            group = self.add_group(round_)
            for i in range(round_["views"]):
                turn = (i + round_["shift"]) * 360 / round_["views"]
                eye = on_sphere(self.middle, self.settings["distance"], turn, round_["height_angle"])
                self.views.append({"g": group, "wide": True, "at": self.middle, "eye": eye})

    def add_places(self):
        """Photos all round some places, each from the lowest height with a free line of sight."""
        for place in self.settings["places"]:
            group = self.add_group(place)
            at = np.array(place["at"], float)
            for i in range(place["views"]):
                for height in (38, 52, 66, 78):
                    eye = on_sphere(at, place["distance"], i * 360 / place["views"], height)
                    if self.clear(eye, at):
                        self.views.append({"g": group, "wide": False, "at": at, "eye": eye})
                        break

    def add_close_ups(self):
        """Picks, one after the other, the close view that shows the most of what the others show too little."""
        parts = self.surface.parts
        got = np.zeros((len(parts), len(DIRECTIONS)), bool)
        for view in self.views:
            part, direction = self.shows(view)
            got[part, direction] = True

        close_ups = self.settings["close_ups"] or {"distance": 320, "at_most": 0}
        important = np.zeros(len(parts), bool)
        if "important" in close_ups:
            from_middle = (parts - close_ups["important"]["at"]) / close_ups["important"]["size"]
            important = np.linalg.norm(from_middle, axis=1) < 1
        weight = np.where(important, 3.0, 1.0)

        # 2500 random views to choose from
        choice = []
        for at in parts[self.chance.permutation(len(parts))[:700]].astype(float):
            for turn in range(0, 360, 30):
                for height in (12, 35, 60):
                    eye = on_sphere(at, close_ups["distance"], turn + height, height)
                    if self.has_room(eye):
                        choice.append({"wide": False, "at": at, "eye": eye})
        choice = [choice[i] for i in self.chance.permutation(len(choice))[:2500]]
        shown = [self.shows(view) for view in choice]

        # Each part should be seen from 5 directions, or from 80 % of those from which it can be seen at all.
        possible = got.copy()
        for part, direction in shown:
            possible[part, direction] = True
        possible = possible.sum(1)
        wanted = np.clip(np.minimum(5, 0.8 * possible), 1, 5)

        chosen = []
        for _ in range(close_ups["at_most"]):
            lack = np.maximum(0, wanted + important * 3 - got.sum(1))
            gain = [
                float((weight[part] * np.minimum(lack[part], 1) * ~got[part, direction]).sum())
                for part, direction in shown
            ]
            best = int(np.argmax(gain))
            if gain[best] < 14:
                break
            chosen.append(choice[best])
            part, direction = shown[best]
            got[part, direction] = True

        if chosen:
            group = self.add_group(close_ups)
            self.views += [{"g": group, **view} for view in walking_order(chosen)]
        self.hidden = possible == 0
        self.wanted = np.where(self.hidden, 1, wanted).astype(np.float32)
        finished = 100 * (got.sum(1) >= wanted).mean()
        counts = [sum(view["g"] == g for view in self.views) for g in range(len(self.groups))]
        print(f"views per round: {counts}")
        print(
            f"surface finished by the plan: {finished:.1f} %, hidden from every side: {100 * self.hidden.mean():.1f} %"
        )


def walking_order(views):
    """Starts with the first view and always goes on to the closest one."""
    order, left = [views[0]], views[1:]
    while left:
        distances = [np.linalg.norm(view["eye"] - order[-1]["eye"]) for view in left]
        order.append(left.pop(int(np.argmin(distances))))
    return order


# ---------- the files ----------


def merge_sightings(stored):
    """Makes the map smaller: descriptions of a point from similar directions (within about 25 degrees) become one."""
    points, point_of, descriptions = stored["points"], stored["point_of"], stored["descriptions"]
    direction = stored["cameras"][stored["photo_of"]] - points[point_of]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    order = np.argsort(point_of, kind="stable")
    point_of, descriptions, direction = point_of[order], descriptions[order].astype(np.float32), direction[order]

    new_point, new_description, new_direction = [], [], []
    cuts = np.flatnonzero(np.diff(point_of)) + 1
    for start, end in zip(np.r_[0, cuts], np.r_[cuts, len(point_of)]):
        left = np.arange(start, end)
        while len(left):
            similar = (direction[left] @ direction[left[0]]) > 0.9
            group = left[similar]
            mean, seen_from = descriptions[group].mean(0), direction[group].sum(0)
            new_point.append(point_of[start])
            new_description.append(mean / np.linalg.norm(mean) * 255)
            new_direction.append(seen_from / np.linalg.norm(seen_from))
            left = left[~similar]
    used, new_number = np.unique(new_point, return_inverse=True)
    return {
        "points": points[used],
        "point_of": new_number.astype(np.int32),
        "descriptions": np.round(new_description).astype(np.uint8),
        "seen_from": np.array(new_direction, np.float32),
    }


def phone_model(settings, mesh, colours, surface):
    """The model for the web page in one binary block: at most 30,000 triangles, 16-bit positions.

    4 bytes length of the header, header as JSON, then for each vertex: position (3 x uint16), normal (3 x int8),
    colour (4 x uint8, the last one is not used), number of the closest part (uint16); then the triangles (uint32).
    Every block is filled up to a multiple of 4 bytes.
    """
    vertices, faces = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces)
    vertices, faces = fast_simplification.simplify(vertices, faces, target_count=min(30000, len(faces) - 1))
    light = trimesh.Trimesh(vertices, faces, process=True)
    original = cKDTree(mesh.vertices).query(light.vertices)[1]
    colour = np.c_[colours[original][:, :3], np.zeros(len(original))]

    # The part of a vertex must face the same way, else a thin wall would show the colour of its other side.
    distance, nearest = cKDTree(surface.parts).query(light.vertices, k=6)
    facing = (surface.normals[nearest] * light.vertex_normals[:, None]).sum(2)
    part = nearest[np.arange(len(nearest)), np.argmin(distance + 25 * (facing < 0.2), axis=1)]

    low, high = light.vertices.min(0), light.vertices.max(0)
    scale = float((high - low).max()) / 65000
    header = {
        "nv": len(light.vertices),
        "nf": len(light.faces),
        "lo": [float(v) for v in low],
        "scale": scale,
        "table": settings["table"],
        "parts": len(surface.parts),
        "mid": [float(v) for v in settings["middle"]],
    }

    def padded(block, filler=b"\0"):
        return block + filler * (-len(block) % 4)

    head = padded(json.dumps(header).encode(), b" ")
    blocks = [
        struct.pack("<I", len(head)),
        head,
        padded(np.round((light.vertices - low) / scale).astype("<u2").tobytes()),
        padded(np.round(light.vertex_normals * 127).astype("i1").tobytes()),
        padded(colour.astype("u1").tobytes()),
        padded(part.astype("<u2").tobytes()),
        light.faces.astype("<u4").tobytes(),
    ]
    model = b"".join(blocks)
    print(f"model for the phone: {len(light.faces)} triangles, {len(model) / 1024:.0f} KB")
    return model


def numbers(vector):
    return [round(float(v), 1) for v in vector]


def main():
    options = argparse.ArgumentParser(description="Build the guide folder for the capture app.")
    options.add_argument("object", type=Path, help="object file (.json)")
    options.add_argument("--out", type=Path, required=True, help="guide folder")
    args = options.parse_args()

    settings, mesh, colours = load_object(args.object)
    chance = np.random.RandomState(0)  # always the same numbers, so that the same object always gives the same plan
    parts, face = trimesh.sample.sample_surface_even(mesh, PARTS, seed=chance)
    parts, normals = parts.astype(np.float32), mesh.face_normals[face].astype(np.float32)
    free = distance_to_obstacles(mesh, settings["table"], parts, normals)
    surface = Surface(parts, normals, free, DIRECTIONS, settings["distance"])

    planner = Planner(settings, surface, chance)
    planner.add_rounds()
    planner.add_places()
    planner.add_close_ups()

    args.out.mkdir(parents=True, exist_ok=True)
    plan = {
        "object": settings["name"],
        "middle": settings["middle"],
        "distance": settings["distance"],
        "table": settings["table"],
        "groups": planner.groups,
        "views": [{**view, "at": numbers(view["at"]), "eye": numbers(view["eye"])} for view in planner.views],
    }
    (args.out / "plan.json").write_text(json.dumps(plan))
    np.savez_compressed(
        args.out / "shape.npz",
        parts=parts,
        normals=normals,
        free=free,
        directions=DIRECTIONS,
        wanted=planner.wanted,
        hidden=planner.hidden,
    )
    (args.out / "mesh.bin").write_bytes(phone_model(settings, mesh, colours, surface))
    if "map" in settings:
        np.savez_compressed(args.out / "points.npz", **merge_sightings(np.load(args.object.parent / settings["map"])))
    else:
        (args.out / "points.npz").unlink(missing_ok=True)
        print("no map: the app will not know where the phone is, see tools/make_map.py")
    print(f"guide written to {args.out}")


if __name__ == "__main__":
    main()
