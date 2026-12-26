# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "opencv-python-headless>=5.1,<5.2",
#     "pillow==13.0.0",
#     "pillow-heif==1.9.0",
#     "pycolmap==4.2.1",
#     "scipy==1.18.1",
#     "trimesh==5.2.6",
#     "embreex==4.4.0.post1",
# ]
# ///
"""Makes the map that lets the app recognise an object: every striking spot in the first photos gets a place on the model.

input:   a folder with first photos of the object, and the folder that tools/recon.swift made from them
output:  <out>/mesh.npz     the object alone, in millimetres, y up, standing on height 0
         <out>/map.npz      spots on it that at least two photos agree on
         <out>/object.json  what tools/build_guide.py needs. You can add places for close-ups there.
run:     uv run tools/make_map.py first_photos first_model --name mug --width-mm 120 --out ~/my-capture/mug
time:    60 photos of 3 megapixels in 15 to 60 s

--width-mm is the largest width of the real object, seen from above: measure it with a ruler. Photos have no size.

Take the first photos with the normal camera app, main lens, no zoom, phone held upright: 60 or more, all round and from
several heights. Keep the table round the object empty.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import decode  # noqa: E402
from geometry import BEND, focal_length  # noqa: E402
from guide import find_features  # noqa: E402

FEATURES = 4000  # per photo
QUARTER_TURNS = {1: 0, 8: 1, 3: 2, 6: 3}  # orientation written in the photo -> quarter turns from sensor to upright


# ---------- the model ----------


def load_model(folder):
    """Reads the largest model in the folder. Returns points, triangles and one colour for each point."""
    files = [file for kind in ("*.obj", "*.ply", "*.glb") for file in folder.rglob(kind)]
    if not files:
        sys.exit(f"There is no model (.obj, .ply or .glb) in {folder}.")
    model = trimesh.load(max(files, key=lambda file: file.stat().st_size), process=False, force="mesh")
    if model.visual.kind == "texture":
        texture = np.asarray(model.visual.material.image.convert("RGB"))
        height, width = texture.shape[:2]
        u, v = model.visual.uv.T
        row = np.clip(((1 - v) * (height - 1)).round().astype(int), 0, height - 1)
        column = np.clip((u * (width - 1)).round().astype(int), 0, width - 1)
        colours = texture[row, column]
    else:
        colours = model.visual.vertex_colors[:, :3]
    return np.asarray(model.vertices), np.asarray(model.faces), np.asarray(colours)


def load_cameras(file, photos):
    """Positions and directions of the photos in the frame of the model, for the pictures as they are shown upright.

    Object Capture gives them for the sensor (x right, y up, z backwards). Phones save upright photos sideways, with a
    note how to turn them, so the missing quarter turns are added here.
    """
    kinds = (".jpg", ".jpeg", ".heic", ".png")  # not the films and notes that phones save under the same name
    by_name = {photo.stem: photo for photo in photos.iterdir() if photo.suffix.lower() in kinds}
    cameras = []
    for name, numbers in sorted(json.loads(file.read_text()).items()):
        if name not in by_name:
            print(f"photo {name} is missing, left out")
            continue
        picture = decode(by_name[name].read_bytes())
        angle = np.pi / 2 * QUARTER_TURNS[picture.orientation]
        turn = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]).round()
        to_model = Rotation.from_quat(numbers[3:]).as_matrix() @ np.diag([1, -1, -1]) @ turn
        cameras.append({"picture": picture, "place": np.array(numbers[:3]), "to_model": to_model})
    if len(cameras) < 10:
        sys.exit(f"Only {len(cameras)} photos have a position. At least 10 are needed.")
    return cameras


def aim_point(cameras):
    """The point most photos look at. Photos that aim somewhere else count less and less."""
    place = np.array([camera["place"] for camera in cameras])
    view = np.array([camera["to_model"][:, 2] for camera in cameras])
    across = np.eye(3) - view[:, :, None] * view[:, None]  # takes away the part along the line of sight
    weight = np.ones(len(cameras))
    for _ in range(10):
        left = (weight[:, None, None] * across).sum(0)
        right = (weight[:, None] * np.einsum("nij,nj->ni", across, place)).sum(0)
        point = np.linalg.solve(left, right)
        miss = np.linalg.norm(np.einsum("nij,nj->ni", across, point - place), axis=1)
        weight = 1 / (1 + (miss / (np.median(miss) + 1e-9)) ** 2)
    return point, float(np.median(np.linalg.norm(place - point, axis=1)))


def find_table(vertices, faces, distance):
    """The table is the lowest large flat layer. Returns the rotation that makes it level, and its height after that.

    Object Capture already turns the model upright to about one degree.
    """
    corner = vertices[faces]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    level = normal[:, 1] > 2 * area * np.cos(np.radians(15))
    height = corner[:, :, 1].mean(1)
    step = 0.01 * distance
    layer = np.round(height / step).astype(int) - int(np.round(height.min() / step))
    layers = np.bincount(layer[level], weights=area[level])
    lowest = np.flatnonzero(layers > 0.5 * layers.max())[0]
    table = level & (np.abs(layer - lowest) <= 1)

    up = normal[table].sum(0)
    up /= np.linalg.norm(up)
    rotation = Rotation.align_vectors([[0, 1, 0]], [up])[0].as_matrix()
    turned = (corner[table].mean(1) @ rotation.T)[:, 1]
    order = np.argsort(turned)
    middle = np.searchsorted(np.cumsum(area[table][order]), area[table].sum() / 2)
    return rotation, float(turned[order][middle])


def cut_out(vertices, faces, table, aim, distance):
    """Which triangles belong to the object: above the table, connected, and close to the point the photos aim at."""
    above = np.flatnonzero(vertices[faces][:, :, 1].mean(1) > table + 0.004 * distance)
    mesh = trimesh.Trimesh(vertices, faces[above], process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    pieces = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    area = np.bincount(pieces, weights=mesh.area_faces)
    from_aim = np.linalg.norm((mesh.triangles_center - aim)[:, [0, 2]], axis=1)
    closest = np.full(len(area), np.inf)
    np.minimum.at(closest, pieces, from_aim)
    central = closest < 0.4 * distance
    keep = central & (area > 0.002 * area[central].max())
    return faces[above[keep[pieces]]]


def widest(vertices):
    """Largest distance between two points, seen from above."""
    outline = vertices[:, [0, 2]]
    outline = outline[ConvexHull(outline).vertices]
    return float(np.linalg.norm(outline[:, None] - outline[None], axis=2).max())


# ---------- the map ----------


def spots_on_model(cameras, vertices, faces):
    """Follows the line of sight of every feature of every photo to the surface of the model."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    rays = RayMeshIntersector(mesh)
    points, descriptions, photo_of = [], [], []
    for number, camera in enumerate(cameras):
        picture = camera["picture"]
        height, width = picture.small.shape
        positions, description = find_features(picture.small, FEATURES)
        seen = (positions - [width / 2, height / 2]) / focal_length(width, height, picture.focal_35mm)
        straight = seen.copy()
        for _ in range(3):  # take the bend of the lens out again
            straight = seen / (1 + BEND * (straight**2).sum(1, keepdims=True))
        direction = np.c_[straight, np.ones(len(straight))] @ camera["to_model"].T
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        start = np.repeat(camera["place"][None], len(direction), 0)
        hit, ray, face = rays.intersects_location(start, direction, multiple_hits=False)
        not_slanted = np.abs((mesh.face_normals[face] * direction[ray]).sum(1)) > 0.2
        points.append(hit[not_slanted])
        descriptions.append((description[ray[not_slanted]] * 255).round().astype(np.uint8))
        photo_of.append(np.full(not_slanted.sum(), number))
    return np.concatenate(points).astype(np.float32), np.concatenate(descriptions), np.concatenate(photo_of)


def agreeing_spots(points, descriptions, photo_of):
    """Same place (within 3 mm) and same look means same spot. Keeps the spots that at least two photos have found."""
    look = descriptions.astype(np.float32) / 255
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    close = cKDTree(points).query_ball_point(points, 3.0, workers=2)
    spot = np.full(len(points), -1)
    spots = 0
    for first in np.random.default_rng(0).permutation(len(points)):
        if spot[first] >= 0:
            continue
        others = np.array(close[first])
        others = others[spot[others] < 0]
        spot[others[(look[others] @ look[first]) > 0.8]] = spots
        spots += 1

    photos = np.unique(np.c_[spot, photo_of], axis=0)
    good = np.bincount(photos[:, 0], minlength=spots) >= 2
    new_number = np.full(spots, -1)
    new_number[good] = np.arange(good.sum())
    keep = new_number[spot] >= 0
    point_of = new_number[spot[keep]]
    mean = np.zeros((good.sum(), 3))
    np.add.at(mean, point_of, points[keep])
    mean /= np.bincount(point_of)[:, None]
    return {
        "points": mean.astype(np.float32),
        "point_of": point_of,
        "descriptions": descriptions[keep],
        "photo_of": photo_of[keep],
    }


def main():
    options = argparse.ArgumentParser(description="Make a map of an object from first photos and their 3D model.")
    options.add_argument("photos", type=Path)
    options.add_argument("model", type=Path, help="output folder of recon")
    options.add_argument("--width-mm", type=float, required=True, help="largest width of the object, seen from above")
    options.add_argument("--out", type=Path, required=True)
    options.add_argument("--name", default="object", help="what the page calls it")
    options.add_argument("--no-table", action="store_true", help="the model was made with cut-out and has no table")
    args = options.parse_args()

    cameras = load_cameras(args.model / "poses.json", args.photos)
    vertices, faces, colours = load_model(args.model)
    aim, distance = aim_point(cameras)
    rotation = np.eye(3)
    if args.no_table:
        table = vertices[faces][:, :, 1].min()
    else:
        rotation, table = find_table(vertices, faces, distance)
        vertices, aim = vertices @ rotation.T, rotation @ aim
        faces = cut_out(vertices, faces, table, aim, distance)

    # Into the frame of the object: millimetres, standing on height 0, middle at 0, 0.
    used, faces = np.unique(faces, return_inverse=True)
    vertices, colours, faces = vertices[used], colours[used], faces.reshape(-1, 3)
    scale = args.width_mm / widest(vertices)
    origin = (vertices.min(0) + vertices.max(0)) / 2
    origin[1] = table
    vertices = (vertices - origin) * scale
    for camera in cameras:
        camera["place"] = (rotation @ camera["place"] - origin) * scale
        camera["to_model"] = rotation @ camera["to_model"]
    size = " x ".join(f"{v:.0f}" for v in np.ptp(vertices, axis=0))
    print(f"object: {len(faces)} triangles, {size} mm (y is the height), photos from about {distance * scale:.0f} mm")

    points, descriptions, photo_of = spots_on_model(cameras, vertices, faces)
    print(f"{len(points)} features of {len(cameras)} photos lie on the object")
    found = agreeing_spots(points, descriptions, photo_of)
    print(f"{len(found['points'])} spots were found in at least two photos")
    if len(found["points"]) < 500:
        print("That is not much. Shiny or plain objects need a pattern, for example small pieces of tape.")

    args.out.mkdir(parents=True, exist_ok=True)
    places = np.array([camera["place"] for camera in cameras])
    np.savez_compressed(args.out / "map.npz", cameras=places, **found)
    np.savez_compressed(args.out / "mesh.npz", vertices=vertices.astype(np.float32), faces=faces, colours=colours)
    if (args.out / "object.json").exists():
        print("object.json is kept as it is, you may have added something to it")
    else:
        settings = {"name": args.name, "model": "mesh.npz", "map": "map.npz", "table": 0}
        (args.out / "object.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"written to {args.out}. Next: uv run tools/build_guide.py {args.out / 'object.json'} --out <guide folder>")


if __name__ == "__main__":
    main()
