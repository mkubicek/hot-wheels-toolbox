# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "embreex>=4.4",
#     "libigl>=2.6",
#     "numpy>=2",
#     "opencv-python-headless>=4.10",
#     "pillow>=11",
#     "scipy>=1.14",
# ]
# ///
"""Outline test: does the shape of a model fit photos of the toy that no model was made from?

NEEDS PRIVATE FILES, so it does not run with this repository alone. Set JFD12_PRIVATE to a folder that holds

    test_photo_1.jpeg ... test_photo_8.jpeg    photos 1 to 4 show track A, 5 to 8 track B
    test_cameras.json                          for each photo the track and a first guess of the camera, like this:
        {"test_photo_1": {"track": "A", "turn": [3 numbers], "shift_mm": [3 numbers]}, ...}
        turn and shift lead from the frame of the clean model to the camera (x right, y down, z forward);
        turn points along the axis, its length is the angle in radians
    whole_scan_A.glb, whole_scan_B.glb         phone scans of the whole toy, only the toy, laid on the photo mesh

    JFD12_PRIVATE=/path/to/folder uv run benchmarks/lidar_against_photos/outline_test.py

Input    the files above, both photo meshes and the clean model in models/, results/outline_test.csv (to compare with)
Output   a table on the screen, out/benchmarks/lidar_against_photos/outline_test.csv
Time     3 minutes

How, for each photo and each model:
1. The camera is moved until the outline of the model lies on the outline of the toy in the photo as well as possible.
   Every model gets its own best camera, so the test looks at the shape and not at the size. All use the same lens.
2. Outline to model: how far is each point of the toy's real outline from the outline of the model?
3. Model to outline: how far is each point of the model's outline from the next change of colour in the photo, looking
   along its own normal? If there is none within 30 pixels, the point counts as "far off". Holes in a model add
   outlines that the toy does not have, so they count as errors here.
Points less than 12 mm above the table are left out. Pixels become millimetres with the distance to the camera.

The real outline points for step 2 are the ones where the clean model fits the photo to 3 mm. The clean model was drawn
with the photo mesh of track A as a guide, so this step may favour the photo meshes a little. Step 3 does not use it.
"""

import json
import os
import pathlib
import sys

import numpy as np

import meshes

PHOTO_SIDE = 2856  # the photos are halved to this many pixels on the long side
FOCAL_LENGTH = 26 / 43.2666 * 1.005  # share of the picture diagonal: 26 mm on 35 mm film, corrected by 0.5%
LENS_BEND = 0.040  # distortion of the lens; both values come from a first run in which they were free
TABLE, LOWEST = 20.5, 12.0  # height of the table top; points less than 12 mm above it do not count
REACH = 30  # pixels: how far the search for the real outline goes
FAR_OFF = 1e3  # mm, stands for "no outline found"
MODELS = ("photo mesh", "whole-toy scan", "clean model")


# ---------------------------------------------------------------- the photo


def read_photo(path):
    from PIL import Image, ImageOps

    picture = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    share = PHOTO_SIDE / max(picture.size)
    return np.asarray(picture.resize([round(side * share) for side in picture.size], Image.LANCZOS))


def toy_likeness(picture):
    """1 where the picture has a strong colour like the toy, 0 on the table, soft in between."""
    import cv2

    colour = picture.astype(float) / 255
    high, low = colour.max(2), colour.min(2)
    chroma = high - low
    red, green, blue = np.moveaxis(colour, 2, 0)
    hue = np.zeros(high.shape)
    coloured = chroma > 1e-9
    where = coloured & (high == red)
    hue[where] = ((green - blue)[where] / chroma[where]) % 6
    where = coloured & (high == green) & (high != red)
    hue[where] = (blue - red)[where] / chroma[where] + 2
    where = coloured & (high == blue) & (high != red) & (high != green)
    hue[where] = (red - green)[where] / chroma[where] + 4
    hue = hue.astype(np.float32) * 60

    # how much colour a pixel needs to count as toy; the colours that are close to those of the table need the most
    needed = np.full(hue.shape, 0.34, np.float32)
    needed[(hue > 190) & (hue < 255)] = 0.17  # blue
    needed[(hue > 62) & (hue < 165)] = 0.27  # green
    needed[(hue < 27) | (hue > 345)] = 0.42  # orange and red
    needed[(hue >= 27) & (hue <= 62)] = 0.45  # yellow
    needed[(hue >= 165) & (hue <= 190)] = 0.25
    likeness = np.clip((chroma.astype(np.float32) / needed - 1) * 2.5 + 0.5, 0, 1)
    return cv2.GaussianBlur(likeness, (0, 0), 1.0)


# ---------------------------------------------------------------- the camera


class Camera:
    """Pinhole camera with a simple lens. `pose`: rotation vector, then shift in mm. x right, y down, z forward."""

    def __init__(self, width, height, turn, shift):
        self.width, self.height = width, height
        self.pose = np.array([*turn, *shift], float)
        self.focal = FOCAL_LENGTH * np.hypot(width, height)
        self.centre = np.array([width / 2, height / 2])

    def project(self, points, pose=None):
        """Pixels and distances of points."""
        pose = self.pose if pose is None else pose
        seen = points @ rotation(pose[:3]).T + pose[3:]
        flat = seen[:, :2] / seen[:, 2:]
        bent = flat * (1 + LENS_BEND * (flat**2).sum(1))[:, None]
        return bent * self.focal + self.centre, seen[:, 2]

    def rays(self, pixels):
        """Start and direction of the line of sight through each pixel."""
        bent = (pixels - self.centre) / self.focal
        flat = bent.copy()
        for _ in range(8):
            flat = bent / (1 + LENS_BEND * (flat**2).sum(1))[:, None]
        turn = rotation(self.pose[:3])
        direction = np.c_[flat, np.ones(len(flat))] @ turn
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return np.broadcast_to(-turn.T @ self.pose[3:], direction.shape), direction


def rotation(vector):
    return meshes.turn_about(np.asarray(vector))


# ---------------------------------------------------------------- the outline of a model


class RayCaster:
    """Finds where lines of sight meet a mesh."""

    def __init__(self, mesh):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        self.points = mesh.points
        self.scene = rtcore_scene.EmbreeScene()
        self.mesh = TriangleMesh(self.scene, mesh.points[mesh.triangles].astype(np.float32))

    def look(self, camera, step=1):
        """Which pixels show the model and how far it is there. `step` 2: only every second pixel. Returns two pictures
        that cover only the part with the model, and the pixel columns and rows of that part."""
        pixels, _ = camera.project(self.points)
        low = np.maximum(np.floor(pixels.min(0)) - 6, 0).astype(int)
        high = np.minimum(np.ceil(pixels.max(0)) + 6, [camera.width - 1, camera.height - 1]).astype(int)
        columns, rows = np.arange(low[0], high[0] + 1, step), np.arange(low[1], high[1] + 1, step)
        across, down = np.meshgrid(columns, rows)
        wanted = np.c_[across.ravel(), down.ravel()].astype(float)
        is_hit, distance = np.empty(len(wanted), bool), np.empty(len(wanted), np.float32)
        for first in range(0, len(wanted), 400_000):
            part = slice(first, first + 400_000)
            start, direction = camera.rays(wanted[part])
            found = self.scene.run(start.astype(np.float32), direction.astype(np.float32), output=True)
            is_hit[part], distance[part] = found["primID"] >= 0, found["tfar"]
        return is_hit.reshape(across.shape), distance.reshape(across.shape), columns, rows


def outline(caster, camera, step=1):
    """The rim of the model in the picture: places in 3D, pixels, and normals that point away from the model."""
    import cv2

    is_hit, distance, columns, rows = caster.look(camera, step)
    soft = cv2.GaussianBlur(is_hit.astype(np.float32), (0, 0), 2.0)
    slope = np.dstack([cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)])
    inside = cv2.erode(is_hit.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rim = is_hit & ~inside
    rim[:2] = rim[-2:] = False
    rim[:, :2] = rim[:, -2:] = False
    row, column = np.nonzero(rim)
    pixels = np.c_[columns[column], rows[row]].astype(float)
    start, direction = camera.rays(pixels)
    places = start + direction * distance[row, column][:, None]
    normals = -slope[row, column]
    length = np.linalg.norm(normals, axis=1)
    keep = (length > 1e-3) & (places[:, 1] > TABLE + LOWEST)
    keep &= ((pixels > 12) & (pixels < [camera.width - 13, camera.height - 13])).all(1)
    return places[keep], pixels[keep], (normals / np.maximum(length, 1e-9)[:, None])[keep]


def way_to_real_outline(likeness, pixels, normals, reach=REACH, step=0.5):
    """How many pixels along the normal the nearest change from toy to background is away, plus: outwards.
    Infinite if there is none within reach."""
    import cv2

    offsets = np.arange(-reach, reach + step / 2, step)
    ways = []
    for first in range(0, len(pixels), 20_000):
        part = slice(first, first + 20_000)
        line = (pixels[part][:, None] + offsets[None, :, None] * normals[part][:, None]).astype(np.float32)
        value = cv2.remap(likeness, line[..., 0], line[..., 1], cv2.INTER_LINEAR)
        here, further = value[:, :-1], value[:, 1:]
        place = offsets[:-1] + step * (here - 0.5) / np.maximum(here - further, 1e-6)
        place = np.where((here >= 0.5) & (further < 0.5), place, np.inf)
        nearest = np.abs(place).argmin(1)
        ways.append(place[np.arange(len(place)), nearest])
    return np.concatenate(ways)


def fit_camera(caster, camera, likeness, rounds=7, first_reach=40):
    """Moves the camera until the outline of the model lies on the outline in the photo."""
    for number in range(rounds):
        places, _, normals = outline(caster, camera, step=2 if number < rounds - 2 else 1)
        if len(places) > 12_000:
            chosen = np.random.default_rng(number).choice(len(places), 12_000, replace=False)
            places, normals = places[chosen], normals[chosen]
        reach = int(max(first_reach * 0.6**number, 10))
        before, _ = camera.project(places)
        way = way_to_real_outline(likeness, before, normals, reach)
        found = np.isfinite(way)
        places, normals, way, before = places[found], normals[found], way[found], before[found]
        pose = camera.pose.copy()
        for _ in range(6):
            now, _ = camera.project(places, pose)
            error = ((now - before) * normals).sum(1) - way
            limit = max(3 * 1.48 * np.median(np.abs(error)), 2.5)  # pixels; points further off do not count
            weight = meshes.near_counts_more(error, limit)
            slope = np.empty((len(places), 6))
            for index, nudge in enumerate([1e-5] * 3 + [1e-2] * 3):
                moved = pose.copy()
                moved[index] += nudge
                slope[:, index] = ((camera.project(places, moved)[0] - now) * normals).sum(1) / nudge
            weighted = slope * weight[:, None]
            pose += np.linalg.solve(weighted.T @ slope, -weighted.T @ error)
        camera.pose = pose


# ---------------------------------------------------------------- errors in millimetres


def measure(mesh, likeness, first_camera):
    """Outline of one model in one photo: pixels, normals, way to the real outline in pixels, mm per pixel."""
    caster = RayCaster(mesh)
    camera = Camera(likeness.shape[1], likeness.shape[0], first_camera["turn"], first_camera["shift_mm"])
    fit_camera(caster, camera, likeness)
    places, pixels, normals = outline(caster, camera)
    way = way_to_real_outline(likeness, pixels, normals)
    return pixels, normals, way, camera.project(places)[1] / camera.focal


def errors(of_model, of_clean_model):
    """Two lists of distances in mm: from the real outline to the model, and from the model to the real outline."""
    from scipy.spatial import cKDTree

    pixels, normals, way, mm = of_clean_model
    is_real = np.isfinite(way) & (np.abs(np.nan_to_num(way, posinf=1e6) * mm) < 3)
    real = pixels[is_real] + way[is_real][:, None] * normals[is_real]
    # the rim consists of whole pixels, so 0.7 pixels of distance are only rounding
    to_model = np.maximum(cKDTree(of_model[0]).query(real)[0] - 0.7, 0) * mm[is_real]
    _, _, way, mm = of_model
    to_outline = np.where(np.isfinite(way), np.abs(np.nan_to_num(way, posinf=0)) * mm, FAR_OFF)
    return to_model, to_outline


def table_row(photo, track, model, to_model, to_outline):
    row = {"photo": photo, "track": track, "model": model}
    for name, values in (("outline_to_model", to_model), ("model_to_outline", to_outline)):
        middle, p75 = np.percentile(values, [50, 75])
        row |= {f"{name}_median_mm": f"{middle:.2f}", f"{name}_p75_mm": f"{p75:.2f}" if p75 < 100 else "far off"}
        row[f"{name}_within_2_mm_percent"] = f"{100 * (values < 2).mean():.0f}"
    return row


def evenly_chosen(values, count=6000):
    """The same number of points from every photo, so that each photo counts the same in the sum over all photos."""
    return values[np.linspace(0, len(values) - 1, count).astype(int)]


# ---------------------------------------------------------------- all photos


def private_folder():
    """The folder with the private files, or a clear end if they are missing."""
    folder = pathlib.Path(os.environ.get("JFD12_PRIVATE", "/nowhere"))
    names = [f"test_photo_{number}.jpeg" for number in range(1, 9)]
    names += ["test_cameras.json", "whole_scan_A.glb", "whole_scan_B.glb"]
    missing = [name for name in names if not (folder / name).exists()]
    if missing:
        sys.exit(f"Needs private data: set JFD12_PRIVATE to a folder that holds {', '.join(missing)}.")
    return folder


def main():
    folder = private_folder()
    cameras = json.loads((folder / "test_cameras.json").read_text())
    clean = meshes.load("jfd12_track_and_car")
    models = {}
    for track in "AB":
        scan = meshes.read_glb(folder / f"whole_scan_{track}.glb")
        models[track] = [meshes.load(f"photo_mesh_{track}"), meshes.Mesh(scan.points + meshes.OFFSET, scan.triangles)]
    b_on_a = meshes.track_b_on_a()  # the first cameras are given in the frame of track A
    models["B"] = [meshes.Mesh(b_on_a.move(mesh.points), mesh.triangles) for mesh in models["B"]]

    own_run = {(row["photo"], row["model"]): row for row in meshes.read_rows("outline_test.csv")}
    rows, collected = [], {}
    print(f"{'':39}{'outline to model, mm':>24}{'model to outline, mm':>24}   our run")
    for photo, camera in cameras.items():
        likeness = toy_likeness(read_photo(folder / f"{photo}.jpeg"))
        found = [measure(mesh, likeness, camera) for mesh in (*models[camera["track"]], clean)]
        for model, of_model in zip(MODELS, found):
            both = errors(of_model, found[-1])
            rows.append(table_row(photo, camera["track"], model, *both))
            collected.setdefault(model, []).append([evenly_chosen(values) for values in both])
            print_row(rows[-1], own_run)
    for model, parts in collected.items():
        rows.append(table_row("all photos", "both", model, *(np.concatenate(values) for values in zip(*parts))))
        print_row(rows[-1], own_run)
    print()
    meshes.write_rows("outline_test.csv", rows)


def print_row(row, own_run):
    before = own_run.get((row["photo"], row["model"]))
    keys = "outline_to_model_median_mm", "model_to_outline_median_mm"
    print(f"{row['photo']:14}{row['track']:5}{row['model']:20}{row[keys[0]]:>24}{row[keys[1]]:>24}", end="")
    print(f"   {before[keys[0]]} {before[keys[1]]}" if before else "", flush=True)


if __name__ == "__main__":
    main()
