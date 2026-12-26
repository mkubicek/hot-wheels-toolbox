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
"""How far off are LiDAR close-up, photo mesh and clean model? The outline test for the part that all three show.

NEEDS PRIVATE FILES, so it does not run with this repository alone. Set JFD12_PRIVATE to the same folder as for
outline_test.py, which lists the files. This test uses only the photos and test_cameras.json, but it stops if any of
the others is missing.

    JFD12_PRIVATE=/path/to/folder uv run benchmarks/lidar_against_photos/outline_in_box.py --processes 4

Input    the photos and test_cameras.json; LiDAR close-ups, photo meshes and clean model in models/; scan_boxes.json
Output   on the screen, and in out/benchmarks/lidar_against_photos/: outline_in_box.csv (every photo and model),
         outline_in_box_rules.csv (how much the numbers depend on which points are counted),
         outline_points.npz (every point that counts, for the pictures of code/render/error_panels.py)
Time     about 1 minute with 3 processes

How, for each photo:
1. Every model gets its own best camera, as in outline_test.py. So the test looks at shape and place inside the model,
   not at the size. The search for the LiDAR close-up starts at the camera of the photo mesh.
2. The real outline of the toy is where the colour of the photo changes from toy to table, finer than one pixel.
3. A point of this outline counts if it lies in the box of the LiDAR close-up, more than 12 mm above the table, and if
   at least one of the three models has its own outline closer than 15 mm. So all three are judged by the same points.
   The other points belong to parts that no model shows, or to things that only have the colour of the toy.
4. The error of a model at this point is the distance to the nearest place on its outline, in mm at that distance.

The typical error of a photo is the middle (median) of its points. "Average, lowest, highest" are taken over the eight
photos. The test sees outlines only. It does not see errors in the middle of a surface.

outline_points.npz holds for each point its photo (1 to 8), its place (x, y, z in the frame of the clean model, which is
that of track A) and its errors (one column for each name in "model"). Places and errors are whole numbers in hundredths
of a millimetre, which keeps the file small. A photo has no depth. So the place is the nearest one on the outline of the
clean model or of the photo mesh, whichever is closer.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import outline_test as whole
from scipy.spatial import cKDTree

import meshes

MODELS = ("LiDAR close-up", "photo mesh", "clean model")
CLOSER_THAN = 15.0  # mm: at least one model has to be as close as this to a point that counts
ROUNDING = 0.7  # pixels: the outline of a model consists of whole pixels
RULES = {  # which points count: name -> function of the errors of (LiDAR, photo mesh, clean model)
    "any model closer than 15 mm": lambda e: e.min(0) < 15,
    "photo mesh or clean model closer than 15 mm": lambda e: e[1:].min(0) < 15,
    "photo mesh or clean model closer than 3 mm": lambda e: e[1:].min(0) < 3,
}


def real_outline(likeness):
    """Places where the photo changes from toy to table, in pixels, finer than one pixel."""
    import cv2

    lines, _ = cv2.findContours((likeness >= 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    points = np.concatenate([line[:, 0] for line in lines if len(line) > 60]).astype(np.float32)
    column, row = points.astype(int).T
    slope = np.c_[
        cv2.Sobel(likeness, cv2.CV_32F, 1, 0, ksize=3)[row, column],
        cv2.Sobel(likeness, cv2.CV_32F, 0, 1, ksize=3)[row, column],
    ]
    slope /= 8
    steep = (slope**2).sum(1)
    clear = steep > 1e-4
    points, slope, steep, value = points[clear], slope[clear], steep[clear], likeness[row[clear], column[clear]]
    move = np.clip((0.5 - value) / steep, -20, 20)[:, None] * slope
    return points + np.where(np.linalg.norm(move, axis=1, keepdims=True) > 1.5, 0, move)


def model_outline(mesh, likeness, first_pose, **search):
    """The model with its best camera: camera, places in 3D and pixels of its outline."""
    caster = whole.RayCaster(mesh)
    camera = whole.Camera(likeness.shape[1], likeness.shape[0], first_pose[:3], first_pose[3:])
    whole.fit_camera(caster, camera, likeness, **search)
    places, pixels, _ = whole.outline(caster, camera)
    return camera, places, pixels


def errors_in_photo(photo, camera, folder, b_on_a):
    """Every point of the real outline inside the box: errors of the three models in mm, 3 x points, and its place."""
    track = camera["track"]
    likeness = whole.toy_likeness(whole.read_photo(folder / f"{photo}.jpeg"))
    real = real_outline(likeness)
    clean = meshes.load("jfd12_track_and_car")
    photo_mesh, lidar = (meshes.load(f"{name}_{track}") for name in ("photo_mesh", "lidar_closeup"))
    in_box = meshes.scan_box(track)
    if track == "B":  # the first cameras are given in the frame of track A
        photo_mesh, lidar = (meshes.Mesh(b_on_a.move(m.points), m.triangles) for m in (photo_mesh, lidar))
        box_of_b = in_box

        def in_box(places):
            return box_of_b((places - b_on_a.shift) @ b_on_a.turn)

    first = [*camera["turn"], *camera["shift_mm"]]
    of_clean = model_outline(clean, likeness, first)
    of_photos = model_outline(photo_mesh, likeness, first)
    of_lidar = model_outline(lidar, likeness, of_photos[0].pose, first_reach=30)
    errors, places = [], []
    for fitted, model_places, pixels in (of_lidar, of_photos, of_clean):
        pixel_way, nearest = cKDTree(pixels).query(real)
        mm = fitted.project(model_places)[1] / fitted.focal
        errors.append(np.maximum(pixel_way - ROUNDING, 0) * mm[nearest])
        places.append(model_places[nearest])
    errors = np.array(errors)
    where = np.where((errors[2] <= errors[1])[:, None], places[2], places[1])  # a flat outline has no depth of its own
    inside = in_box(where) & (where[:, 1] > whole.TABLE + whole.LOWEST)
    return errors[:, inside], where[inside]


def write_points(name, photos, all_errors, all_places):
    """The points that count, all photos in one file."""
    parts = []
    for photo, errors, places in zip(photos, all_errors, all_places):
        counted = errors.min(0) < CLOSER_THAN
        parts.append((np.full(counted.sum(), int(photo[-1])), places[counted], errors[:, counted].T))
    number, place, error = (np.concatenate(part) for part in zip(*parts))
    np.savez_compressed(
        meshes.OUT / name,
        model=np.array(MODELS),
        photo=number.astype(np.uint8),
        place_hundredth_mm=np.rint(place * 100).astype(np.int32),
        error_hundredth_mm=np.rint(error * 100).astype(np.uint16),
    )
    print("written:", (meshes.OUT / name).relative_to(meshes.REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--processes", type=int, default=4, help="photos at the same time, each needs about 1 GB")
    chosen = parser.parse_args()
    folder = whole.private_folder()
    cameras = json.loads((folder / "test_cameras.json").read_text())
    work = partial(errors_in_photo, folder=folder, b_on_a=meshes.track_b_on_a())
    with ProcessPoolExecutor(chosen.processes) as pool:
        all_errors, all_places = zip(*pool.map(work, cameras, cameras.values()))

    rows = []
    for (photo, camera), errors in zip(cameras.items(), all_errors):
        counted = errors[:, errors.min(0) < CLOSER_THAN]
        for model, e in zip(MODELS, counted):
            middle, p90 = np.percentile(e, [50, 90])
            row = {"photo": photo, "track": camera["track"], "model": model, "points": len(e)}
            rows.append(row | {"median_mm": f"{middle:.2f}", "mean_mm": f"{e.mean():.2f}", "p90_mm": f"{p90:.2f}"})
            print(*rows[-1].values(), sep="  ")
    print("\nmiddle error of a photo in mm: average of the eight photos, lowest, highest")
    for model in MODELS:
        middle = np.array([float(row["median_mm"]) for row in rows if row["model"] == model])
        print(f"{model}: {middle.mean():.1f} ({middle.min():.1f} to {middle.max():.1f})")
        summary = {"photo": "all photos", "track": "both", "model": model, "points": "", "mean_mm": "", "p90_mm": ""}
        rows.append(summary | {"median_mm": f"{middle.mean():.2f}"})
    meshes.write_rows("outline_in_box.csv", rows)

    table = []
    for rule, counts in RULES.items():
        parts = [errors[:, counts(errors)] for errors in all_errors]
        kept = np.mean([part.shape[1] / errors.shape[1] for part, errors in zip(parts, all_errors)])
        for i, model in enumerate(MODELS):
            median, mean = (np.mean([average(part[i]) for part in parts]) for average in (np.median, np.mean))
            row = {"points_that_count": rule, "share_of_points_percent": f"{100 * kept:.0f}", "model": model}
            table.append(row | {"average_median_mm": f"{median:.2f}", "average_mean_mm": f"{mean:.2f}"})
            print(*table[-1].values(), sep="  ")
    meshes.write_rows("outline_in_box_rules.csv", table)
    write_points("outline_points.npz", cameras, all_errors, all_places)


if __name__ == "__main__":
    main()
