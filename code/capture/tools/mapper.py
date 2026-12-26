# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "opencv-python-headless>=5.1,<5.2",
#     "pillow==13.0.0",
#     "pillow-heif==1.9.0",
#     "pycolmap==4.2.1",
# ]
# ///
"""Works out where photos were taken from, with COLMAP. A second way next to Object Capture, for two purposes:

1. It measures the camera: real focal length and lens bend. The app needs them, they are constants in geometry.py.
2. It checks Object Capture: with --compare it says how far apart the two sets of camera positions are.

It also runs on computers without Object Capture. But it gives single points, no surface, so it cannot replace the model.

input:   a folder with photos of an object that did not move, from all sides
output:  <out>/model.npz with 3D points and the pose of each photo, in units of its own; the results as text
run:     uv run tools/mapper.py first_photos --out first_map [--compare first_model/poses.json]
time:    60 photos in about 1 minute
"""

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pycolmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import decode  # noqa: E402
from geometry import BEND, DIAGONAL_35MM, FOCAL_FACTOR, camera_position  # noqa: E402
from guide import find_features  # noqa: E402

FEATURES = 4000  # per photo
NO_CAMERA = 2**32 - 1  # COLMAP's number for "not in the database yet"


class Photo:
    def __init__(self, file):
        self.name = file.stem
        picture = decode(file.read_bytes())
        height, width = picture.small.shape
        self.size = (width, height)
        self.positions, self.descriptions = find_features(picture.small, FEATURES, largest_first=True)
        self.focal_known = picture.focal_35mm is not None
        if self.focal_known:
            self.focal = picture.focal_35mm / DIAGONAL_35MM * float(np.hypot(width, height))
        else:
            self.focal = 0.75 * max(width, height)
        megapixels = picture.size[0] * picture.size[1] // 10**6
        self.camera = f"{width}x{height}, {picture.focal_35mm or 0:g} mm, {megapixels} MP"  # same text, same lens


# ---------- the same details in pairs of photos ----------


def match(a, b):
    """Pairs of features that are each other's best match and clearly better than the second best."""
    if len(a) < 8 or len(b) < 8:
        return np.zeros((0, 2), np.int32)
    likeness = a @ b.T
    row = np.arange(len(a))
    best = likeness.argmax(1)
    best_score = likeness[row, best].copy()
    likeness[row, best] = -1
    second_score = likeness.max(1)
    likeness[row, best] = best_score
    clear = np.sqrt(np.maximum(0, 2 - 2 * best_score)) < 0.82 * np.sqrt(np.maximum(0, 2 - 2 * second_score))
    mutual = likeness.argmax(0)[best] == row
    return np.c_[row[clear & mutual], best[clear & mutual]].astype(np.int32)


def verified(a, b, pairs):
    """Keeps the pairs that fit one movement of the camera between the two photos."""
    if len(pairs) < 15:
        return pairs[:0]
    first, second = a[pairs[:, 0]], b[pairs[:, 1]]
    _, good = cv2.findFundamentalMat(first, second, cv2.USAC_MAGSAC, 1.5, 0.999, 3000)
    return pairs[good.ravel() > 0] if good is not None else pairs[:0]


def match_photos(photos, threads):
    """Compares each photo with the 4 before it and with the 18 that look most like it. Yields (new, old, pairs)."""
    with ThreadPoolExecutor(threads) as pool:
        for number, new in enumerate(photos):
            earlier = photos[:number]
            look = new.descriptions[:500]  # the largest features are enough for a first look
            votes = [
                int(((look @ old.descriptions[:500].T).max(1) > 0.86).sum()) if len(look) else 0 for old in earlier
            ]
            alike = [earlier[i] for i in np.argsort(-np.array(votes, int), kind="stable")[:18]]
            candidates = list(dict.fromkeys(earlier[-4:] + alike))

            def compare(old, new=new):
                return verified(new.positions, old.positions, match(new.descriptions, old.descriptions))

            for old, pairs in zip(candidates, pool.map(compare, candidates)):
                if len(pairs) >= 20:
                    yield new, old, pairs


# ---------- COLMAP ----------


def fill_database(file, photos, threads):
    database = pycolmap.Database.open(file)
    cameras, camera_of, image_of = {}, {}, {}
    for photo in photos:
        if photo.camera not in cameras:
            camera = pycolmap.Camera.create_from_model_name(NO_CAMERA, "SIMPLE_RADIAL", photo.focal, *photo.size)
            camera.has_prior_focal_length = photo.focal_known
            camera.camera_id = database.write_camera(camera)
            rig = pycolmap.Rig()
            rig.add_ref_sensor(camera.sensor_id)
            cameras[photo.camera] = (camera.camera_id, database.write_rig(rig))
        camera_id, rig_id = cameras[photo.camera]
        image = pycolmap.Image(name=photo.name, camera_id=camera_id)
        image.image_id = database.write_image(image)
        frame = pycolmap.Frame()
        frame.rig_id = rig_id
        frame.add_data_id(image.data_id)
        database.write_frame(frame)
        database.write_keypoints(image.image_id, photo.positions)
        camera_of[photo.name] = database.read_camera(camera_id)
        image_of[photo.name] = image.image_id

    links = 0
    for new, old, pairs in match_photos(photos, threads):
        pairs = pairs.astype(np.uint32)
        first, second = new.positions.astype(np.float64), old.positions.astype(np.float64)
        geometry = pycolmap.estimate_two_view_geometry(camera_of[new.name], first, camera_of[old.name], second, pairs)
        database.write_matches(image_of[new.name], image_of[old.name], pairs)
        database.write_two_view_geometry(image_of[new.name], image_of[old.name], geometry)
        links += 1
    database.close()
    print(f"{links} pairs of photos show the same details", flush=True)


def reconstruct(folder, names, threads):
    options = pycolmap.IncrementalPipelineOptions()
    options.image_names = names
    options.min_model_size = 3
    options.max_num_models = 3
    options.extract_colors = False
    options.num_threads = threads
    options.ba_global_frames_ratio = 1.4
    options.ba_global_points_ratio = 1.4
    options.ba_global_max_refinements = 2
    options.random_seed = 1
    options.mapper.init_min_tri_angle = 8.0
    options.mapper.init_min_num_inliers = 60
    options.mapper.random_seed = 1
    models = folder / "models"
    models.mkdir()
    found = pycolmap.incremental_mapping(folder / "map.db", folder, models, options)
    return max(found.values(), key=lambda model: model.num_reg_images()) if found else None


# ---------- results ----------


def similarity(a, b):
    """Best size, rotation and shift that bring the points a onto b. Points that do not fit count less and less."""
    weight = np.ones(len(a))
    for _ in range(30):
        middle_a = (weight[:, None] * a).sum(0) / weight.sum()
        middle_b = (weight[:, None] * b).sum(0) / weight.sum()
        u, stretch, v = np.linalg.svd(((b - middle_b) * weight[:, None]).T @ (a - middle_a))
        mirror = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
        rotation = u @ mirror @ v
        size = (stretch * np.diag(mirror)).sum() / (weight[:, None] * (a - middle_a) ** 2).sum()
        shift = middle_b - size * rotation @ middle_a
        rest = np.linalg.norm(size * a @ rotation.T + shift - b, axis=1)
        weight = 1 / (1 + (rest / (1.5 * np.median(rest) + 1e-9)) ** 2)
    return size, rotation, shift, rest


def compare(poses, file):
    """How far are the camera positions from those of Object Capture, in percent of the distance to the object?"""
    others = json.loads(file.read_text())
    both = [name for name in poses if name in others]
    mine = np.array([camera_position(poses[name]) for name in both])
    theirs = np.array([others[name][:3] for name in both])
    rest = similarity(mine, theirs)[3]
    spread = np.median(np.linalg.norm(theirs - theirs.mean(0), axis=1))
    middle, most = 100 * np.median(rest) / spread, 100 * np.percentile(rest, 90) / spread
    print(
        f"{len(both)} photos placed by both. Positions differ by {middle:.2f} % (median), {most:.2f} % (90 % of them)"
    )
    print(f"of the typical distance of the cameras from their centre. For 850 mm that is {8.5 * middle:.1f} mm.")


def main():
    options = argparse.ArgumentParser(description="Find the camera positions of photos with COLMAP.")
    options.add_argument("photos", type=Path)
    options.add_argument("--out", type=Path, required=True, help="a new folder")
    options.add_argument("--compare", type=Path, help="poses.json of recon, made from the same photos")
    options.add_argument("--threads", type=int, default=4)
    args = options.parse_args()

    if args.out.exists():
        sys.exit(f"{args.out} exists already. Please name a new folder.")
    files = sorted(file for file in args.photos.iterdir() if file.suffix.lower() in (".jpg", ".jpeg", ".heic", ".png"))
    if len(files) < 3:
        sys.exit(f"There are not enough photos in {args.photos}.")
    args.out.mkdir(parents=True)
    pycolmap.logging.minloglevel = 2  # only errors
    photos = [Photo(file) for file in files]
    fill_database(args.out / "map.db", photos, args.threads)
    model = reconstruct(args.out, [photo.name for photo in photos], args.threads)
    if not model:
        sys.exit("COLMAP could not connect the photos. Take more of them, with smaller steps in between.")

    poses = {model.images[i].name: model.images[i].cam_from_world().matrix() for i in model.reg_image_ids()}
    points = np.array([point.xyz for point in model.points3D.values()])
    np.savez(args.out / "model.npz", points=points, names=np.array(list(poses)), poses=np.array(list(poses.values())))
    shutil.rmtree(args.out / "models")
    (args.out / "map.db").unlink()

    error = model.compute_mean_reprojection_error()
    print(f"{len(poses)} of {len(photos)} photos placed, {len(points)} points, mean error {error:.2f} pixels")
    lens_of = {photo.name: photo for photo in photos}
    for camera_id, camera in model.cameras.items():
        photo = lens_of[next(image.name for image in model.images.values() if image.camera_id == camera_id)]
        factor = camera.params[0] / photo.focal
        print(f"camera {photo.camera}: FOCAL_FACTOR = {factor:.4f}, BEND = {camera.params[3]:.4f}")
    print(f"(geometry.py has {FOCAL_FACTOR} and {BEND})")
    if args.compare:
        compare(poses, args.compare)


if __name__ == "__main__":
    main()
