# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4"]
# ///
"""Finds striking points in every photo of one track (SIFT), first step of the exact camera calibration.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/find_points.py <A or B>

Input   photos_<track>/ (private), work/photos/<track>_poses.json
Output  work/photos/pf<track>/<photo>.npz: place, size and description of up to 9,000 points per photo
Time    about 10 seconds for B with 9 processes
"""

import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, photo_folder

go_to_work_folder()


# longer side of the picture for the search in pixels
SIDE = 2400


def points_of_one_photo(a):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    cv2.setNumThreads(1)
    f, o = a
    if os.path.exists(o):
        return 0
    im = Image.open(f)
    g = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    h, w = g.shape
    s = SIDE / max(h, w)
    g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(2.0, (6, 8)).apply(g)
    k, d = cv2.SIFT_create(9000, 3, 0.012, 12, 1.4).detectAndCompute(g, None)
    xy = np.array([q.pt for q in k])
    size = np.array([q.size for q in k])
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9))
    xy = (xy + 0.5) * [w / g.shape[1], h / g.shape[0]]
    if (w, h) != (3024, 4032):
        return -1
    np.savez(o, xy=xy.astype(np.float32), size=(size / s).astype(np.float32), des=(d * 255).round().astype(np.uint8))
    return len(xy)


if __name__ == "__main__":
    track = sys.argv[1]
    poses = json.load(open(f"photos/{track}_poses.json"))
    os.makedirs(f"photos/pf{track}", exist_ok=True)
    jobs = [(glob.glob(photo_folder(track) + f"*_{i}.jpg")[0], f"photos/pf{track}/{i}.npz") for i in sorted(poses)]
    start = time.time()
    with Pool(9) as p:
        n = p.map(points_of_one_photo, jobs, chunksize=2)
    print(
        track,
        "photos",
        len(jobs),
        "points per photo about",
        sorted(n)[len(n) // 2],
        "odd sizes",
        sum(v < 0 for v in n),
        "%.0f s" % (time.time() - start),
    )
