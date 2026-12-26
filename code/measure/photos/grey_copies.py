# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pillow>=10.4"]
# ///
"""Saves a grey, upright copy of every photo, so that the next scripts can read parts of it fast.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/grey_copies.py

Input   photos_A/, photos_B/ with shots.json (private), work/photos/<track>_poses.json
Output  work/photos/gray/<track>_<photo>.npy, about 12 MB each
Time    about 15 seconds
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, photo_folder

go_to_work_folder()


def save_grey_copy(a):
    import numpy as np
    from PIL import Image, ImageOps

    f, o = a
    if not os.path.exists(o):
        np.save(o, np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("L")))
    return 1


if __name__ == "__main__":
    os.makedirs("photos/gray", exist_ok=True)
    jobs = []
    for t in "AB":
        poses = json.load(open(f"photos/{t}_poses.json"))
        jobs += [
            (photo_folder(t) + s["file"], f"photos/gray/{t}_{s['id']}.npy")
            for s in json.load(open(photo_folder(t) + "shots.json"))["shots"]
            if s["use"] and s["id"] in poses
        ]
    with Pool(8) as p:
        print(sum(p.map(save_grey_copy, jobs, chunksize=4)), "photos cached")
