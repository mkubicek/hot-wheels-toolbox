# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow>=10.4"]
# ///
"""Collects the photos of one track for the model builder, Apple's Object Capture.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/photos_for_builder.py <A or B>

Input   photos_A/ or photos_B/ with shots.json (private)
Output  work/photos/photos<track>/, all<track>.json (ids of the photos), shots<track>.json (copy of the photo list)
Next    code/capture/tools/recon.swift makes the 3D model: recon photos<track> out<track> full
Time    about 10 seconds

Full photos go in as they are, by a link. Of some views only the light copy existed that the capture app sends first:
as many pixels, but stronger compression. For B these were 85 of 108 photos. A light copy is turned upright without new
compression (program jpegtran) and gets the camera details of a full photo back, because the builder needs them.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, photo_folder

go_to_work_folder()


track = sys.argv[1]
out = f"photos/photos{track}"
d = json.load(open(photo_folder(track) + "shots.json"))
used = [s for s in d["shots"] if s["use"]]
os.makedirs(out, exist_ok=True)
# only copies and links from an earlier run are in this folder
for f in glob.glob(out + "/*"):
    os.remove(f)
ref = None
for s in used:
    if not s.get("light") and ref is None:
        ref = Image.open(photo_folder(track) + s["file"]).getexif()
camera_details = ref.tobytes()
camera_details = camera_details if camera_details.startswith(b"Exif\0\0") else b"Exif\0\0" + camera_details
light_copies = 0
for s in used:
    a = photo_folder(track) + s["file"]
    b = f"{out}/{s['file']}"
    if s.get("light"):
        j = subprocess.run(
            ["jpegtran", "-copy", "none", "-perfect", "-rotate", "270", a],
            capture_output=True,
            check=True,
        ).stdout
        assert j[:2] == b"\xff\xd8"
        open(b, "wb").write(j[:2] + b"\xff\xe1" + (len(camera_details) + 2).to_bytes(2, "big") + camera_details + j[2:])
        light_copies += 1
    else:
        os.symlink(a, b)
shutil.copy(photo_folder(track) + "shots.json", f"photos/shots{track}.json")
json.dump([s["id"] for s in used], open(f"photos/all{track}.json", "w"))
print(len(used), "photos,", light_copies, "of them still light copies, placed", sum(s["G"] is not None for s in used))
