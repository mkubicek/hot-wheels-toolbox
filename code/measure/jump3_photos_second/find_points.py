# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4"]
# ///
"""Finds SIFT points around jump 3 in the photos.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/find_points.py A 0 1     (the same for B)

Input   the photos (private). The two numbers: this worker, number of workers (0 1 = do all photos).
Output  work/jump3_photos_second/ft/<track><photo>.npz. The script stops after 52 seconds. Start it again until it
        prints nothing new.
Time    some minutes with 4 processes
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos_second.cameras import FOLDER, first_cameras, read_photo

tag, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
C = first_cameras(tag)
# the space around jump 3 in mm
box = np.array([[d, h, n] for d in (-140, 60, 240) for h in (30, 180, 330) for n in (-130, 0, 130)], float)
photos = []
for i, c in C.items():
    z = c.z(box)
    u = c.px(np.array([[-2.6, 265.0, 0], [57.2, 234.6, 0]]))
    zz = c.z(np.array([[-2.6, 265.0, 0], [57.2, 234.6, 0]]))
    r = np.linalg.norm(c.C - np.array([27, 250, 0]))
    if zz.min() < 40 or r > 1080:
        continue
    inn = (u[:, 0] > -300) & (u[:, 0] < 3324) & (u[:, 1] > -300) & (u[:, 1] < 4332)
    if inn.sum() < 1:
        continue
    photos.append(i)
if tag == "A":
    # track A has 200 photos: all close ones, every second one of the others
    photos = [i for i in photos if int(i) >= 167 or int(i) % 2 == 1]
print(tag, len(photos), "photos")
if part < 0:
    print(" ".join(photos))
    sys.exit()
t0 = time.time()
clahe = cv2.createCLAHE(2.0, (8, 8))
os.makedirs(FOLDER + "ft", exist_ok=True)
for k, i in enumerate(photos):
    if k % nparts != part or os.path.exists(FOLDER + f"ft/{tag}{i}.npz"):
        continue
    if time.time() - t0 > 52:
        print("time")
        break
    c = C[i]
    r = np.linalg.norm(c.C - np.array([27, 250, 0]))
    im = read_photo(c)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    sc = 0.5 if r < 420 else 1.0
    if sc < 1:
        g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    zb = c.z(box)
    ub = c.px(box[zb > 40]) * sc
    x0, y0 = np.maximum(ub.min(0) - 60, 0).astype(int)
    x1, y1 = np.minimum(ub.max(0) + 60, [g.shape[1], g.shape[0]]).astype(int)
    mask = np.zeros(g.shape, np.uint8)
    mask[y0:y1, x0:x1] = 255
    g = clahe.apply(g)
    if sc == 1.0:
        # full resolution inside the box, whole picture at half size outside
        s1 = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.012, edgeThreshold=12)
        k1, d1 = s1.detectAndCompute(g[y0:y1, x0:x1], None)
        p1 = np.array([q.pt for q in k1]) + [x0, y0]
        z1 = np.array([q.size for q in k1])
    else:
        s1 = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.012, edgeThreshold=12)
        k1, d1 = s1.detectAndCompute(g, mask)
        p1 = np.array([q.pt for q in k1])
        z1 = np.array([q.size for q in k1])
    p = (p1 + 0.5) / sc - 0.5
    z = z1 / sc
    d = np.sqrt(d1 / np.maximum(np.abs(d1).sum(1, keepdims=True), 1e-6))
    np.savez_compressed(
        FOLDER + f"ft/{tag}{i}.npz",
        p=p.astype(np.float32),
        z=z.astype(np.float32),
        d=(d * 512).clip(0, 255).astype(np.uint8),
    )
    print(tag, i, len(p), f"{time.time() - t0:.0f}s", flush=True)
