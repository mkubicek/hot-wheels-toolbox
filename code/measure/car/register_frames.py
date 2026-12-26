# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Maps every n-th picture of an underside clip onto the reference picture by the flat metal base (SIFT and RANSAC).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/register_frames.py c1|c2 <n> <part> <parts>

The published run used every 8th picture: c1 8 0 1 and c2 8 0 1, or the same in several parts side by side.

Input   the two underside clips (private), work/car/ref_<car>.png, poly_<car>.npy (base_outline.py)
Output  work/car/reg_<car>_<part>.json: one map (homography) for every picture and how many points agree
Time    about 1 minute for both clips with 4 processes
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()


cv2.setNumThreads(2)
FOLDER = "car"
CLIP = dict(c1="underside_C1", c2="underside_C2")


def grey(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(3.0, (8, 8)).apply(g)


def match(d1, k1, d2, k2, th=0.75):
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    m = [a for a, b in m if a.distance < th * b.distance]
    if len(m) < 12:
        return None, 0, 0
    a = np.float32([k1[q.queryIdx].pt for q in m])
    b = np.float32([k2[q.trainIdx].pt for q in m])
    H, ok = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.0, maxIters=5000, confidence=0.999)
    return H, (0 if ok is None else int(ok.sum())), len(m)


if __name__ == "__main__":
    n = sys.argv[1]
    step = int(sys.argv[2])
    part, parts = int(sys.argv[3]), int(sys.argv[4])
    cap = cv2.VideoCapture(private_file(CLIP[n]))
    N = int(cap.get(7))
    sift = cv2.SIFT_create(3000, contrastThreshold=0.02)
    ref = cv2.imread(f"{FOLDER}/ref_{n}.png")
    mask = np.zeros(ref.shape[:2], np.uint8)
    poly = np.load(f"{FOLDER}/poly_{n}.npy")
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
    kr, dr = sift.detectAndCompute(grey(ref), mask)
    out = []
    lo, hi = N * part // parts, N * (part + 1) // parts
    cap.set(1, lo)
    for i in range(lo, hi):
        if not cap.grab():
            break
        if i % step:
            continue
        im = cap.retrieve()[1]
        k, d = sift.detectAndCompute(grey(im), None)
        H, ok, m = match(d, k, dr, kr)
        out.append(dict(i=i, ok=ok, m=m, H=None if H is None else H.tolist()))
    json.dump(out, open(f"{FOLDER}/reg_{n}_{part}.json", "w"))
    print(n, part, len(out), "frames, inliers median", np.median([o["ok"] for o in out]))
