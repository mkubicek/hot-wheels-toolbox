# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Finds the same marks on the metal bases of both cars. Both are castings from the same mould.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/match_cars.py

Input   work/car/ref_c1.png, ref_c2.png, poly_c1.npy, poly_c2.npy (base_outline.py)
Output  work/car/refmatch.npz: the map from the reference picture of C2 to that of C1
Time    about 2 seconds
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


cv2.setNumThreads(0)
FOLDER = "car/"


def match_reference_pictures():
    a, b = [cv2.imread(FOLDER + f"ref_{n}.png") for n in ("c1", "c2")]
    cl = cv2.createCLAHE(3.0, (8, 8))
    g = [cl.apply(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)) for q in (a, b)]
    M = []
    for n, q in (("c1", a), ("c2", b)):
        m = np.zeros(q.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.load(FOLDER + f"poly_{n}.npy").astype(np.int32)], 255)
        M.append(m)
    s = cv2.SIFT_create(8000, contrastThreshold=0.008)
    (k1, d1), (k2, d2) = [s.detectAndCompute(x, m) for x, m in zip(g, M)]
    m = [p for p, q in cv2.BFMatcher().knnMatch(d2, d1, k=2) if p.distance < 0.78 * q.distance]
    p2 = np.float32([k2[q.queryIdx].pt for q in m])
    p1 = np.float32([k1[q.trainIdx].pt for q in m])
    H, ok = cv2.findHomography(p2, p1, cv2.USAC_MAGSAC, 3.0, maxIters=20000, confidence=0.9999)
    ok = ok.ravel() > 0
    e = np.linalg.norm(cv2.perspectiveTransform(p2[None], H)[0] - p1, axis=1)[ok]
    return H, p1[ok], p2[ok], e


if __name__ == "__main__":
    H21, p1, p2, e = match_reference_pictures()
    print(
        "C2 ref -> C1 ref: %d inliers, rms %.2f px; spread x %.0f..%.0f y %.0f..%.0f"
        % (len(p1), np.sqrt((e**2).mean()), p1[:, 0].min(), p1[:, 0].max(), p1[:, 1].min(), p1[:, 1].max())
    )
    np.savez(FOLDER + "refmatch.npz", H=H21, p1=p1, p2=p2)
