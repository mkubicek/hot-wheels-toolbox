# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Aligns the reference pictures of both cars exactly, by the edges of the whole base plate.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/align_cars.py

Input   work/car/ref_c1.png, ref_c2.png, refmatch.npz (match_cars.py)
Output  work/car/H12.npy. The stretch of the map shows that both bases have the same size.
Time    about 30 seconds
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
np.set_printoptions(precision=5, suppress=True)
a, b = [cv2.imread(FOLDER + f"ref_{n}.png") for n in ("c1", "c2")]
z = np.load(FOLDER + "refmatch.npz")
H = np.linalg.inv(z["H"])  # C1 ref -> C2 ref


def edge_strength(im, s):
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), s)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    m = np.hypot(x, y)
    return np.minimum(m, np.percentile(m[200:1100, 350:750], 97))


# plate area in C1 without fingers (C1: left side; C2: left side further down)
PLATE_C1 = np.array(
    [
        (482, 380),
        (655, 380),
        (672, 496),
        (715, 496),
        (742, 560),
        (706, 850),
        (660, 880),
        (657, 1015),
        (470, 1015),
        (468, 880),
        (490, 850),
        (515, 830),
        (512, 560),
        (470, 500),
        (470, 440),
    ],
    np.int32,
)
m = np.zeros(a.shape[:2], np.uint8)
cv2.fillPoly(m, [PLATE_C1], 255)
PLATE_C2 = np.array(
    [
        (440, 335),
        (620, 335),
        (640, 440),
        (690, 445),
        (718, 505),
        (690, 830),
        (645, 850),
        (640, 1000),
        (440, 1000),
        (430, 850),
        (450, 815),
        (505, 800),
        (505, 560),
        (440, 490),
        (432, 440),
    ],
    np.int32,
)
m2 = np.zeros(b.shape[:2], np.uint8)
cv2.fillPoly(m2, [PLATE_C2], 255)
m2w = cv2.warpPerspective(m2, np.linalg.inv(H), (a.shape[1], a.shape[0]))
M = cv2.bitwise_and(m, (m2w > 0).astype(np.uint8) * 255)
X = H.astype(np.float32) / np.float32(H[2, 2])
for s in (6, 4, 2.5, 1.5):
    cc, X = cv2.findTransformECC(
        edge_strength(a, s),
        edge_strength(b, s),
        X,
        cv2.MOTION_HOMOGRAPHY,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7),
        M,
        5,
    )
    print("blur", s, "correlation %.4f" % cc)
H12 = X.astype(float)
c = np.array([570.0, 650.0])
d = 5
f = lambda p: cv2.perspectiveTransform(np.array(p, float)[None], H12)[0]
J = (f([c + [d, 0], c + [0, d]]) - f([c - [d, 0], c - [0, d]])).T / 2 / d
U, s, Vt = np.linalg.svd(J)
print(
    "C1->C2 stretch %.4f %.4f ratio %.4f, direction of larger in C1 %.0f deg"
    % (s[0], s[1], s[0] / s[1], np.degrees(np.arctan2(Vt[0, 1], Vt[0, 0]))),
    "\n",
    H12,
)
np.save(FOLDER + "H12.npy", H12)
