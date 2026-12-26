# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""One reference picture of the underside of each car, and the outline of its flat metal base, read by hand.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/base_outline.py

Input   underside_C1.*, underside_C2.* (private): each car is turned in the hand under the camera, seen from below
Output  work/car/ref_c1.png, ref_c2.png, poly_c1.npy, poly_c2.npy
Time    some seconds
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()


FOLDER = "car"
# name of the car, clip, number of the picture
for n, f, i in (("c1", "underside_C1", 1856), ("c2", "underside_C2", 2428)):
    cap = cv2.VideoCapture(private_file(f))
    cap.set(1, i)
    im = cap.retrieve()[1] if cap.grab() else None
    cv2.imwrite(f"{FOLDER}/ref_{n}.png", im)
    print(n, im.shape, cap.get(7))


np.save(
    "car/poly_c1.npy",
    np.array(
        [
            (485, 300),
            (655, 300),
            (672, 500),
            (715, 500),
            (742, 555),
            (740, 868),
            (655, 890),
            (655, 1015),
            (470, 1015),
            (468, 880),
            (492, 845),
            (500, 830),
            (520, 600),
            (495, 500),
            (480, 300),
        ]
    ),
)
np.save(
    "car/poly_c2.npy",
    np.array(
        [
            (445, 262),
            (630, 262),
            (645, 445),
            (690, 452),
            (718, 505),
            (716, 835),
            (640, 855),
            (640, 1000),
            (440, 1000),
            (435, 850),
            (455, 812),
            (492, 800),
            (495, 560),
            (470, 450),
            (445, 440),
        ]
    ),
)
