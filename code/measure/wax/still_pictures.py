# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Two pictures of the empty track, one from before and one from after the wax.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/still_pictures.py

Input   the clip of the wax test (private; ffmpeg reads it)
Output  work/wax/still_before.png (at 200 s of the video), work/wax/still_after.png (at 483 s). Takes some seconds.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.clip_reader import pictures

for name, first in (("before", 6000), ("after", 14500)):
    still = np.median(pictures(first, 40)[::4], 0).astype(np.uint8)
    cv2.imwrite(f"wax/still_{name}.png", still)
    print(name, still.shape)
