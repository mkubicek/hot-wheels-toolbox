# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""One quiet picture of the track for every run, taken while the car is out of the way.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/still_per_run.py 0 34

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz. The two numbers: first run, last run
        + 1.
Output  work/wax_second/timer/still/s<run>.png. About 1 minute.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax_second.run_pictures import FOLDER, run_pictures

crop = (300, 40, 1080, 1400)
for r in range(int(sys.argv[1]), int(sys.argv[2])):
    # run 14 was slow, in run 11 a hand came into the picture later
    c0 = 132 if r == 14 else (150 if r == 11 else 114)
    v, b = run_pictures(r, c0, c0 + 14, crop)
    m = np.median(v, axis=0).astype(np.uint8)
    cv2.imwrite(FOLDER + f"still/s{r:02d}.png", m)
    print(r, end=" ", flush=True)
