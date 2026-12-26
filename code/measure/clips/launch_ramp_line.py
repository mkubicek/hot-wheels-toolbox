# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Driving line on the launch ramp through six points that were read by hand from the 3D model.

Needs no private data, JFD12_PRIVATE may be an empty folder.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/launch_ramp_line.py

Output  work/photos/ramp.npy
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


POINTS = np.array(
    [
        [-37.5, 58.5, 64.8],
        [-47.9, 70.5, 45.8],
        [-57.2, 85.5, 26.8],
        [-65.9, 102.1, 10.5],
        [-74.5, 121.1, -6.2],
        [-82.5, 139.4, -19.9],
    ]
)
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(POINTS, axis=0), axis=1))]
c = [np.polyfit(s, POINTS[:, k], 2) for k in range(3)]
x = np.arange(-4, s[-1] + 6, 1.5)
line = np.c_[[np.polyval(q, x) for q in c]].T
print(
    "ramp length used %.0f mm, fit error %.1f mm"
    % (x[-1] - x[0], np.abs(np.c_[[np.polyval(q, s) for q in c]].T - POINTS).max())
)
np.save("photos/ramp.npy", line)
