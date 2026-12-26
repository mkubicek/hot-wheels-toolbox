# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""The same along the upper bend, in full size and at three heights above the road (7, 14 and 20 mm).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/bend_traces.py 0 1

Input   as lap_traces.py. The two numbers: this worker, number of workers (0 1 = do all runs).
Output  work/wax/bd/<run>.npz: S[height, place on the route, real picture]. Takes 1 to 2 minutes.
"""

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()

from wax.clip_reader import RUN_SECONDS
from wax.lap_traces import cameras, clock, p, real, s, to_pixels, u

cv2.setNumThreads(1)

HEIGHTS = (7.0, 14.0, 20.0)
# part of the picture with the upper bend
X0, Y0, X1, Y1 = 520, 400, 1080, 800
i = np.unique(s, return_index=True)[1]
g = np.arange(1480, 2560, 3.0)
P = np.stack([np.interp(g, s[i], p[i, q]) for q in range(3)], 1)
U = np.stack([np.interp(g, s[i], u[i, q]) for q in range(3)], 1)
U /= np.linalg.norm(U, axis=1)[:, None]
# nine points around every place, 4 pixels apart
o = np.array([(a, b) for a in (-4, 0, 4) for b in (-4, 0, 4)], np.float32)
if __name__ == "__main__":
    os.makedirs("wax/bd", exist_ok=True)
    w, n = int(sys.argv[1]), int(sys.argv[2])
    W, H = X1 - X0, Y1 - Y0
    for j in range(w, len(RUN_SECONDS), n):
        a = int((RUN_SECONDS[j] + 0.3) * 30)
        N = int(6.2 * 30)
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{(a - 0.5) / 30:.5f}",
                "-i",
                private_file("wax_clip"),
                "-frames:v",
                str(N),
                "-fps_mode",
                "passthrough",
                "-vf",
                f"crop={W}:{H}:{X0}:{Y0}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            capture_output=True,
        ).stdout
        v = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
        m = real[a : a + len(v)]
        k = clock[a : a + len(v)][m]
        v = v[m]
        bg = np.median(v[::3], 0).astype(np.float32)
        C = cameras[int(j > 10)]
        Q = np.zeros((3, len(P), len(v)), np.float32)
        for h, z in enumerate(HEIGHTS):
            q = to_pixels(C, P + U * z) - [X0 + 0.5, Y0 + 0.5]
            mp = (q[:, None] + o[None]).astype(np.float32)
            b = cv2.remap(bg, mp[:, :, 0], mp[:, :, 1], cv2.INTER_LINEAR)
            for t in range(len(v)):
                f = cv2.remap(v[t], mp[:, :, 0], mp[:, :, 1], cv2.INTER_LINEAR).astype(np.float32)
                Q[h, :, t] = np.abs(f - b).max(2).mean(1)
        np.savez_compressed(f"wax/bd/{j:02d}.npz", S=Q, k=k, g=g)
    print(w, len(v))
