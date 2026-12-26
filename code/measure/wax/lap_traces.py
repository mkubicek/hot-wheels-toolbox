# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Change of the picture along the route for every run, over the whole lap: the car shows up as a bright line.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/lap_traces.py 0 1

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz, cam_before.json, cam_after.json,
        data/render/typical_run_B.csv. The two numbers: this worker, number of workers (0 1 = do all runs).
Output  work/wax/sm/<run>.npz: S[place on the route, real picture]. Takes 1 to 3 minutes.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()

from wax.clip_reader import PICTURES, RUN_SECONDS
from wax.model_and_route import typical_run

cv2.setNumThreads(1)

run = typical_run()
p, u, s = run["p"], run["u"], run["s"]
g = np.arange(0, s[-1], 4.0)
i = np.unique(s, return_index=True)[1]
P = np.stack([np.interp(g, s[i], p[i, q]) for q in range(3)], 1)
U = np.stack([np.interp(g, s[i], u[i, q]) for q in range(3)], 1)
U /= np.linalg.norm(U, axis=1)[:, None]
cameras = [json.load(open(f"wax/cam_{n}.json")) for n in ("before", "after")]


def to_pixels(cameras, P):
    q = np.array(cameras["p"])
    Y = P @ Ro.from_rotvec(q[:3]).as_matrix().T + q[3:6]
    a = Y[:, :2] / Y[:, 2:]
    r = (a**2).sum(1)
    return a * (1 + cameras["k"] * r)[:, None] * cameras["f"] + [540, 960]


clk = np.load("wax/clock.npz")
real, clock = clk["real"], clk["clk"]
H, W = 750, 540
os.makedirs("wax/sm", exist_ok=True)
if __name__ == "__main__":
    w, n = int(sys.argv[1]), int(sys.argv[2])
    for j in range(w, len(RUN_SECONDS), n):
        if os.path.exists(f"wax/sm/{j:02d}.npz"):
            continue
        a = int((RUN_SECONDS[j] - 1.2) * 30)
        N = int(17.5 * 30)
        a = min(a, PICTURES - N - 1)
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
                f"crop=1080:1500:0:0,scale={W}:{H}:flags=area",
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
        # the empty track
        bg = np.median(v[::9], 0).astype(np.uint8)
        # 7 mm above the road; run 11 and later are after the wax
        X = to_pixels(cameras[int(j > 10)], P + U * 7.0) / 2 - 0.25
        mx, my = X[:, 0].astype(np.float32)[None], X[:, 1].astype(np.float32)[None]
        Q = np.zeros((len(P), len(v)), np.float32)
        for t in range(len(v)):
            d = cv2.absdiff(v[t], bg).max(2)
            d = cv2.GaussianBlur(d, (0, 0), 2.0).astype(np.float32)
            Q[:, t] = cv2.remap(d, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
        np.savez_compressed(f"wax/sm/{j:02d}.npz", S=Q, k=k, g=g, a=a)
    print(w, "done")
