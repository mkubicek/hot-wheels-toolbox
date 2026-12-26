# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Colour of the picture along the whole route, picture by picture, for every launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/speed_curves/route_strips.py 0 89

Input   the four launch clips (private; ffmpeg reads them), data/render/typical_run_B.csv for the route. The two
        numbers: first launch, last launch + 1.
Output  work/speed_curves/route.npz; work/speed_curves/st/<launch>.npz: v[real picture, 3 sideways places, place on
        the route, colour]. Takes some minutes.
"""

import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import clip_file, go_to_work_folder

go_to_work_folder()

from speed_curves.cameras_and_route import launches, to_pixels, typical_run

cv2.setNumThreads(1)
time, place, position, up = typical_run("B")
moving = np.r_[True, np.diff(place) > 1e-3]
s = np.arange(0, place[-1], 2.0)
along = lambda a: np.stack([np.interp(s, place[moving], a[moving][:, j]) for j in range(3)], -1)
MIDDLE_OF_CAR = along(position) + 9 * along(up)  # 9 mm above the road
BEFORE, AFTER = 1.6, 18.0  # seconds of the video around the start of a launch
X0, Y0, W, H = 180, 0, 1460, 990  # part of the picture that is read, at half size


def read_one_launch(launch):
    uv = (to_pixels(launch["clip"], MIDDLE_OF_CAR) - [X0, Y0]).astype(np.float32)
    # three lines 8 pixels apart, so that a car on the outer wall is seen as well
    d = np.gradient(to_pixels(launch["clip"], MIDDLE_OF_CAR), axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    normal = np.c_[-d[:, 1], d[:, 0]]
    sideways = np.array([-8, 0, 8.0])
    grid = ((uv[None] + sideways[:, None, None] * normal[None]) / 2 - 0.25).astype(np.float32)
    w, h = W // 2, H // 2
    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-ss", f"{launch['start'] - BEFORE:.3f}", "-i", clip_file(launch["clip"])]
        + ["-t", f"{BEFORE + AFTER}", "-vf", f"crop={W}:{H}:{X0}:{Y0},scale={w}:{h}:flags=area"]
        + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
    )
    strips, change = [], []
    before = None
    while True:
        raw = reader.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        picture = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        small = picture[::3, ::3].astype(np.int16)
        if before is not None:
            change.append(np.abs(small - before).mean())
        before = small
        strips.append(cv2.remap(cv2.blur(picture, (3, 3)), grid[..., 0], grid[..., 1], cv2.INTER_LINEAR))
    strips, change = np.array(strips), np.array(change)
    # every fifth picture is a repeat: the one of the five positions with the smallest change
    five = min(range(5), key=lambda r: change[r::5].mean())
    repeat = np.zeros(len(strips), bool)
    repeat[1:][five::5] = True
    others = np.mean([change[r::5].mean() for r in range(5) if r != five])
    name = f"{launch['clip']}_{launch['car']}_{launch['i']:02d}"
    np.savez_compressed(
        f"speed_curves/st/{name}.npz", v=strips[~repeat], k=np.where(~repeat)[0], q=change[five::5].mean() / others
    )
    return name, len(strips), (~repeat).sum(), round(float(change[five::5].mean() / others), 3)


if __name__ == "__main__":
    np.savez("speed_curves/route.npz", s=s, P=along(position), U=along(up))
    first, last = [int(x) for x in sys.argv[1:3]]
    with Pool(2) as pool:
        for r in pool.imap_unordered(read_one_launch, launches()[first:last]):
            print(*r, flush=True)
