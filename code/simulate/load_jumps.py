# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2"]
# ///
"""Reads and writes the motion of simulated jumps in a small file. Needs only NumPy.

    from load_jumps import load_jumps
    jumps = load_jumps()                        # data/simulated_1000_jumps.npz
    jumps["pose"][5, 100]                       # jump 6 of the file at jumps["time_s"][100]: x, y, z, qw, qx, qy, qz
    rotation_matrices(jumps["pose"][5])         # its attitude as 3 x 3 matrices, one per time

    uv run code/simulate/load_jumps.py          prints what is in the file, less than a second

Input    data/simulated_1000_jumps.npz or a file written by jump_3d/simulate_jumps.py
Output   a dictionary with the same names as data/simulated_jumps.npz (time_s, pose, speed_mm_s, got_past), and
         number (1, 2, ... as in the table) and end_s (after this time the last pose is repeated)

x, y, z is the place of the centre of mass in mm: x in driving direction from the edge of the ramp, y up, z towards the
tall side wall. The quaternion turns the car from "nose towards x, roof towards y".
"""

import sys
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parents[2] / "data" / "simulated_1000_jumps.npz"
STEPS_PER_MM = 50  # places are stored as whole numbers of 0.02 mm
STEPS_PER_ONE = 32767  # parts of the quaternion, which lie between -1 and 1


def save_jumps(path, time_s, pose, speed_mm_s, number, got_past, end_s):
    pose = np.asarray(pose, float)
    np.savez_compressed(
        path,
        time_s=np.asarray(time_s, np.float64),
        place_fiftieth_mm=np.rint(pose[..., :3] * STEPS_PER_MM).astype(np.int16),
        quaternion_32767=np.rint(pose[..., 3:] * STEPS_PER_ONE).astype(np.int16),
        speed_mm_s=np.asarray(speed_mm_s, np.int16),
        number=np.asarray(number, np.int16),
        got_past=np.asarray(got_past, bool),
        end_s=np.asarray(end_s, np.float32),
    )


def load_jumps(path=FILE):
    with np.load(path) as file:
        place = file["place_fiftieth_mm"].astype(np.float32) / STEPS_PER_MM
        quaternion = file["quaternion_32767"].astype(np.float32)
        quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
        jumps = {name: file[name] for name in ("time_s", "speed_mm_s", "number", "got_past", "end_s")}
    return {**jumps, "pose": np.concatenate([place, quaternion], axis=-1)}


def summary(speed_mm_s, got_past, step=20):
    """how many got past, one line for every step of 0.02 m/s"""
    speed, got_past = np.asarray(speed_mm_s), np.asarray(got_past)
    lines = []
    for low in range(int(speed.min()) // step * step, int(speed.max()) + 1, step):
        here = (speed >= low) & (speed < low + step)
        if here.any():
            lines.append(f"{low / 1000:.2f} to {(low + step) / 1000:.2f} m/s: {got_past[here].sum()} of {here.sum()}")
    return lines


def rotation_matrices(pose):
    """columns of each matrix: directions of the car's nose, roof and side (z)"""
    w, x, y, z = np.moveaxis(np.asarray(pose, float)[..., 3:], -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


if __name__ == "__main__":
    data = load_jumps(sys.argv[1] if len(sys.argv) > 1 else FILE)
    print(f"{len(data['pose'])} jumps, {len(data['time_s'])} poses each, one every {1000 * data['time_s'][1]:.2f} ms")
    print("\n".join(["got past:", *summary(data["speed_mm_s"], data["got_past"])]))
