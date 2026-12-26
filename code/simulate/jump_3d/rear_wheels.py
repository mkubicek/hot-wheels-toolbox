# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""How do the 1,000 simulated jumps fail? Counts the cars with a rear wheel that sinks below the landing over the gap.

    uv run code/simulate/jump_3d/rear_wheels.py

Input    data/simulated_1000_jumps.csv and .npz, car 12 from ../jump_2d/results/chosen_sets.json
Output   on the screen: per kind of failure and per range of speed the number of cars with a rear wheel that sinks below
         the road of the landing before the middle of the wheel has reached its edge. Then how many did so by more than
         1 mm, how many with both rear wheels, and the height of the lower wheel in the middle of the group
Time     2 s
"""

import csv
import sys
from pathlib import Path

import numpy as np
import track_and_car

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from load_jumps import load_jumps, rotation_matrices  # noqa: E402


def lowest_over_gap(pose):
    """Per jump: lowest height of both rear wheels above the landing in mm while they are over the gap, first the lower
    wheel, then the other one. A wheel is a cylinder that leans with the car."""
    car, axes = track_and_car, rotation_matrices(pose)
    nose, roof, side = axes[..., 0], axes[..., 1], axes[..., 2]
    axle = pose[..., :3] - car.COM_X * nose + (car.WHEEL_RADIUS - car.COM_Y) * roof
    lean = np.abs(side[..., 1])  # sine of the angle between axle and floor
    down = car.WHEEL_RADIUS * np.sqrt(1 - lean**2) + car.WHEEL_WIDTH / 2 * lean  # from the middle to the lowest point
    lowest = []
    for middle in (axle + car.WHEEL_Z * side, axle - car.WHEEL_Z * side):
        height = middle[..., 1] - down - (car.RAMP_HEIGHT - car.DROP)
        over_gap = (middle[..., 0] > 0) & (middle[..., 0] < car.GAP)
        lowest.append(np.where(over_gap, height, np.inf).min(axis=1))
    return np.sort(lowest, axis=0)


def main():
    track_and_car.use_car(12)
    jumps = load_jumps()
    with open(HERE.parents[2] / "data" / "simulated_1000_jumps.csv", newline="") as file:
        how = np.array([row["how_it_failed"] or "got past" for row in csv.DictReader(file)])
    past, speed, (lower, other) = how == "got past", jumps["speed_mm_s"], lowest_over_gap(jumps["pose"])
    groups = {"all that failed": ~past, **{name: how == name for name in sorted(set(how) - {"got past"})}}
    groups["got past"] = past
    groups["failed, 0.85 to 0.91 m/s"] = ~past & (speed >= 850) & (speed < 910)
    groups["got past, from 0.96 m/s up"] = past & (speed >= 960)
    print("group: cars with a rear wheel below the landing over the gap, by more than 1 mm, with both rear wheels,")
    print("       height of the lower wheel in the middle of the group")
    for name, group in groups.items():
        one, deep, both = (lower[group] < 0).sum(), (lower[group] < -1).sum(), (other[group] < 0).sum()
        print(f"{name}: {one} of {group.sum()}, {deep}, {both}, {np.median(lower[group]):+.1f} mm")


if __name__ == "__main__":
    main()
