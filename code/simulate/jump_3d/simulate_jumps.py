# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""Simulates many jumps over jump 3, each with its own small random launch errors, and writes results and motion.

    uv run code/simulate/jump_3d/simulate_jumps.py --processes 4
        the 1,000 jumps of data/simulated_1000_jumps.*: every jump has its own speed, evenly spread from 0.80 to
        1.04 m/s, and its own launch errors. The car is number 12 of the 14 that match the films
    uv run code/simulate/jump_3d/simulate_jumps.py --speeds 0.92 --jumps 15 --car test
        15 jumps at one speed, with the car of ../test_case.md

Input    ../jump_2d/results/chosen_sets.json (the 14 cars). Launch errors: launch_errors() below
Output   simulated_jumps.csv: one row per jump. simulated_jumps.npz: the motion, 480 poses per second for 0.55 s.
         ../load_jumps.py explains and reads the .npz. Both go to out/simulate/ unless --out says otherwise
Time     2 to 3 s of computing time per jump, most of it for the motion after the landing. 1,000 jumps took 5.5 minutes
         with 9 processes on an Apple M3 Max

Why car 12: slow cars fail with it, as on film. Of its 331 jumps below 0.88 m/s 1 got past, below 0.90 m/s 10 of 415.
The car of the test case is different: at 0.80 to 0.84 m/s it scrapes over the edge on its belly.

The launch errors come from a fixed random seed, so everybody simulates the same cars. A jump close to the limit is
decided by tiny differences: on another kind of processor single jumps may end differently.
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import track_and_car
from one_jump import one_jump, simulate
from stepper import QZ, TIME, X

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from load_jumps import save_jumps, summary  # noqa: E402

SLOWEST, FASTEST = 800, 1040  # mm/s
JUMPS = 1000
CAR = "12"
SEED = 11
TIME_STEP = 2e-5  # s
FRAMES = np.arange(0, 0.55, 1 / 480)  # s, times of the recorded poses


def touches_wall(offset, heading):
    """Does one of the four wheels of the car touch a side wall of the ramp of the toy at the start?"""
    scene, a = track_and_car, np.radians(heading)
    for x in (scene.WHEEL_RADIUS, -scene.WHEELBASE - scene.WHEEL_RADIUS):  # front and rear end of the wheels
        ahead = scene.WHEELBASE - scene.COM_X + x
        aside = abs(offset + ahead * np.sin(a)) + scene.WIDTH_OVER_WHEELS / 2 * np.cos(a)
        ramp = np.array(scene.TOY_RAMP)
        if aside > np.interp(scene.START_X + x, ramp[:, 0], ramp[:, 1]) - 0.05:
            return True
    return False


def launch_errors(n, toy_walls=False, seed=SEED):
    """n sets of launch errors. How far real cars scatter was not measured, the widths are assumptions.

    offset: evenly spread, up to 2.5 mm
    heading, sideways_speed, steer: bell curves with 0.7 degrees, 20 mm/s and 0.4 degrees
    Cars turned by more than 1.5 degrees, or touching a side wall at the start, are drawn again. The channel of the test
    case leaves 3 mm on each side, the ramp of the toy 1.4 mm at its edge."""
    random = np.random.default_rng(seed)
    errors = []
    while len(errors) < n:
        e = dict(
            offset=random.uniform(-2.5, 2.5),
            heading=random.normal(0, 0.7),
            sideways_speed=random.normal(0, 20),
            steer=random.normal(0, 0.4),
        )
        a = np.radians(abs(e["heading"]))
        if toy_walls:
            free = not touches_wall(e["offset"], e["heading"])
        else:  # the front corner, 27 mm ahead of and 16 mm beside the centre, stays 0.05 mm off the wall at 19 mm
            free = abs(e["offset"]) + 27 * np.sin(a) + 16 * np.cos(a) < 18.95
        if abs(e["heading"]) < 1.5 and free:
            errors.append({name: round(float(value), 4) for name, value in e.items()})
    return errors


def choose_car(name):
    """every process has to do this before its first jump"""
    global car_settings
    car_settings = {} if name == "test" else track_and_car.use_car(int(name))


def job(speed_and_errors):
    """one jump, calculated twice: first until it is decided, then for 0.55 s to record the motion in any case"""
    speed, errors = speed_and_errors
    changes = {**car_settings, **errors, "time_step": TIME_STEP}
    verdict = one_jump(speed, every=10, **changes)
    _, log = simulate(speed, every=50, calm=0.5, longest=0.55, **changes)
    # The log ends early if the car is at rest, at the end of the road, or has fallen below a height of 150 mm.
    # From then on the last pose is repeated: a fallen car hangs in the air
    pose = np.stack([np.interp(FRAMES, log[:, TIME], log[:, c]) for c in range(X, QZ + 1)], axis=1)
    return verdict["result"], verdict["how_it_failed"], log[-1, TIME], pose.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speeds", type=float, nargs="+", help="fixed speeds in m/s, instead of one for every jump")
    parser.add_argument("--jumps", type=int, default=JUMPS, help="how many; with --speeds: how many for each speed")
    parser.add_argument("--car", default=CAR, help="1 to 14: a car of the 2D study; test: the car of ../test_case.md")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--out", type=Path, default=HERE.parents[2] / "out" / "simulate")
    options = parser.parse_args()

    choose_car(options.car)
    errors = launch_errors(options.jumps, toy_walls=options.car != "test")
    if options.speeds:
        jobs = [(round(1000 * v), e) for v in options.speeds for e in errors]
    else:
        jobs = [(round(v), e) for v, e in zip(np.linspace(SLOWEST, FASTEST, options.jumps).tolist(), errors)]
    started, answers = time.time(), []
    with ProcessPoolExecutor(options.processes, initializer=choose_car, initargs=(options.car,)) as pool:
        for answer in pool.map(job, jobs):
            answers.append(answer)
            if len(answers) % 50 == 0:
                print(f"{len(answers)} of {len(jobs)} jumps after {time.time() - started:.0f} s", flush=True)
    results, how_failed, ends, poses = zip(*answers)

    options.out.mkdir(parents=True, exist_ok=True)
    with open(options.out / "simulated_jumps.csv", "w", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(
            "speed_edge_jump_3_m_s number result how_it_failed offset_mm heading_deg sideways_mm_s steer_deg".split()
        )
        for i, (v, e) in enumerate(jobs):
            table.writerow([f"{v / 1000:.3f}", i % len(errors) + 1, results[i], how_failed[i], *e.values()])
    save_jumps(
        options.out / "simulated_jumps.npz",
        time_s=FRAMES,
        pose=np.array(poses),
        speed_mm_s=[v for v, _ in jobs],
        number=[i % len(errors) + 1 for i in range(len(jobs))],
        got_past=[r == "got past" for r in results],
        end_s=ends,
    )
    for line in summary([v for v, _ in jobs], [r == "got past" for r in results]):
        print(line)
    print(f"{len(jobs)} jumps in {time.time() - started:.0f} s, written to {options.out}")


if __name__ == "__main__":
    main()
