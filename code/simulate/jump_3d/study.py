# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""What changes when the car starts a little off, or when a strip makes the landing edge longer: 3D jumps, case by case.

    uv run code/simulate/jump_3d/study.py centred                       4 cases, about 30 s of computing time
    uv run code/simulate/jump_3d/study.py launch --only "heading +1"    only the cases with these words in their name
    uv run code/simulate/jump_3d/study.py launch strip contact          71 cases, about 20 minutes
    uv run code/simulate/jump_3d/study.py scatter --processes 4         random launch errors, about 20 minutes
    uv run code/simulate/jump_3d/study.py roll_on                       how far do the cars roll? about 6 minutes
    uv run code/simulate/jump_3d/study.py roll_on --car 12              the same for the car of the 1,000 jumps

Input    nothing
Output   out/simulate/study_3d_<group>.csv and the same on the screen
         centred, launch, strip, contact: per case a letter for every speed from 600 to 1200 mm/s, every 10 mm/s
         (+ got past, s stuck, . fell), the speed that separates failing from passing with the fewest wrong letters, the
         number of wrong letters, and the speed from which every jump got past
         scatter: per kind of strip and speed the share of 24 jumps that got past, and the speeds at which 50% and 90%
         get past
         roll_on: per speed how many of 20 jumps count as got past, and how many of these cars reach the end of the
         road. "Got past" is decided early, when the car rolls calmly and faster than 250 mm/s. Here it is followed on.
         With --car the name of the file ends in _car_12
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import simulate_jumps
from one_jump import SPEEDS, always_past_from, limit_speed, one_jump, outcome_strings
from simulate_jumps import launch_errors

OUT = Path(__file__).resolve().parents[3] / "out" / "simulate"
FAST = dict(time_step=2e-5, every=10)  # twice as fast as the usual time step, changes one or two letters per row
NO_STRIP, STRIP = {}, dict(strip=12)

SCATTER_SPEEDS = np.arange(600, 1201, 20)
SCATTER_JUMPS = 24
ROLL_SPEEDS = (920, 940, 960, 980, 1000)
ROLL_JUMPS = 20


def cases(group):
    """name -> changes, see track_and_car.SETTINGS and track_and_car.start()"""
    found = {}
    both = (("no strip", NO_STRIP), ("strip 12", STRIP))
    if group == "centred":
        found = {
            "no strip": NO_STRIP,
            "strip 10": dict(strip=10, **FAST),
            "strip 12": STRIP,
            "strip 15": dict(strip=15, **FAST),
        }
    if group == "launch":
        for name, track in both:
            for side in (+1, -1):  # + = towards the tall wall
                for mm in (2, 2.98):  # 3 mm: the wheels touch the wall
                    found[f"{name}, {mm * side:+g} mm off centre"] = dict(track, offset=mm * side, **FAST)
                # both roads out of line by 1 mm, car along the wall: a front wheel meets the end of a lower wall
                shifted = dict(track, offset=4.0 * side, ramp_offset=1.02 * side, **FAST)
                found[f"{name}, {4 * side:+d} mm off centre, upper road shifted by 1 mm"] = shifted
                for degrees in (0.5, 1, 1.5, 2, 4):
                    found[f"{name}, heading {degrees * side:+g} degrees"] = dict(track, heading=degrees * side, **FAST)
                found[f"{name}, sideways {50 * side:+d} mm/s"] = dict(track, sideways_speed=50.0 * side, **FAST)
                for degrees in (1, 2):
                    found[f"{name}, front axle steers {degrees * side:+d} degrees"] = dict(
                        track, steer=1.0 * degrees * side
                    )
                found[f"{name}, front wheel at {side:+d} sits 0.5 mm too high"] = dict(track, lift=0.5, lift_side=side)
    if group == "strip":
        for width in (26, 30, 36):
            found[f"strip 12, {width} mm wide"] = dict(STRIP, strip_width=float(width), **FAST)
        for side in (+1, -1):
            found[f"strip 12, mounted {2 * side:+d} mm off centre"] = dict(STRIP, strip_offset=2.0 * side, **FAST)
            found[f"strip 12, turned by {3 * side:+d} degrees"] = dict(STRIP, strip_turn=3.0 * side, **FAST)
    if group == "contact":
        kinds = {
            "rebound 0.35": dict(contact_damping=0.41),
            "rebound 0.45": dict(contact_damping=0.297),
            "body friction 0.25": dict(body_friction=0.25),
            "body friction 0.45": dict(body_friction=0.45),
        }
        for name, track in both:
            for kind, change in kinds.items():
                for degrees in (0, 1):
                    found[f"{name}, {kind}, heading {degrees}"] = dict(track, heading=1.0 * degrees, **change, **FAST)
    return found


def study(group, only, processes):
    rows = []
    wanted = {name: changes for name, changes in cases(group).items() if only in name}
    for name, letters in outcome_strings(wanted, processes=processes).items():
        limit, wrong = limit_speed(letters)
        rows.append([name, letters, f"{limit:.0f}", wrong, always_past_from(letters)])
        print(f"{name:55s} {letters} {limit:5.0f} {wrong:2d} {always_past_from(letters)}")
    return ["case", "letters_600_to_1200_mm_s", "limit_mm_s", "wrong_letters", "always_past_from_mm_s"], rows


def rising(shares):
    """the closest curve that never falls (pool adjacent violators)"""
    blocks = [[s, 1] for s in shares]
    i = 0
    while i < len(blocks) - 1:
        (a, n), (b, m) = blocks[i], blocks[i + 1]
        if a > b + 1e-12:
            blocks[i : i + 2] = [[(a * n + b * m) / (n + m), n + m]]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[s] * n for s, n in blocks])


def speed_for(share, speeds, shares):
    """speed at which the rising curve reaches this share"""
    curve = rising(shares)
    if curve[-1] < share:
        return float("nan")
    i = int(np.argmax(curve >= share))
    if i == 0:
        return float(speeds[0])
    part = (share - curve[i - 1]) / (curve[i] - curve[i - 1])
    return float(speeds[i - 1] + part * (speeds[i] - speeds[i - 1]))


def scatter(only, processes):
    """the same 24 cars with small launch errors for every kind of strip and every speed"""
    strips = {"no strip": {}, "strip 10": dict(strip=10), "strip 12": dict(strip=12), "strip 15": dict(strip=15)}
    strips = {name: track for name, track in strips.items() if only in name}
    errors = launch_errors(SCATTER_JUMPS)
    jobs = {(name, i): dict(track, **e, **FAST) for name, track in strips.items() for i, e in enumerate(errors)}
    letters = outcome_strings(jobs, SCATTER_SPEEDS, processes)
    rows = []
    for name in strips:
        shares = np.mean([[c == "+" for c in letters[name, i]] for i in range(SCATTER_JUMPS)], axis=0)
        half, most = speed_for(0.5, SCATTER_SPEEDS, shares), speed_for(0.9, SCATTER_SPEEDS, shares)
        rows.append([name, f"{half:.0f}", f"{most:.0f}", *(f"{s:.2f}" for s in shares)])
        print(f"{name}: 50% get past at {half:.0f} mm/s, 90% at {most:.0f} mm/s")
    return ["track", "speed_50_percent_mm_s", "speed_90_percent_mm_s", *(f"share_{v}" for v in SCATTER_SPEEDS)], rows


def follow(job):
    """one jump: does it count as got past, and does this car reach the end of the road?"""
    speed, errors = job
    errors = {**simulate_jumps.car_settings, **errors}
    if one_jump(speed, **errors, **FAST)["result"] != "got past":
        return False, False
    # the same jump again, without the stop as soon as the car rolls calmly
    last = one_jump(speed, time_step=2e-5, every=50, calm=99.0, longest=3.0, **errors)
    return True, last["stopped"] == "end of road"


def roll_on(only, processes, car="test"):
    """the first cars of simulate_jumps.py, followed until they stand still or reach the end of the road, x = 440 mm"""
    speeds = [v for v in ROLL_SPEEDS if only in f"{v / 1000:.2f}"]
    jobs = [(v, errors) for v in speeds for errors in launch_errors(ROLL_JUMPS, toy_walls=car != "test")]
    rows = []
    with ProcessPoolExecutor(processes, initializer=simulate_jumps.choose_car, initargs=(car,)) as pool:
        answers = pool.map(follow, jobs)
        for v in speeds:
            past, end = np.sum([next(answers) for _ in range(ROLL_JUMPS)], axis=0)
            rows.append([f"{v / 1000:.2f}", ROLL_JUMPS, past, end])
            print(f"{v / 1000:.2f} m/s: {past} of {ROLL_JUMPS} got past, {end} reached the end of the road", flush=True)
    return ["speed_edge_jump_3_m_s", "jumps", "got_past", "reached_end_of_road"], rows


OTHERS = {"scatter": scatter, "roll_on": roll_on}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", choices=["centred", "launch", "strip", "contact", *OTHERS])
    parser.add_argument("--only", default="", metavar="TEXT", help="only cases with this text in their name")
    parser.add_argument("--car", default="test", help="only for roll_on: 1 to 14, a car of the 2D study")
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args()
    if options.car != "test" and options.groups != ["roll_on"]:
        parser.error("--car works with roll_on alone, the other groups belong to the test case")
    OUT.mkdir(parents=True, exist_ok=True)
    print("speeds of the letters:", SPEEDS[0], "to", SPEEDS[-1], "mm/s")
    for group in options.groups:
        calculate, name = OTHERS.get(group, partial(study, group)), group
        if options.car != "test":
            calculate, name = partial(roll_on, car=options.car), f"{group}_car_{options.car}"
        head, rows = calculate(options.only, options.processes)
        with open(OUT / f"study_3d_{name}.csv", "w", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows([head, *rows])


if __name__ == "__main__":
    main()
