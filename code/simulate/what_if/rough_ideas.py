# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""First, rough ranking of ideas for jump 3, and a look at jump 4. Not the simulation behind the results.

    uv run code/simulate/what_if/rough_ideas.py [ramp] [car] [jump_4] [--processes 2]

These tables were made early, to see which ideas are worth a closer look. The model (rough_model.py) is simple and its
speeds are not to be trusted. The better model of ../jump_2d/ gives the numbers of docs/RESULTS.md, 3.2, and there only
the strip, the lean and the gap were calculated again. None of the ideas was tried on a toy.

    ramp     a small wedge at the end of the ramp ("kick 2/30" = 2 mm high, 30 mm long), a plate that makes the ramp
             longer ("ramp + 6" mm) or the landing longer ("landing + 10" mm)
    car      other masses, wheelbases, wheels and contact values
    jump_4   the same car at the jump from the lower bend to the orange road, for three slopes and three gaps

Input    nothing
Output   out/simulate/rough_ideas_<table>.csv, and the tables on the screen. Each cell: how many mm behind the landing
         edge the rear axle comes down (below 0 = in the gap) / speed at the end in m/s / pitch at the landing in
         degrees nose down. * = the car fell or turned over
Time     10 to 20 s of computing time per table
"""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rough_model import CAR, summary

OUT = Path(__file__).resolve().parents[3] / "out" / "simulate"
PLATE = CAR["length"] ** 2 / 12 * 0.95  # gyration radius squared of the normal car

RAMP = {
    "as it is": {},
    "kick 0.5/20": dict(kick=0.5),
    "kick 1/20": dict(kick=1.0),
    "kick 1.5/20": dict(kick=1.5),
    "kick 2/20": dict(kick=2.0),
    "kick 2/30": dict(kick=2.0, kick_length=30.0),
    "kick 3/30": dict(kick=3.0, kick_length=30.0),
    "kick 3/45": dict(kick=3.0, kick_length=45.0),
    "kick 4/50": dict(kick=4.0, kick_length=50.0),
    "kick 1/20, ramp + 6": dict(kick=1.0, ramp_lip=6, ramp_lip_rise=0.3),
    "kick 2/30, ramp + 6": dict(kick=2.0, kick_length=30.0, ramp_lip=6, ramp_lip_rise=0.4),
    "kick 2/30, ramp + 6, landing + 10": dict(
        kick=2.0, kick_length=30.0, ramp_lip=6, ramp_lip_rise=0.4, landing_lip=10
    ),
}
# values of the car, values of the track
CARS = {
    "as it is": ({}, {}),
    "5 g at the tail": (dict(com_share=0.52 + 4.07 / 46.7, gyration_squared=498.8), {}),
    "3 g at each end": (dict(gyration_squared=513.0), {}),
    "3 g at the nose": (dict(com_share=0.52 - 2.4 / 46.7, gyration_squared=PLATE * 1.09), {}),
    "wheelbase 42, same body": (dict(wheelbase=42.0, front_overhang=16.5, rear_overhang=14.5), {}),
    "wheelbase 52, same body": (dict(wheelbase=52.0, front_overhang=11.5, rear_overhang=9.5), {}),
    "wheelbase 38, length 65": (dict(wheelbase=38.0, front_overhang=14.0, rear_overhang=13.0, length=65.0), {}),
    "wheelbase 50, length 80": (dict(wheelbase=50.0, front_overhang=16.0, rear_overhang=14.0, length=80.0), {}),
    "belly at 2 mm": (dict(belly_height=2.0), {}),
    "belly at 4.5 mm": (dict(belly_height=4.5, nose_height=6.0, tail_height=6.0), {}),
    "wheels with 5 mm radius": (dict(wheel_radius=5.0), {}),
    "bounce 0.05": ({}, dict(bounce=0.05)),
    "bounce 0.40": ({}, dict(bounce=0.40)),
    "friction 0.20": ({}, dict(friction=0.20)),
    "friction 0.60": ({}, dict(friction=0.60)),
    "centre of mass at 13 mm": (dict(com_height=13.0), {}),
    "centre of mass at 8 mm": (dict(com_height=8.0), {}),
}
JUMP_4_DROP, JUMP_4_LANDING_SLOPE = 38.5, 24.2  # mm, degrees


def jump_4(slope, gap):
    """track values of jump 4. slope = fall of the exit of the lower bend, mm per mm; gap in mm, level.
    The picture is turned until the exit is level. Gravity leans instead"""
    turned = math.atan(slope)
    return dict(
        ramp_end=0.0,
        ramp_height=200.0,
        landing_start=gap * math.cos(turned) + JUMP_4_DROP * math.sin(turned),
        landing_height=200.0 - (JUMP_4_DROP * math.cos(turned) - gap * math.sin(turned)),
        landing_slope=math.tan(math.radians(JUMP_4_LANDING_SLOPE) - turned),
        tilt=math.degrees(turned),
    )


def table(name):
    """speeds in m/s; row name -> (values of the car, values of the track, factor on the speed); time per jump"""
    if name == "ramp":
        rows = {row: ({}, track, 1.0) for row, track in RAMP.items()}
        return (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.0), rows, 0.46
    if name == "car":
        rows = {row: (car, track, 1.0) for row, (car, track) in CARS.items()}
        return (0.80, 0.84, 0.88, 0.92, 0.96), rows, 0.42
    rows = {}
    for slope, gap in ((0.12, 52.0), (0.20, 52.0), (0.29, 52.0), (0.20, 49.0), (0.20, 55.0)):
        # the speeds of this table are level speeds; the car drives down the slope
        rows[f"exit slope {slope:.2f}, gap {gap:.0f}"] = {}, jump_4(slope, gap), 1 / math.cos(math.atan(slope))
    return (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85), rows, 0.42


def one(job):
    speed, car, track, longest = job
    return summary(speed, car, track, longest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", nargs="*", metavar="TABLE", help="ramp, car, jump_4; without a name: all three")
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args()
    known = ("ramp", "car", "jump_4")
    if unknown := set(options.tables) - set(known):
        parser.error(f"unknown table: {', '.join(sorted(unknown))}")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(options.processes) as pool:
        for name in options.tables or known:
            speeds, rows, longest = table(name)
            jobs = [(v * factor, car, track, longest) for car, track, factor in rows.values() for v in speeds]
            results = iter(list(pool.map(one, jobs, chunksize=2)))
            lines = [
                ["change", "speed_m_s", "rear_axle_behind_edge_mm", "end_speed_m_s", "pitch_at_landing_deg", "fell"]
            ]
            print(f"\n{name}\n{'':34s}" + "".join(f"{v:.2f} m/s".rjust(17) for v in speeds))
            for row in rows:
                text = f"{row:34s}"
                for v in speeds:
                    r = next(results)
                    margin = "" if r["margin"] is None else f"{r['margin']:.1f}"
                    pitch = "" if r["pitch"] is None else r["pitch"]
                    lines.append(
                        [row, f"{v:.2f}", margin, f"{r['end_speed']:.2f}", pitch, "yes" if r["lost"] else "no"]
                    )
                    text += f"{margin or '-'}/{r['end_speed']:.2f}/{pitch}{'*' if r['lost'] else ' '}".rjust(17)
                print(text)
            with open(OUT / f"rough_ideas_{name}.csv", "w", newline="") as file:
                csv.writer(file, lineterminator="\n").writerows(lines)


if __name__ == "__main__":
    main()
