# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""The 3D simulation against the 2D engine "impulses", for a car that starts exactly in the middle.

    uv run benchmarks/simulation_engines/compare_3d.py [--processes 4]

    2D                      code/simulate/jump_2d_check
    3D                      code/simulate/jump_3d: MuJoCo with our friction law and our contact of a wheel with an edge
    3D, held in the plane   the same, but the car can only move in the plane: does the third dimension add an error?
    3D, MuJoCo's friction   the same as "3D", but with the friction that MuJoCo has built in

Input    nothing. Track and car are those of the written test case, code/simulate/test_case.md
Output   out/benchmarks/simulation_engines/letters_3d.csv and the same on the screen: a letter for every speed from 600
         to 1200 mm/s, every 10 mm/s (+ got past, s stuck, . fell)
Time     about 80 s of computing time
"""

import argparse
import sys
from pathlib import Path

from letters import COLUMNS, SPEEDS, describe, differences, write_table

SIMULATE = Path(__file__).resolve().parents[2] / "code" / "simulate"
sys.path[:0] = [str(SIMULATE / "jump_3d"), str(SIMULATE / "jump_2d_check")]
import jump as plane  # noqa: E402
from one_jump import outcome_strings  # noqa: E402

STRIPS = (None, 10, 12, 15)  # mm over the gap
FINE, FAST = {}, dict(time_step=2e-5, every=10)
KINDS = {
    "3D": {},
    "3D, held in the plane": dict(planar=True),
    "3D, MuJoCo's friction": dict(exact_friction=False, friction_damping=0.0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args()
    cases = {}
    for strip in STRIPS:
        step = FINE if strip in (None, 12) else FAST
        for kind, change in KINDS.items():
            cases[strip, kind] = dict(strip=strip, **change, **step)
    found = outcome_strings(cases, SPEEDS, options.processes)

    rows, total = [], {kind: [0, 0] for kind in KINDS}
    for strip in STRIPS:
        name = f"strip {strip}" if strip else "baseline"
        flat = plane.letters(plane.settings(strip=strip or 0))
        print(f"\n{name}")
        for kind, answer in {"2D": flat, **{kind: found[strip, kind] for kind in KINDS}}.items():
            row, (differ, past) = describe(answer), differences(answer, flat)
            rows.append([name, kind, *row, differ, past])
            print(f"  {kind:22s} {row[0]} limit {row[1]}, always past from {row[3]}, {differ} letters unlike 2D")
            if kind in total:
                total[kind][0] += differ
                total[kind][1] += past
    print()
    jumps = len(STRIPS) * len(SPEEDS)
    for kind, (differ, past) in total.items():
        print(f"{kind}: {differ} of {jumps} jumps end differently from 2D, {past} in past / not past")
    write_table("letters_3d.csv", ["variant", "engine", *COLUMNS, "unlike_2d", "unlike_2d_past_or_not"], rows)


if __name__ == "__main__":
    main()
