# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""The written test case (../test_case.md) in the second 2D engine: 21 variants, or one of your own.

    uv run code/simulate/jump_2d_check/test_case.py
    uv run code/simulate/jump_2d_check/test_case.py gap=57 strip=12        own variant, names see SETTINGS in jump.py
    uv run code/simulate/jump_2d_check/test_case.py strip=12 --speed 1000  one jump in numbers

Input    nothing, or changes on the command line
Output   per variant a letter for every speed from 600 to 1200 mm/s, every 10 mm/s (+ got past, s stuck, . fell), and
         the speed that separates failing from passing with the fewest wrong letters. ../jump_2d/test_case.js prints
         the same for the first engine
Time     about 9 s of computing time for all variants
"""

import argparse
import json
import math

from jump import VARIANTS, jump, letters, limit_speed, settings


def in_numbers(p, speed):
    r = jump(p, speed)
    print(f"{speed:.0f} mm/s: {r.letter}")
    if r.touch_time < 0:
        return
    by = {1: "a wheel", 2: "a corner of the body", 3: "the body, on a corner of the road"}[r.touch_kind]
    later = 1000 * (r.touch_time - r.nose_passes_edge)
    print(f"  first touches the lower road {later:.0f} ms after the nose passed the edge")
    print(f"  at x = {r.touch_x:.0f} mm, with {by}, {-math.degrees(r.touch_pitch):.0f} degrees nose down")
    print(f"  largest nose-down angle {-math.degrees(r.lowest_pitch):.0f} degrees")
    print(f"  body scraped over the upper edge: {'yes' if r.body_on_ramp else 'no'}")
    if not math.isnan(r.calm_speed):
        print(f"  speed when it rolls calmly on the lower road: {r.calm_speed:.0f} mm/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("change", nargs="*", help="name=value")
    parser.add_argument("--speed", type=float, help="mm/s")
    options = parser.parse_args()
    changes = {name: json.loads(value) for name, value in (c.split("=") for c in options.change)}
    if options.speed:
        return in_numbers(settings(**changes), options.speed)
    for name, change in ({" ".join(options.change): changes} if changes else VARIANTS).items():
        text = letters(settings(**change))
        limit, wrong = limit_speed(text)
        print(f"{name:25s} {text} {limit:.0f}, {wrong} wrong", flush=True)


if __name__ == "__main__":
    main()
