"""Rows of letters, one letter per speed: + got past, s stuck, . fell. Not a script, the comparisons use it."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out" / "benchmarks" / "simulation_engines"  # new results go here; git ignores this folder
SPEEDS = list(range(600, 1201, 10))  # mm/s


def differences(a, b):
    """how many letters differ, and how many of them in past / not past"""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    return len(pairs), sum((x == "+") != (y == "+") for x, y in pairs)


def limit_speed(row):
    """the speed that separates failing from passing with the fewest wrong letters, and the number of wrong ones.
    If several places are equally good: their mean"""
    places = [SPEEDS[0] - 5] + [v + 5 for v in SPEEDS]
    wrong = [sum((v < place) == (c == "+") for v, c in zip(SPEEDS, row)) for place in places]
    best = [place for place, w in zip(places, wrong) if w == min(wrong)]
    return sum(best) / len(best), min(wrong)


def always_past_from(row):
    """from this speed on, every jump got past"""
    failed = [v for v, c in zip(SPEEDS, row) if c != "+"]
    return failed[-1] + 5 if failed else SPEEDS[0] - 5


def write_table(name, head, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([head, *rows])
    print("written to", OUT / name)


def describe(row):
    """the columns of a result table for one row of letters"""
    limit, wrong = limit_speed(row)
    return [row, f"{limit:.0f}", wrong, always_past_from(row)]


COLUMNS = ["letters_600_to_1200_mm_s", "limit_mm_s", "wrong_letters", "always_past_from_mm_s"]
