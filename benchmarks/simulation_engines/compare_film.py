# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1"]
# ///
"""The simulation against the 89 filmed launches.

    uv run benchmarks/simulation_engines/compare_film.py

Table 1: the 2D model with the 14 chosen sets. Every filmed launch gets its fitted speed at the edge of jump 3, and the
         model says how likely it gets past. The 14 sets were chosen because their limit fits these films. So a good
         agreement here is no proof.
Table 2: the 3D model with small random launch errors, by speed, next to the filmed launches of the same speed. Two
         cars: that of the test case (165 jumps) and number 12 of the 14 chosen sets (the 1,000 jumps).

Input    data/edge_speed_fitted.csv, data/simulated_jumps.csv, data/simulated_1000_jumps.csv,
         code/simulate/jump_2d/results/
Output   out/benchmarks/simulation_engines/film_by_group.csv and film_by_speed.csv, and the same on the screen
Time     about 2 s
"""

import csv
import sys
from pathlib import Path

from letters import write_table

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "simulate" / "what_if"))
from bend import Way  # noqa: E402
from what_if import PAST, Launches, read_json, read_launches  # noqa: E402

BIN = 20  # mm/s


def by_group():
    limits, way = read_json("limit_maps.json")["lean"], Way()
    rows = []
    print("1. 2D model with the 14 chosen sets")
    print("   launches   mean speed   model: gets past jump 3   film: past jump 3 and the lower bend")
    for (track, car), launches in sorted(read_launches().items()):
        group = Launches((track, car), launches, way)
        speed, model = group.speeds.mean() / 1000, 100 * group.chance(limits)
        n, past, film = len(launches), sum(score in PAST for _, score, _ in launches), 100 * group.filmed
        rows.append([car, track, n, f"{speed:.3f}", f"{model:.0f}", past, f"{film:.0f}"])
        print(f"   {car} on {track}   {speed:.3f} m/s {model:15.0f}% {past:20d} of {n} = {film:.0f}%")
    head = "car track launches mean_speed_m_s model_past_percent film_past film_past_percent".split()
    write_table("film_by_group.csv", head, rows)


def simulated(name):
    """(speed in mm/s, got past) of every jump"""
    with open(REPO / "data" / name, newline="") as file:
        rows = list(csv.DictReader(file))
    return [(round(1000 * float(row["speed_edge_jump_3_m_s"])), row["result"] == "got past") for row in rows]


def by_speed():
    models, launches = [simulated("simulated_jumps.csv"), simulated("simulated_1000_jumps.csv")], read_launches()
    rows = []
    print("\n2. 3D model with small random launch errors, and the films, in steps of 0.02 m/s")
    print("   speed        test case: got past    car 12: got past    film A: got past    film B: got past")
    for middle in range(800, 1001, BIN):
        row = [f"{middle / 1000:.2f}"]
        for jumps in models:
            inside = [past for v, past in jumps if middle - BIN / 2 <= v < middle + BIN / 2]
            row += [len(inside), sum(inside)]
        for track in "AB":
            scores = [
                s
                for (t, _), group in launches.items()
                if t == track
                for _, s, v in group
                if abs(v - middle + 0.01) <= BIN / 2
            ]
            row += [len(scores), sum(s in PAST for s in scores)]
        rows.append(row)
        shares = [f"{row[k + 1]} of {row[k]} = {100 * row[k + 1] / row[k]:.0f}%" for k in (1, 3)]
        film = [f"{row[k + 1]} of {row[k]}" for k in (5, 7)]
        print(f"   {row[0]} m/s {shares[0]:>21s} {shares[1]:>20s} {film[0]:>18s} {film[1]:>19s}")
    head = "speed_m_s test_case_jumps test_case_past car_12_jumps car_12_past".split()
    head += "film_A_launches film_A_past film_B_launches film_B_past".split()
    write_table("film_by_speed.csv", head, rows)


if __name__ == "__main__":
    by_group()
    by_speed()
