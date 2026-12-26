# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1"]
# ///
"""What would help the car over jump 3 of track A? Calculates the numbers of docs/RESULTS.md, sections 3.2 and 3.3.

    uv run code/simulate/what_if/what_if.py

Apart from "E instead of D", none of these changes was tried on a toy.

A change can make the car faster at the edge of the ramp (bend.py), or lower the speed that the jump needs (the 14 sets
of ../jump_2d/), or both. The sum is the gain in margin. The lines "friction" and "lean" use friction values that were
fitted to the films; "E instead of D" is measured.

The first version of this script used an own friction value for every launch. These values are lost. Here every launch
gets the middle value of its group. With the first version's limit for C1, 0.950 m/s, all numbers in docs/RESULTS.md came
out the same. Other shares in chances.csv differed: for C2 by 1 point at most, for C1 by up to 13 points when the
friction is much lower (24% less friction on A: 83% instead of 96% got past). Then the limit for C1 was corrected to
0.957 m/s. That changed two numbers in the document: C1 is missing 0.19 instead of 0.18 m/s on A, and in the model 20%
instead of 25% of its launches on B get past.

Input    data/edge_speed_fitted.csv: fitted speed of the 89 filmed launches at the edge of jump 3
         ../jump_2d/results/: limit speeds of the 14 sets, or fresh ones from out/simulate/
Output   out/simulate/what_if.csv: gain of each change. out/simulate/chances.csv: share of the filmed launches that gets
         past jump 3 with less friction or with lean, and today
Time     about 2 s
"""

import csv
import json
from pathlib import Path

import numpy as np
from bend import Way

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "out" / "simulate"

# Friction on the outer wall of the upper bend: middle value of each group, from the same fit as the edge speeds.
# Other fits give lower values (docs/RESULTS.md, 2.1). Only values of the same fit may be compared.
FRICTION = {("A", "C1"): 0.298, ("A", "C2"): 0.275, ("B", "C1"): 0.253, ("B", "C2"): 0.241}
# speed needed in mm/s, from code/measure/check_results.py. C1: fitted, half of the filmed launches got past. C2: every
# value from 909 (fastest failure, on A) to 918 (slowest success, on B) sorts all launches. A itself may need more.
NEEDED = {"C2": 912, "C1": 957}
B_NEEDS_MORE = 1.012  # assumed, because B's gap is about 1 mm wider; the films cannot show it
# from launch to launch the needed speed scatters by 1.2%; five equally likely cases
SCATTER = 1 + 0.012 * np.linspace(-1.28, 1.28, 5)
# friction on B is lower by 7.4 to 14.5%, depending on the fit (a ratio of 1.08 to 1.17)
LIKE_B, LIKE_B_LEAST, LIKE_B_MOST = 0.11, 0.074, 0.145
PAST = {"R", "X", "Y", "-"}  # scores of launches that got past jump 3 and the lower bend


def read_json(name):
    fresh = OUT / name
    return json.loads((fresh if fresh.exists() else HERE.parent / "jump_2d" / "results" / name).read_text())


def read_launches():
    """(track, car) -> list of (cells, score, speed in mm/s)"""
    groups = {}
    with open(REPO / "data" / "edge_speed_fitted.csv", newline="") as file:
        for row in csv.DictReader(file):
            launch = row["cells"], row["score"], 1000 * float(row["speed_edge_jump_3_m_s"])
            groups.setdefault((row["track"], row["car"]), []).append(launch)
    return groups


class Launches:
    """the filmed launches of one group, sent through the bend again with a change"""

    def __init__(self, group, launches, way):
        self.track, self.car = group
        self.way, self.friction = way, FRICTION[group]
        self.speeds = np.array([speed for _, _, speed in launches])
        self.filmed = np.mean([score in PAST for _, score, _ in launches])
        self.start = [way.speed_after_landing(v, self.friction) for v in self.speeds]

    def with_change(self, less_friction=0.0, lean=0.0):
        """speeds at the edge of jump 3"""
        return np.array([self.way.speed_at_edge(v, self.friction * (1 - less_friction), lean) for v in self.start])

    def chance(self, limits, less_friction=0.0, lean=0.0):
        """share of the launches that gets past. limits: one row per set, one column per lean"""
        needed = np.array([np.interp(lean, limits["degrees"], row) for row in limits["limits[set][lean]"]])
        needed *= NEEDED[self.car] / NEEDED["C2"] * (B_NEEDS_MORE if self.track == "B" else 1)
        speeds = self.with_change(less_friction, lean)
        return float(np.mean(speeds[:, None] > np.outer(needed, SCATTER).ravel()))


def middle_and_range(values):
    return np.median(values), np.percentile(values, 5), np.percentile(values, 95)


def gains(groups, launches):
    """gain in margin at jump 3 of track A for car C2, in mm/s: (middle, low, high)"""
    changes = read_json("single_changes.json")
    limits = np.array(changes["limits[set][change]"])
    limit = {name: limits[:, i] for i, name in enumerate(changes["changes"])}
    c2 = launches["A", "C2"]
    today = c2.with_change().mean()

    def faster(**change):
        return c2.with_change(**change).mean() - today

    by_cells = {cells: np.array([v for c, _, v in groups["A", "C2"] if c == cells]) for cells in "DE"}
    random = np.random.default_rng(1)

    def resampled(speeds):
        return random.choice(speeds, len(speeds)).mean()

    e_minus_d = [resampled(by_cells["E"]) - resampled(by_cells["D"]) for _ in range(2000)]
    lean = limit["as it is"] - limit["lean 2 degrees"] + faster(lean=2)
    gap = (limit["gap 2 mm wider"] - limit["gap 2 mm narrower"]) / 2
    return {
        "friction in the upper bend as low as on B": tuple(
            faster(less_friction=f) for f in (LIKE_B, LIKE_B_LEAST, LIKE_B_MOST)
        ),
        "whole toy leaning 2 degrees forward along jump 3": middle_and_range(lean),
        "thin 8 mm strip that makes the landing edge longer": middle_and_range(limit["as it is"] - limit["strip 8 mm"]),
        "E instead of D": middle_and_range(e_minus_d),
        "gap 2 mm narrower": middle_and_range(gap),
    }


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(rows)


def main():
    way, groups = Way(), read_launches()
    launches = {group: Launches(group, rows, way) for group, rows in groups.items()}

    print("Gain in margin at jump 3 for C2 on A")
    rows = [["change", "gain_m_s", "low_m_s", "high_m_s"]]
    for name, values in gains(groups, launches).items():
        values = [f"{v / 1000:.3f}" for v in values]
        rows.append([name, *values])
        print(f"  {name:52s} +{values[0]} m/s ({values[1]} to {values[2]})")
    write("what_if.csv", rows)
    for car in ("C2", "C1"):
        print(f"  {car} is missing {(NEEDED[car] - launches['A', car].speeds.mean()) / 1000:.3f} m/s")

    limits = read_json("limit_maps.json")["lean"]
    cases = {"today": {}}
    cases |= {f"{100 * f:.0f}% less friction": dict(less_friction=f) for f in (0.08, 0.16, 0.24, 0.32)}
    cases |= {f"lean {degrees} degrees": dict(lean=degrees) for degrees in (1, 2, 3)}
    print(
        "Launches that get past jump 3, in percent (film: past jump 3 and the lower bend), and mean speed at the edge"
    )
    print(f"  {'':8s} {'film':>5s} " + " ".join(f"{name:>17s}" for name in cases))
    rows = [["track", "car", "case", "gets_past_percent", "mean_speed_edge_m_s"]]
    for (track, car), group in sorted(launches.items()):
        line = f"  {car} on {track} {100 * group.filmed:5.0f} "
        rows.append([track, car, "film", f"{100 * group.filmed:.0f}", f"{group.speeds.mean() / 1000:.3f}"])
        for name, change in cases.items():
            chance, speed = 100 * group.chance(limits, **change), group.with_change(**change).mean() / 1000
            rows.append([track, car, name, f"{chance:.0f}", f"{speed:.3f}"])
            line += f" {chance:5.0f}, {speed:.2f} m/s"
        print(line)
    write("chances.csv", rows)


if __name__ == "__main__":
    main()
