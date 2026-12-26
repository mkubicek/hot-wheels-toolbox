# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Step 2 of the 2D study: chooses the 14 sets that agree with the films.

    uv run code/simulate/jump_2d/choose_sets.py

On film car C2 failed up to 909 mm/s, always on A, and got past from 918 mm/s, always on B. So we take 914 mm/s as the
mean limit of A and B. The films cannot show how much more B needs than A. The 15 mm/s used here are an assumption, the
middle value of the 640 sets, in which the gap of B is wider. Every one of the 640 sets gets a weight, high if its
limits on A and B are close to that. Then 14 sets are drawn with these weights. So the chosen sets agree with the films
because they were chosen for it. That proves nothing.

Input    random_sets.json of step 1: from out/simulate/ if it is there, otherwise from results/
Output   out/simulate/chosen_sets.json: 14 sets by name, with their limits on A and B in mm/s
Time     less than a second
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "out" / "simulate"

LIMIT_FILM, SPREAD_FILM = 914, 10  # mm/s, mean of A and B
B_MINUS_A, SPREAD_B_MINUS_A = 15, 12  # mm/s
CHOSEN, SEED = 14, 5


def main():
    fresh = OUT / "random_sets.json"
    data = json.loads((fresh if fresh.exists() else HERE / "results" / "random_sets.json").read_text())
    a, b = np.array(data["limit_a"], float), np.array(data["limit_b"], float)
    weight = np.exp(-0.5 * (((a + b) / 2 - LIMIT_FILM) / SPREAD_FILM) ** 2)
    weight *= np.exp(-0.5 * ((b - a - B_MINUS_A) / SPREAD_B_MINUS_A) ** 2)
    for name, limit in (("A", a), ("B", b), ("B minus A", b - a)):
        low, middle, high = np.percentile(limit, [5, 50, 95])
        print(f"{len(a)} sets, limit {name}: {middle:.0f} mm/s ({low:.0f} to {high:.0f})")
    print(f"weights: as much information as {weight.sum() ** 2 / (weight**2).sum():.0f} sets of equal weight")

    chosen = np.random.default_rng(SEED).choice(len(a), CHOSEN, replace=False, p=weight / weight.sum())
    names = data["names"]
    sets = [{"set": dict(zip(names, data["sets"][i])), "limit_a": a[i], "limit_b": b[i]} for i in chosen]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chosen_sets.json").write_text(json.dumps(sets, indent=1) + "\n")
    print("chosen, limits on A and B:", ", ".join(f"{a[i]:.0f}/{b[i]:.0f}" for i in chosen))


if __name__ == "__main__":
    main()
