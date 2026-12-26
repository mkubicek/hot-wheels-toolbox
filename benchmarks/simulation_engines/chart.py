# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.10"]
# ///
"""Draws the answers of all engines for the jump without strip and with a 12 mm strip.

    uv run benchmarks/simulation_engines/chart.py

Input    letters_2d.csv and letters_3d.csv: fresh ones from out/benchmarks/simulation_engines/, otherwise results/
Output   out/benchmarks/simulation_engines/engines.png, 1600 x 900 pixels
Time     2 s
"""

import csv

import matplotlib

matplotlib.use("Agg")
from letters import HERE, OUT, SPEEDS  # noqa: E402
from matplotlib import font_manager, pyplot  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

BACKGROUND, INK, MUTED = "#0e1013", "#f2f2f0", "#a3a3a0"
# one hue in three steps, because the results have an order: fell, stuck, got past
COLOUR = {".": "#235f51", "s": "#339a7e", "+": "#93e8cb"}
MEANING = {"+": "got past", "s": "stuck", ".": "fell"}
BLOCKS = {"No strip": "baseline", "Strip, 12 mm": "strip 12"}
# label, file, name in the file
ROWS = [
    ("2D, own engine with springs", "letters_2d.csv", "springs"),
    ("2D, own engine with impulses", "letters_2d.csv", "impulses"),
    ("2D, MuJoCo with our friction", "letters_2d.csv", "MuJoCo"),
    ("3D, MuJoCo with our friction", "letters_3d.csv", "3D"),
    ("the same, held in the plane", "letters_3d.csv", "3D, held in the plane"),
    ("the same, MuJoCo's own friction", "letters_3d.csv", "3D, MuJoCo's friction"),
]
CELL = 15.6  # pixels from one speed to the next
ROW = 38  # pixels from one row to the next
LEFT, TOP, RIGHT = 450, 178, 1424


def read(name):
    fresh = OUT / name
    with open(fresh if fresh.exists() else HERE / "results" / name, newline="") as file:
        return {(row["variant"], row["engine"]): row for row in csv.DictReader(file)}


def main():
    tables = {name: read(name) for _, name, _ in ROWS}
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    first = [name for name in ("Helvetica Neue", "Liberation Sans", "Arial") if name in installed][:1]
    pyplot.rcParams.update({"font.sans-serif": [*first, "DejaVu Sans"], "text.color": INK})
    page = pyplot.figure(figsize=(16, 9), dpi=100, facecolor=BACKGROUND)
    axes = page.add_axes((0, 0, 1, 1), facecolor=BACKGROUND)
    axes.set(xlim=(0, 1600), ylim=(900, 0))
    axes.axis("off")

    def write(x, y, text, size=16, colour=MUTED, **options):
        axes.text(x, y, text, size=size, color=colour, va="center", **options)

    write(80, 57, "One jump, calculated in six ways", 31, INK, weight="bold")
    write(
        80,
        104,
        "Each mark is one speed. The car of the test case jumps over a gap of 60 mm and lands 31.7 mm lower.",
        19,
    )
    write(RIGHT, TOP, "always past from", 14)
    y = TOP
    for title, variant in BLOCKS.items():
        write(LEFT, y, title, 19, INK, weight="bold")
        y += ROW
        for k, (label, table, engine) in enumerate(ROWS):
            row = tables[table][variant, engine]
            top = y + ROW * k
            write(LEFT - 20, top, label, 15, ha="right")
            for i, letter in enumerate(row["letters_600_to_1200_mm_s"]):
                axes.add_patch(Rectangle((LEFT + i * CELL, top - 13), CELL - 2, 26, color=COLOUR[letter], linewidth=0))
            write(RIGHT, top, f"{int(row['always_past_from_mm_s']) / 1000:.3f} m/s", 15, INK)
        y += ROW * len(ROWS) + 24
    y -= 24
    for speed in range(600, 1201, 100):
        x = LEFT + (SPEEDS.index(speed) + 0.5) * CELL - 1
        write(x, y, f"{speed / 1000:.1f}", 14, ha="center")
    write(RIGHT, y, "m/s", 14)
    x = LEFT
    for letter, meaning in MEANING.items():
        axes.add_patch(Rectangle((x, 832), CELL - 2, 26, color=COLOUR[letter], linewidth=0))
        write(x + 26, 845, meaning, 16)
        x += 150
    OUT.mkdir(parents=True, exist_ok=True)
    page.savefig(OUT / "engines.png", metadata={"Software": None})
    print("written to", OUT / "engines.png")


if __name__ == "__main__":
    main()
