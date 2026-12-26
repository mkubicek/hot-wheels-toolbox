# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2"]
# ///
"""Chart: every launch as one mark, one line for each track, car and set of batteries.

    uv run code/render/chart_launches.py
    uv run code/render/chart_launches.py --first 0

Input    data/launches.csv
Output   out/render/charts/launches.png, 1600 x 900 pixels (figures/launches.png)
Time     2 seconds

Shows the first ten launches of every line, so that all lines are equally long. With --first 0 all 89 are shown.
"""

import render_data as data
import style

TRACKS = {"A": ("Track A", style.TRACK_A), "B": ("Track B", style.TRACK_B)}
CARS = {"C1": "car C1", "C2": "car C2"}
CELLS = {"D": "Duracell", "E": "Energizer"}

# score in launches.csv -> what the chart shows
FULL_LAP, PAST_JUMP_3, STOPPED, NOT_COUNTED = "full lap", "past jump 3", "stopped", "not counted"
KINDS = {"R": FULL_LAP, "X": PAST_JUMP_3, "Y": PAST_JUMP_3, "M": STOPPED, "B": STOPPED, "-": NOT_COUNTED}


def draw_mark(axes, x, y, kind, colour, size, line=3.0, **more):
    """A filled circle for a full lap, a ring for past jump 3, a cross for stopped, a small dot for not counted."""
    shape = "x" if kind == STOPPED else "o"
    inside = style.BACKGROUND if kind == PAST_JUMP_3 else colour
    line = 0 if kind in (FULL_LAP, NOT_COUNTED) else line
    axes.plot(x, y, shape, ms=size, mfc=inside, mec=colour, mew=line, **more)


def result(scores):
    """How many full laps, out of the launches that count."""
    counted = [score for score in scores if score != "-"]
    return f"{counted.count('R')} of {len(counted)}"


def draw_lines(axes, lines, first_mark, step):
    """lines: {(track, car, cells): scores}. first_mark, step: place of the first mark and way to the next one."""
    for number, ((track, car, cells), scores) in enumerate(lines.items()):
        track_name, colour = TRACKS[track]
        y = number + (0.75 if track == "B" else 0)  # a gap between the two tracks
        if number % 4 == 0:
            axes.text(0, y, track_name, size=22, weight="bold", va="center")
        axes.text(2.4, y, f"{CARS[car]}, {CELLS[cells]}", size=18, color=style.MUTED, va="center")
        for i, score in enumerate(scores):
            kind = KINDS[score]
            size = {FULL_LAP: 23, PAST_JUMP_3: 20, STOPPED: 13, NOT_COUNTED: 5}[kind]
            faint = {"alpha": 0.75} if kind == STOPPED else {}
            draw_mark(axes, first_mark + i * step, y, kind, "#55585e" if kind == NOT_COUNTED else colour, size, **faint)
        axes.text(17.1, y, result(scores), size=20, weight="bold", va="center")
        print(f"{track} {car} {cells}: {len(scores)} launches, full laps: {result(scores)}")
    axes.text(17.1, -0.7, "full laps", size=16, color=style.MUTED, va="center")


def draw_legend(axes):
    for x, kind, size, text in (
        (0.2, FULL_LAP, 17, "full lap"),
        (3.0, PAST_JUMP_3, 15, "over jump 3, but no full lap"),
        (9.0, STOPPED, 11, "stopped at jump 3 or right behind it"),
    ):
        draw_mark(axes, x, 0, kind, style.MUTED, size, line=2.5)
        axes.text(x + 0.35, 0, text, size=17, color=style.MUTED, va="center")


def main():
    parser = style.chart_options(__doc__)
    parser.add_argument("--first", type=int, default=10, metavar="N", help="launches in every line, 0: all of them")
    chosen = parser.parse_args()
    launches = data.read_rows("launches.csv")
    lines = {(track, car, cells): [] for track in TRACKS for car in CARS for cells in CELLS}
    for row in launches:
        lines[row["track"], row["car"], row["cells"]].append(row["score"])
    shown = {line: scores[: chosen.first or None] for line, scores in lines.items()}

    page = style.chart_page(
        f"{sum(map(len, shown.values()))} launches, filmed at 120 frames per second",
        "Every mark is one launch, in filmed order. Track A never finished a lap, car C1 only two.",
    )
    axes = page.add_axes([0.05, 0.225, 0.9, 0.625])
    axes.set_xlim(0, 19)
    axes.set_ylim(8.4, -0.7)
    axes.axis("off")
    longest = max(map(len, shown.values()))
    first_mark, step = (6.1, 0.82) if longest > 10 else (6.2, 1.03)
    draw_lines(axes, shown, first_mark, step)
    legend = page.add_axes([0.05, 0.145, 0.9, 0.06])
    legend.set_xlim(0, 19)
    legend.set_ylim(-1, 1)
    legend.axis("off")
    draw_legend(legend)

    cells = "Duracells slightly more used than the Energizers, but still well above 1.5 V each."
    on_a, on_b = ([s for line, scores in lines.items() if line[0] == track for s in scores] for track in "AB")
    counted = sum(row["score"] != "-" for row in launches)
    if chosen.first:
        choice = f"The first {chosen.first} runs of each combination. All {counted} counted runs say the same: "
        choice += f"{result(on_a)} laps and {result(on_b)}."
    else:
        choice = f"{len(launches) - counted} small dots: motor already off, not counted. "
        choice += f"All {counted} counted runs: {result(on_a)} laps and {result(on_b)}."
    page.text(0.05, 0.088, cells, size=20.5, color=style.MUTED, va="center")
    page.text(0.05, 0.043, choice, size=20.5, color=style.MUTED, va="center")
    style.save_chart(page, chosen.out, "launches.png")


if __name__ == "__main__":
    main()
