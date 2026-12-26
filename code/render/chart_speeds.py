# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.11", "numpy>=2"]  # older ones draw the bold letters thin on a Mac
# ///
"""Chart: average speed in the upper bend, three box plots: track A, track B, track B with candle wax.

    uv run code/render/chart_speeds.py

Input    data/launches.csv, data/speed_curves.csv, data/wax_runs.csv
Output   out/render/charts/speeds_in_the_upper_bend.png, 1600 x 1600 pixels (figures/speeds_in_the_upper_bend.png)
Time     2 seconds

Speed of a run = 0.54 m, the way from 1760 to 2300 mm of the route, divided by the time the car takes for it.
Each box holds ten runs of car C2 with cells E:

    Track A        launches 2-11 to 2-20, filmed in the morning. Time: added up from speed_curves.csv
    Track B        runs 1 to 10 before the wax, filmed in the evening of the same day. Time: wax_runs.csv
    + candle wax   runs 13 to 22 after the wax, the last ten that count, from the same film

Box = middle half of the runs, thin lines = slowest and fastest run, white line and number = average.

Only the second and the third box can be compared directly, they come from one film. Track A was filmed at another
place, and its times were measured in another way. In the films of the morning track B was 10% faster than track A,
not 16%. Car and cells of the evening were not noted, they are the report of the person who ran the test.
"""

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse, PathPatch
from matplotlib.path import Path

import render_data as data
import style

START, END = 1760, 2300  # the timed part of the upper bend, mm along the route
RUNS = 10  # in each box


def speed_of_launch(launch, curves):
    """Average speed of one launch in m/s. Its speed at every place is known: each millimetre takes 1 / speed ms."""
    place, speed = np.array([(row["place_mm"], row[launch]) for row in curves], float).T
    milliseconds = np.sum(1 / np.interp(np.arange(START, END) + 0.5, place, speed))
    return (END - START) / milliseconds


def three_groups():
    """The speeds of the ten runs in each box."""
    launches = data.read_rows("launches.csv")
    names = [row["launch"] for row in launches if (row["track"], row["car"], row["cells"]) == ("A", "C2", "E")]
    curves = data.read_rows("speed_curves.csv")
    track_a = [speed_of_launch(name, curves) for name in names[:RUNS]]
    wax = {"before": [], "after": []}
    for row in data.read_rows("wax_runs.csv"):
        if row["time_54_cm_of_bend_ms"]:  # empty for the run that does not count
            wax[row["part"]].append((END - START) / float(row["time_54_cm_of_bend_ms"]))
    return track_a, wax["before"][:RUNS], wax["after"][-RUNS:]


# ---------------------------------------------------------------- drawing, all places in pixels from the upper left


def height(speed):
    """Where a speed in m/s stands in the picture. The lowest line is 1.4 m/s, not zero."""
    return 1130 - 1690 * (speed - 1.4)


def points(pixels):
    """matplotlib measures letters and lines in points: 72 points are 100 pixels here."""
    return 0.72 * pixels


def write(axes, x, y, text, size, **more):
    """x: left end of the text, or its middle with ha="center". y: its base line."""
    return axes.text(x, y, text, size=points(size), **more)


def draw_scale(axes):
    """Three thin lines with their speeds. The upper one leaves room for the number of the second box."""
    for speed, text in ((1.4, "1.4"), (1.6, "1.6"), (1.8, "1.8 m/s")):
        write(axes, 64, height(speed) - 14, text, 46, color=style.MUTED)
    look = {"color": "#2a2d32", "lw": points(4), "solid_capstyle": "butt", "zorder": 0}
    for speed, left, right in ((1.4, 110, 1510), (1.6, 110, 1510), (1.8, 110, 610), (1.8, 970, 1510)):
        axes.plot([left, right], [height(speed)] * 2, **look)


def draw_candle(axes, x, top, bottom):
    """A drawn candle, only a sign for the wax. x: its middle, top and bottom: of the wax, the flame comes on top."""
    flame, core = "#ffc94d", "#fff6d8"
    line = np.linspace(-1, 1, 200)
    glow = np.full((200, 200, 4), to_rgba(flame))
    glow[..., 3] = 0.3 * np.clip(1 - np.hypot(line, line[:, None]), 0, 1) ** 2
    y = top - 49.6
    axes.imshow(glow, extent=[x - 168, x + 168, y + 168, y - 168], aspect="auto", interpolation="bilinear")

    axes.fill_between([x - 17, x + 17], top, bottom, color="#f3dfa6", lw=0)
    axes.fill_between([x + 6.12, x + 17], top, bottom, color="#d9c07c", lw=0)  # the side in the shade
    axes.add_patch(Ellipse((x, top), 34, 14.28, color="#fbeec4", lw=0))
    axes.plot([x, x], [top, top - 16], color="#3b3226", lw=points(5.78), solid_capstyle="round")  # the wick
    for size, base, colour in ((80, top - 8, flame), (41.6, top - 11.2, core)):
        wide = 0.44 * size
        half_up = 0.62 * wide, 0.55 * size
        corners = [(0, 0), (-wide, 0), (-half_up[0], half_up[1]), (0, size), half_up, (wide, 0), (0, 0)]
        curve = Path([(x + right, base - up) for right, up in corners], [Path.MOVETO] + [Path.CURVE4] * 6)
        axes.add_patch(PathPatch(curve, color=colour, lw=0, zorder=3))


def draw_box(axes, x, speeds, colour, name, name_colour, note):
    """One box, its average above it, its name and a small note below. x: middle of the box."""
    low, lower_quarter, upper_quarter, high = height(np.percentile(speeds, (0, 25, 75, 100)))
    average = np.mean(speeds)
    axes.plot([x, x], [low, high], color=colour, lw=points(11))
    for end in (low, high):
        axes.plot([x - 48, x + 48], [end, end], color=colour, lw=points(11), solid_capstyle="round")
    axes.fill_between([x - 118, x + 118], lower_quarter, upper_quarter, color=colour, lw=0)
    axes.plot([x - 132, x + 132], [height(average)] * 2, color="w", lw=points(14), solid_capstyle="round")

    number = write(axes, x, high - 40, f"{average:.2f}", 104, weight="bold")
    unit = write(axes, x, high - 40, "m/s", 56)
    wide, narrow = (text.get_window_extent().width for text in (number, unit))
    number.set_x(x - (wide + 16 + narrow) / 2)  # both together stand in the middle, 16 pixels apart
    unit.set_x(x + (wide + 16 - narrow) / 2)
    write(axes, x, 1330, name, 68, color=name_colour, weight="bold", ha="center")
    write(axes, x, 1412, note, 52, color=style.MUTED, ha="center")
    print(f"{name}: {len(speeds)} runs, {min(speeds):.3f} to {max(speeds):.3f}, average {average:.4f} m/s")


def main():
    folder = style.chart_options(__doc__).parse_args().out
    page = style.chart_page("", "")  # colours and fonts of all charts. This one is square, with a larger title
    page.set_size_inches(16, 16)
    axes = page.add_axes([0, 0, 1, 1], xlim=(0, 1600), ylim=(1600, 0))
    axes.axis("off")
    write(axes, 90, 160, "Speed through the upper bend", 92, weight="bold")
    write(axes, 90, 246, f"same car, average of {RUNS} runs", 56, color=style.MUTED)
    draw_scale(axes)
    draw_candle(axes, 1442, height(1.6) - 170, height(1.6))
    track_a, track_b, with_wax = three_groups()
    draw_box(axes, 330, track_a, style.TRACK_A, "Track A", style.TRACK_A, "filmed earlier")
    draw_box(axes, 790, track_b, style.TRACK_B, "Track B", style.TRACK_B, f"{RUNS} laps in a row")
    draw_box(axes, 1250, with_wax, style.TRACK_B, "+ candle wax", style.INK, f"last {RUNS} laps")
    style.save_chart(page, folder, "speeds_in_the_upper_bend.png")


if __name__ == "__main__":
    main()
