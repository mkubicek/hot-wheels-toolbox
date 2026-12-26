# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2"]
# ///
"""Chart: friction in the upper bend of track B before and after candle wax, one dot per run.

    uv run code/render/chart_wax.py

Input    data/wax_runs.csv
Output   out/render/charts/wax_test.png, 1600 x 900 pixels (figures/wax_test.png)
Time     2 seconds
"""

import numpy as np

import render_data as data
import style

LAST = 10  # runs that are taken as "after the wax has settled"


def main():
    folder = style.chart_options(__doc__).parse_args().out
    runs = [row for row in data.read_rows("wax_runs.csv") if row["wall_friction"]]
    before = [float(row["wall_friction"]) for row in runs if row["part"] == "before"]
    after = [float(row["wall_friction"]) for row in runs if row["part"] != "before"]
    mean_before, mean_after = np.mean(before), np.mean(after[-LAST:])
    print(f"{len(before)} runs before, mean {mean_before:.3f}; {len(after)} runs after, last ten {mean_after:.3f}")

    page = style.chart_page(
        "Candle wax on track B: first worse, then better",
        "Friction in the upper bend, one dot per run, calculated from slow-motion film.",
    )
    axes = page.add_axes([0.082, 0.13, 0.865, 0.68])
    x_before = np.arange(1, len(before) + 1)
    x_after = np.arange(len(before) + 3, len(before) + 3 + len(after))  # two places stay empty for the wax
    axes.axvspan(len(before) + 0.8, len(before) + 2.2, color="#2a2620", lw=0)
    axes.text(len(before) + 1.5, 0.3075, "wax", ha="center", size=18, color="#e9d9b0")
    axes.plot([0.5, x_after[-1] + 0.5], [mean_before, mean_before], "--", color="#6c6f75", lw=1.5)
    axes.plot([x_after[-LAST] - 0.4, x_after[-1] + 0.4], [mean_after, mean_after], color="#9cc6f7", lw=3)
    axes.plot(x_before, before, "o", ms=13, color="#8d9096", mew=0)
    axes.plot(x_after, after, "o", ms=13, color=style.TRACK_B, mew=0)
    stopped = np.array([row["result"] != "full lap" for row in runs if row["part"] != "before"])
    axes.plot(x_after[stopped], np.array(after)[stopped], "o", ms=12, mfc=style.BACKGROUND, mec=style.TRACK_B, mew=3)
    axes.text(x_after[0] - 0.3, 0.2142, "Ring = no full lap.", size=19, color=style.MUTED)

    more_at_first = 100 * (after[0] / mean_before - 1)
    less_at_last = 100 * (1 - mean_after / mean_before)
    axes.text(0.7, mean_before + 0.0085, f"Before: {mean_before:.3f}", size=19)
    first_run = f"First run after waxing: {more_at_first:.0f}% more friction"
    axes.text(x_after[0] + 0.6, after[0] - 0.0012, first_run, size=19, va="center")
    last_runs = f"Last ten runs: {mean_after:.3f}, that is {less_at_last:.0f}% less"
    axes.text(x_after[-1] + 0.4, 0.2222, last_runs, size=19, ha="right")
    all_runs = f"All {len(after)} together: {100 * (1 - np.mean(after) / mean_before):.0f}% less, no clear gain"
    axes.text(x_after[-1] + 0.4, 0.2142, all_runs, size=19, ha="right", color=style.MUTED)

    axes.set_ylim(0.211, 0.314)
    axes.set_xlim(0.2, x_after[-1] + 0.8)
    axes.set_yticks([0.22, 0.24, 0.26, 0.28, 0.30])
    axes.grid(axis="y", color="#23262b")
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(length=0)
    axes.set_xticks([1, 5, 11, *x_after[[0, 4, 9, 14, -1]]])
    axes.set_xticklabels(["1", "5", "11", "1", "5", "10", "15", str(len(after))])
    axes.set_xlabel("run number, counted separately before and after the wax")
    axes.set_ylabel("friction in the bend")
    style.save_chart(page, folder, "wax_test.png")


if __name__ == "__main__":
    main()
