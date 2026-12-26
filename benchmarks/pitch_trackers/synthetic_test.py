# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2"]
# ///
"""Tests the pitch trackers on made-up motor sounds whose true pitch is known.

    uv run benchmarks/pitch_trackers/synthetic_test.py [--sounds 100]

Input    none, the sounds are calculated; results/synthetic_test.csv (the numbers of our own run, to compare with)
Output   a table on the screen, out/benchmarks/pitch_trackers/synthetic_test.csv and synthetic_test.png
Time     two minutes

Each sound lasts 16 s and copies what we heard in our four recordings: noise alone for half a second, then the motor
speeds up within a second to a hum between 240 and 260 Hz, with seven overtones as strong as in one of the recordings.
After that the pitch creeps up by another 1 to 7 Hz and wanders a little. The noise is equally strong at all pitches.
In the first case the hum stands 26 dB above it, as in the recordings (21 to 31 dB). The other cases are harder.

The error is the pitch that a tracker reports minus the true pitch, averaged over time in the same way.
"""

import argparse
import csv
import pathlib
import textwrap

import numpy as np

import trackers

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / "out" / "benchmarks" / "pitch_trackers"

RATE, SECONDS, START = 8000, 16, 0.5
HUM = 0.04  # how strong the hum itself is in our recordings; 1 is the loudest possible sound
OVERTONES = [  # dB against the hum, from the four recordings
    (-4, -14, -10, -15, 0, -12, -11),
    (-11, -21, -14, -26, -13, -15, -17),
    (-6, -18, -14, -17, -15, -17, -18),
    (-12, -22, -24, -19, -22, -25, -25),
]
CASES = [  # name, hum above the noise in dB, change of the hum without its overtones in dB, is there a foreign tone?
    ("like our recordings", 26, 0, False),
    ("noise 10 dB louder", 16, 0, False),
    ("noise 20 dB louder", 6, 0, False),
    ("hum 20 dB weaker, overtones as before", 26, -20, False),
    ("foreign tone 10 Hz above the hum and twice as loud", 26, 0, True),
]
METHODS = {"strongest line": "#c98500", "harmonic sum": "#9085e9", "one spectrum": "#199e70"}  # with colours
CLEARLY_WRONG = 2.0  # Hz


# ---------------------------------------------------------------- made-up sounds


def noise_level(hum_above_noise):
    """Size of the noise for which the hum stands the given number of dB above it in a spectrum of half a second."""
    window = np.hanning(RATE // 2)
    in_spectrum = np.sqrt(np.log(2) * (window**2).sum()) / (window.sum() / 2)  # middle strength of noise of size 1
    return HUM / in_spectrum / 10 ** (hum_above_noise / 20)


def motor_sound(dice, hum_above_noise, change_of_hum, has_foreign_tone):
    """A made-up recording and its true pitch at every moment."""
    time = np.arange(SECONDS * RATE) / RATE
    running = np.maximum(time - START, 0)
    final_pitch = dice.uniform(240, 260)
    creeping_up = -dice.uniform(1, 7) * np.exp(-running / 4)
    wander = sum(0.15 * np.sin(2 * np.pi * (time / dice.uniform(2, 10) + dice.random())) for _ in range(3))
    pitch = (final_pitch + creeping_up + wander) * (1 - np.exp(-running / 0.2))

    turns = np.cumsum(pitch) / RATE
    strength = HUM * 10 ** (np.array([change_of_hum, *OVERTONES[dice.integers(len(OVERTONES))]]) / 20)
    sound = noise_level(hum_above_noise) * dice.normal(size=len(time))
    for number, size in enumerate(strength, 1):
        sound += size * (time > START) * np.sin(2 * np.pi * (number * turns + dice.random()))
    if has_foreign_tone:
        sound += 2 * HUM * np.sin(2 * np.pi * (final_pitch + 10) * time)
    return sound, pitch


# ---------------------------------------------------------------- the test


def test_one(sound, pitch):
    """Errors of the three methods in Hz, for the first two the share of windows that are wrong, and the true pitch."""
    # each error is a middle value of the tracker minus the middle value of the true pitch in the same windows
    time, line = trackers.strongest_line(sound, RATE)
    line_truth = pitch[(time * RATE).astype(int)]
    counted = trackers.from_3_to_13_s(time, sound, RATE)
    line_error = np.median(line[counted]) - np.median(line_truth[counted])
    line_share = (np.abs(line - line_truth)[counted] > CLEARLY_WRONG).mean()

    time, path, loudness = trackers.harmonic_sum(sound, RATE)
    path_truth = pitch[(time * RATE).astype(int)]
    true_pitch = np.median(path_truth[trackers.is_steady(path_truth, loudness)])
    path_error = np.median(path[trackers.is_steady(path, loudness)]) - true_pitch
    path_share = (np.abs(path - path_truth)[(time > 3) & (time < 13)] > CLEARLY_WRONG).mean()

    part = slice(6 * RATE, 12 * RATE)
    spectrum_error = trackers.one_spectrum(sound, RATE) - np.average(pitch[part], weights=np.hanning(6 * RATE))
    return (line_error, path_error, spectrum_error), (line_share, path_share), true_pitch


def run(case_number, sounds):
    """Errors of all sounds of one case: array sounds x methods in Hz, the same in percent, and shares of windows."""
    name, *settings = CASES[case_number]
    results = [test_one(*motor_sound(np.random.default_rng([case_number, k]), *settings)) for k in range(sounds)]
    errors = np.array([result[0] for result in results])
    percent = 100 * errors / np.array([result[2] for result in results])[:, None]
    return errors, percent, np.mean([result[1] for result in results], axis=0)


def picture(errors_of):
    """One dot for every made-up sound: how far each method was off."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.font_manager import fontManager
    from matplotlib.pyplot import figure

    background, ink, muted, grid = "#0e1013", "#f2f2f0", "#a3a3a0", "#262a30"
    installed = {entry.name for entry in fontManager.ttflist}
    first_font = [name for name in ("Helvetica Neue", "Liberation Sans", "Arial") if name in installed][:1]
    matplotlib.rcParams.update({"font.sans-serif": [*first_font, "DejaVu Sans"], "font.size": 17, "text.color": ink})
    page = figure(figsize=(16, 9), dpi=100, facecolor=background)
    title = "In noise like ours all three methods are good to a few tenths of a Hz"
    subtitle = "How far each method is off on made-up motor sounds with a known pitch. One dot is one sound."
    page.text(0.04, 0.925, title, size=31, weight="bold")
    page.text(0.04, 0.88, subtitle, size=19, color=muted)

    axes = page.add_axes([0.27, 0.17, 0.55, 0.61], facecolor=background)
    axes.set(xscale="log", xlim=(0.001, 100), ylim=(len(errors_of) - 0.45, -0.55))
    ticks = [0.001, 0.01, 0.1, 1, 10, 100]
    axes.set_xticks(ticks, [f"{tick:g}" for tick in ticks[:-1]] + ["100 Hz"])
    axes.set_xticks([], minor=True)
    axes.set_yticks([])
    axes.spines[:].set_visible(False)
    axes.tick_params(colors=muted, length=0, pad=8)
    axes.grid(axis="x", color=grid, lw=1)
    axes.set_axisbelow(True)
    axes.axvspan(7.5, 9.1, color=ink, alpha=0.16, lw=0)
    axes.text(6.9, -0.66, "difference between motor A and motor B\nin our recordings, 7.5 to 9 Hz", ha="right")
    axes.text(170, -0.66, "more than\n2 Hz off", color=muted)
    for row, (name, errors) in enumerate(errors_of.items()):
        axes.text(0.0008, row, textwrap.fill(name, 25), ha="right", va="center", size=18, linespacing=1.35)
        spread = np.random.default_rng(row).uniform(-0.07, 0.07, len(errors))  # so that the dots do not hide each other
        for column, colour in enumerate(METHODS.values()):
            size, height = np.maximum(np.abs(errors[:, column]), 0.0011), row + 0.27 * (column - 1)
            axes.plot(size, height + spread, "o", color=colour, ms=7, mec=background, mew=0.5, alpha=0.8)
            wrong = (size > CLEARLY_WRONG).sum()
            look = dict(color=ink, weight="bold") if wrong else dict(color=muted)
            axes.text(170, height, f"{wrong} of {len(errors)}", va="center", size=15, **look)

    key = page.add_axes([0.27, 0.05, 0.69, 0.05], xlim=(0, 69), ylim=(0, 1))
    key.axis("off")
    for left, (method, colour) in zip((0.5, 16, 31), METHODS.items()):
        key.plot(left, 0.5, "o", color=colour, ms=12)
        key.text(left + 1, 0.5, method, va="center", size=18)
    page.savefig(OUT / "synthetic_test.png", metadata={"Software": None})
    print("written:", (OUT / "synthetic_test.png").relative_to(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sounds", type=int, default=100, help="made-up sounds for each case")
    sounds = parser.parse_args().sounds

    with open(HERE / "results" / "synthetic_test.csv", newline="", encoding="utf8") as file:
        own_run = {(row["case"], row["method"]): row for row in csv.DictReader(file)}
    rows, errors_of = [], {}
    for number, (name, *_) in enumerate(CASES):
        errors, percent, shares = run(number, sounds)
        errors_of[name] = errors
        print(f"\n{name}\n{'':16}error, middle      largest   more than 2 Hz off   our run: middle  largest")
        for column, method in enumerate(METHODS):
            size, share = np.abs(errors[:, column]), np.abs(percent[:, column])
            row = {"case": name, "method": method, "sounds": sounds, "error_middle_hz": f"{np.median(size):.3f}"}
            row |= {"error_p90_hz": f"{np.percentile(size, 90):.2f}", "error_largest_hz": f"{size.max():.2f}"}
            row |= {"error_middle_percent": f"{np.median(share):.3f}", "error_largest_percent": f"{share.max():.2f}"}
            row |= {"sounds_more_than_2_hz_off": (size > CLEARLY_WRONG).sum()}
            row["windows_more_than_2_hz_off_percent"] = f"{100 * shares[column]:.1f}" if column < 2 else ""
            rows.append(row)
            before = own_run.get((name, method), {})
            print(f"{method:16}{row['error_middle_hz']:>9} Hz {row['error_largest_hz']:>9} Hz", end="")
            print(f"{row['sounds_more_than_2_hz_off']:>13} of {sounds}", end="")
            print(f"{before.get('error_middle_hz', ''):>22} {before.get('error_largest_hz', ''):>8}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "synthetic_test.csv", "w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("\nwritten:", (OUT / "synthetic_test.csv").relative_to(REPO))
    picture(errors_of)


if __name__ == "__main__":
    main()
