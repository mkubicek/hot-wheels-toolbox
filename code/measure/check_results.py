# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Recompute the numbers of docs/RESULTS.md from the tables in data/ and compare them with the text.

What it does: reads the numbers out of the documents (README.md and the four files in docs/), calculates the same
    numbers again from the data and prints a table "document, recomputed, same or not".
Input:  data/*.csv, data/render/typical_run_B.csv and all_launches_motion.npz, and last_24_cm_times.json next to this
    script. No private files.
Output: the table on the screen. Exit code 0 if everything agrees, 1 if a number differs by more than rounding or if a
    number was not found in the text (then the sentence was changed and the search pattern below has to follow).
Run:    uv run code/measure/check_results.py        (about 3 seconds, from any folder)

"Same" means: the recomputed value, rounded like the number in the text, gives the number in the text. A little more is
allowed in three places:
- 95% ranges of the wax test: 0.1 percentage points, because they come from random resampling.
- Speed that car C2 needs, and how much it is missing: 0.005 m/s, because every limit from 0.909 to 0.918 m/s sorts its
  launches without a mistake.
- Times between two launches: 0.1 s, because the times in data/launches.csv are rounded.

Only a part of the numbers can be checked this way. The others need the private photos and clips. README.md in this
folder says which script made them.
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]

FULL_LAP = "R"
GOT_PAST_JUMP_3 = "RXY-"  # got past jump 3 and round the lower bend; "-" are the two launches without a score
RESAMPLES = 40_000
RESAMPLING_NOISE = 0.1  # percentage points
ROUNDED_TIMES = 0.1  # s, for the difference of two times that are rounded to 0.1 s
SLOW_MOTION = 0.2  # one second of a clip shows 0.2 s of real time
BEND_54_CM = (1760, 2300)  # the part of the upper bend that is timed in the wax test, in mm along the route
WHOLE_BEND = (1697, 2302)  # where the upper bend begins and ends, in mm along the route

NUMBER_WORDS = "none one two three four five six seven eight nine ten".split()
GROUPS = [("A", "C1"), ("A", "C2"), ("B", "C1"), ("B", "C2")]


# ---------------------------------------------------------------- reading


def read_table(name):
    with open(REPOSITORY / "data" / name, newline="") as file:
        return list(csv.DictReader(file))


def read_launches():
    """data/launches.csv, with a mark at launches where the car came straight from a complete lap of the same block.

    A block is one car in one clip. In all other launches somebody put or pushed the car back by hand.
    """
    launches = read_table("launches.csv")
    launches[0]["came_by_itself"] = False
    for before, launch in zip(launches, launches[1:]):
        launch["came_by_itself"] = same_block(before, launch) and before["score"] == FULL_LAP
    return launches


def same_block(first, second):
    return (first["clip"], first["car"]) == (second["clip"], second["car"])


def read_text(name):
    """A document as one line per paragraph, with '20%' instead of '20 %' and a plain minus sign."""
    text = (REPOSITORY / name).read_text(encoding="utf-8")
    return re.sub(r"(\d) %", r"\1%", text.replace("\u2212", "-"))


def chapter(text, number):
    """The part of the text between the heading '### number ...' and the next heading."""
    match = re.search(rf"^#+ {re.escape(number)} .*?$(.*?)(?=^#|\Z)", text, re.M | re.S)
    return match.group(1) if match else ""


def table_rows(text):
    """All table rows of a Markdown text, as lists of cells."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def table_row(text, *first_cells, further):
    """The table row that starts with these cells and has so many further cells. Gives back the further cells.

    If there is no such row, every further cell is None.
    """
    for row in table_rows(text):
        if row[: len(first_cells)] == list(first_cells) and len(row) == len(first_cells) + further:
            return row[len(first_cells) :]
    return [None] * further


def numbers(text):
    """All numbers of a text, as they are written: '0.248 ± 0.004' -> ['0.248', '0.004']."""
    return re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:e-?\d+)?", text or "")


def find(text, pattern):
    """The groups of the first place that fits the pattern. Line breaks count as spaces. Only None if nothing fits."""
    match = re.search(pattern, " ".join(text.split()))
    return match.groups() if match else (None,) * re.compile(pattern).groups


# ---------------------------------------------------------------- comparing


class Report:
    def __init__(self):
        self.compared = 0
        self.different = []
        self.missing = []
        self.place = ""

    def heading(self, place, text="", left_column="document"):
        """place: chapter of RESULTS.md or name of another document."""
        self.place = place
        print(f"\n{place} {text}".rstrip())
        self._print("", left_column, "recomputed", "")

    def _print(self, what, document, recomputed, verdict):
        print(f"  {what:<60}{document:>20}{recomputed:>20}   {verdict}".rstrip())

    def _add(self, what, document, recomputed, same):
        self.compared += 1
        if document is None:
            self.missing.append(f"{self.place}, {what}")
            return self._print(what, "not found", recomputed, "NOT FOUND")
        if not same:
            self.different.append(f"{self.place}, {what}: document {document}, recomputed {recomputed}")
        self._print(what, document, recomputed, "same" if same else "DIFFERENT")

    def number(self, what, document, value, noise=0.0):
        """Compare a number as it is written in the text with a recomputed value."""
        if document is None:
            return self._add(what, None, f"{value:.4g}", False)
        same = abs(float(document) - value) <= half_step(document) + noise + 1e-9
        self._add(what, document, one_digit_more(document, value), same)

    def words(self, what, document, value):
        """Compare counts and other texts that have to be equal, for example '0 of 10'."""
        self._add(what, document, value, document == value)


def half_step(written):
    """Half a step of the last written digit: '0.77' -> 0.005, '318' -> 0.5, '2e-7' -> 0.5e-7."""
    mantissa, _, exponent = written.partition("e")
    decimals = len(mantissa.partition(".")[2])
    return 0.5 * 10.0 ** (int(exponent or 0) - decimals)


def one_digit_more(written, value):
    """The value with one digit more than the number in the text, so that the rounding can be seen."""
    mantissa, _, exponent = written.partition("e")
    decimals = len(mantissa.partition(".")[2]) + 1
    if exponent:
        return f"{value:.{decimals}e}"
    return f"{value:+.{decimals}f}" if written[0] in "+-" else f"{value:.{decimals}f}"


# ---------------------------------------------------------------- statistics


def range_95(successes, trials):
    """95% range of a share after Clopper and Pearson, in percent."""
    low = stats.beta.ppf(0.025, successes, trials - successes + 1) if successes > 0 else 0.0
    high = stats.beta.ppf(0.975, successes + 1, trials - successes) if successes < trials else 1.0
    return 100 * low, 100 * high


def fisher(successes_1, trials_1, successes_2, trials_2):
    """Two-sided p of Fisher's exact test."""
    table = [[successes_1, trials_1 - successes_1], [successes_2, trials_2 - successes_2]]
    return stats.fisher_exact(table)[1]


def speed_for_half(speed, passed):
    """The speed at which half of the launches get past, and how far it can be moved without sorting a launch wrongly.

    If one limit sorts all launches without a mistake, the regression has no solution. Then the middle between the
    fastest launch that failed and the slowest one that got past is taken.
    """
    fastest_failed, slowest_past = speed[~passed].max(), speed[passed].min()
    if fastest_failed < slowest_past:
        return (fastest_failed + slowest_past) / 2, (slowest_past - fastest_failed) / 2
    return logistic(speed, passed)[0], 0.0


def logistic(speed, passed):
    """Logistic regression, solved with Newton steps: the speed at which half get past, and how wide the step is."""
    centre, unit = speed.mean(), speed.std()
    x = np.c_[np.ones(len(speed)), (speed - centre) / unit]
    weights = np.zeros(2)
    for _ in range(100):
        chance = 1 / (1 + np.exp(-x @ weights))
        curvature = (x * (chance * (1 - chance))[:, None]).T @ x
        step = np.linalg.solve(curvature, x.T @ (passed - chance))
        weights += step
        if abs(step).max() < 1e-10:
            break
    return centre - unit * weights[0] / weights[1], unit / weights[1]


def best_limit(time, passed):
    """The one limit that sorts most launches correctly: got past if the time is shorter."""
    ordered = np.sort(time)
    limits = (ordered[1:] + ordered[:-1]) / 2
    wrong = [((time < limit) != passed).sum() for limit in limits]
    return limits[int(np.argmin(wrong))]


def change(after, before):
    """Change of the mean in percent, with its 95% range from resampling the runs of both groups."""
    random = np.random.default_rng(1)
    new = random.choice(after, (RESAMPLES, len(after))).mean(axis=1)
    old = random.choice(before, (RESAMPLES, len(before))).mean(axis=1)
    low, high = np.percentile(100 * (new / old - 1), [2.5, 97.5])
    return 100 * (after.mean() / before.mean() - 1), low, high


# ---------------------------------------------------------------- the checks, one function per chapter


def pick(launches, track=None, cells=None, car=None, by_hand=False, scored=True):
    """The launches that fit. scored: without the two that have no score. by_hand: only those fed by hand."""
    rows = [row for row in launches if track in (None, row["track"]) and cells in (None, row["cells"])]
    rows = [row for row in rows if car in (None, row["car"]) and not (scored and row["score"] == "-")]
    return [row for row in rows if not (by_hand and row["came_by_itself"])]


def first_ten(launches):
    """The first ten launches of every combination of track, cells and car, 80 in all. The pictures show these."""
    groups = [
        pick(launches, track, cells, car, scored=False) for track in "AB" for cells in "DE" for car in ("C1", "C2")
    ]
    return [row for group in groups for row in group[:10]]


def laps(rows):
    return f"{sum(row['score'] == FULL_LAP for row in rows)} of {len(rows)}"


def on_road(rows):
    return f"{sum(row['stayed_on_lower_road'] == 'yes' for row in rows)} of {len(rows)}"


def round_bend(rows):
    return f"{sum(row['got_round_lower_bend'] == 'yes' for row in rows)} of {len(rows)}"


def check_laps(report, results, launches):
    text = chapter(results, "1.1")
    report.heading("1.1", "Complete laps")
    for track in "AB":
        for cells in "DE":
            for car in ("C1", "C2"):
                name = f"{track}, {cells}, {car}"
                cell = table_row(text, track, cells, car, further=5)
                full, scored = numbers(laps(pick(launches, track, cells, car)))
                low, high = range_95(int(full), int(scored))
                everything = pick(launches, track, cells, car, scored=False)
                report.words(f"{name}: scored launches", cell[0], scored)
                report.words(f"{name}: complete laps", cell[1], full)
                report.words(f"{name}: 95% range", cell[2], f"{low:.0f} to {high:.0f}%")
                report.words(f"{name}: stayed on the lower road", cell[3], on_road(everything))
                report.words(f"{name}: got round the lower bend", cell[4], round_bend(everything))

    report.heading("1.1", "Comparisons (Fisher's exact test)")
    road = "stayed on the lower road"
    comparisons = [
        ("A against B, both cars", "complete laps", {"track": "A"}, {"track": "B"}),
        ("A against B, C2", "complete laps", {"track": "A", "car": "C2"}, {"track": "B", "car": "C2"}),
        (
            "A against B, C2, only launches fed by hand",
            "complete laps",
            {"track": "A", "car": "C2", "by_hand": True},
            {"track": "B", "car": "C2", "by_hand": True},
        ),
        ("A against B, C1", "complete laps", {"track": "A", "car": "C1"}, {"track": "B", "car": "C1"}),
        ("A against B, C1", road, {"track": "A", "car": "C1"}, {"track": "B", "car": "C1"}),
        ("C1 against C2, on B", "complete laps", {"track": "B", "car": "C1"}, {"track": "B", "car": "C2"}),
        ("D against E, on B", "complete laps", {"track": "B", "cells": "D"}, {"track": "B", "cells": "E"}),
    ]
    for name, what, first, second in comparisons:
        counted, chance = table_row(text, name, what, further=2)
        count = on_road if what == road else laps
        counts = f"{count(pick(launches, **first))}, {count(pick(launches, **second))}"
        short = name.replace(", only launches fed by hand", ", fed by hand")
        report.words(f"{short}: {what}", counted, counts)
        report.number(f"{short}: p", (numbers(chance) or [None])[0], fisher(*map(int, numbers(counts))))

    report.heading("In short", "(first point): complete laps")
    first_point = (
        r"completed a lap \((\d+ of \d+)\)\. On B (\d+ of \d+) did\. "
        r"The same car, C2, completed (\d+ of \d+) on A and (\d+ of \d+) on B"
    )
    for (track, car), written in zip([("A", None), ("B", None), ("A", "C2"), ("B", "C2")], find(results, first_point)):
        report.words(f"{track}, {car or 'both cars'}", written, laps(pick(launches, track, car=car)))

    report.heading("1.1", "First ten launches of every combination of track, cells and car")
    pattern = (
        r"80 in all: (\d+ of \d+) complete laps on A, (\d+ of \d+) on B, "
        r"and with C2 (\d+ of \d+) on A and (\d+ of \d+) on B"
    )
    for (track, car), written in zip([("A", None), ("B", None), ("A", "C2"), ("B", "C2")], find(text, pattern)):
        full = laps(pick(first_ten(launches), track, car=car, scored=False))
        report.words(f"{track}, {car or 'both cars'}: complete laps", written, full)


def check_lead(report, results, launches):
    """How much earlier B gets to a place than A. Compared are only launches with the same car and the same cells."""
    text = chapter(results, "1.2")
    report.heading("1.2", "Lead of B in the upper bend, ms (first ten launches of each combination)")
    motion = np.load(REPOSITORY / "data" / "render" / "all_launches_motion.npz")
    way = dict(zip(motion["launch"].tolist(), motion["place_mm"]))
    begin, end = {}, {}
    for track in "AB":
        for car in ("C1", "C2"):
            for cells in "DE":
                rows = pick(first_ten(launches), track, cells, car, scored=False)
                for where, time in zip(WHOLE_BEND, (begin, end)):
                    time[track, car, cells] = 1000 * np.array(
                        [np.interp(where, way[row["launch"]], motion["time_s"]) for row in rows]
                    )
    pairs = [(car, cells) for car in ("C1", "C2") for cells in "DE"]
    into, out_of = ([time["A", *pair].mean() - time["B", *pair].mean() for pair in pairs] for time in (begin, end))
    gain = np.array(out_of) - np.array(into)
    random, resampled = np.random.default_rng(1), 0
    for track, sign in (("A", 1), ("B", -1)):
        for pair in pairs:
            inside = end[track, *pair] - begin[track, *pair]
            resampled += sign * random.choice(inside, (RESAMPLES, len(inside))).mean(axis=1) / len(pairs)
    ahead = [begin[track, car, "D"].mean() - begin[track, car, "E"].mean() for track in "AB" for car in ("C1", "C2")]

    pattern = r"comes into the upper bend (\d+) ms before A on average and leaves it (\d+) ms before A"
    for name, written, value in zip(("into the bend", "out of the bend"), find(text, pattern), (into, out_of)):
        report.number(f"lead {name}", written, np.mean(value))
    pattern = r"gains (\d+) ms inside the bend \(95% range (\d+) to (\d+)\), and (\d+) to (\d+) ms in each"
    written = find(text, pattern)
    report.number("gain inside the bend", written[0], gain.mean())
    written_in_front = find(read_text("README.md"), r"B gains (\d+) milliseconds there")[0]
    report.number("gain inside the bend, README", written_in_front, gain.mean())
    for name, number, value in zip(("low", "high"), written[1:3], np.percentile(resampled, [2.5, 97.5])):
        report.number(f"gain inside the bend, 95% range, {name}", number, value, 0.1)
    report.number("smallest gain of the four pairings", written[3], gain.min())
    report.number("largest gain of the four pairings", written[4], gain.max())
    written = find(text, r"launches with E are (\d+) to (\d+) ms ahead of launches with D")
    report.number("cells: smallest lead of E over D at the bend", written[0], min(ahead))
    report.number("cells: largest lead of E over D at the bend", written[1], max(ahead))


def check_edge_speed(report, results, fitted):
    text = chapter(results, "1.3")
    report.heading("1.3", "Speed at the edge before jump 3, first row (all times of a launch fitted together), m/s")
    speed = np.array([float(row["speed_edge_jump_3_m_s"]) for row in fitted])
    passed = np.array([row["score"] in GOT_PAST_JUMP_3 for row in fitted])
    group = np.array([f"{row['track']}, {row['car']}" for row in fitted])
    cells = table_row(text, "all times of a launch fitted together", further=5)
    written_n = find(text, r"n = (\d+), (\d+), (\d+), (\d+)")
    mean = {}
    for (track, car), written, count in zip(GROUPS, cells, written_n):
        name = f"{track}, {car}"
        mean[name] = speed[group == name].mean()
        report.words(f"{name}: launches", count, str((group == name).sum()))
        report.number(f"{name}: mean speed", written, mean[name])
    needed = dict(re.findall(r"(C\d) ([\d.]+)", cells[4] or ""))
    missing = find(results, r"C2 is missing about ([\d.]+) m/s on A, C1 about ([\d.]+) m/s")
    for car, missing_on_a in zip(("C2", "C1"), missing):
        chosen = np.array([name.endswith(car) for name in group])
        limit, play = speed_for_half(speed[chosen], passed[chosen])
        report.number(f"{car}: speed needed", needed.get(car), limit, play)
        report.number(f"{car}: missing on A (chapter 3.2)", missing_on_a, limit - mean[f"A, {car}"], play)
    pattern = r"if half of the launches got past at ([\d.]+) m/s there, the chance that all (\d+) of C2 fail would be"
    at_speed, count = find(text, pattern + r" below 1%")
    width = logistic(speed[group == "B, C1"], passed[group == "B, C1"])[1]
    all_fail = np.exp(-np.log1p(np.exp((speed[group == "A, C2"] - float(at_speed or "nan")) / width)).sum())
    report.words("C2 on A: launches, all failed", count, str((~passed[group == "A, C2"]).sum()))
    written = "below 1%" if at_speed else None
    report.words("C2 on A: chance of that", written, "below 1%" if all_fail < 0.01 else f"{100 * all_fail:.1f}%")
    slower = find(text, r"(\d+) to (\d+)% by the first two rows")
    report.number("C2 slower on A than on B, first row, %", slower[1], 100 * (1 - mean["A, C2"] / mean["B, C2"]))


def check_last_24_cm(report, results):
    text = chapter(results, "1.3")
    report.heading("1.3", "Time for the last 24 cm before the edge")
    groups = json.loads((HERE / "last_24_cm_times.json").read_text())["groups"]
    times, passed, tracks, by_name = [], [], [], {}
    for group in groups:
        name = f"{group['car']} on {group['track']}, {group['result']}"
        milliseconds = np.array(group["pictures"]) * 1000 / 120
        by_name[name] = milliseconds
        count, span = table_row(text, name, further=2)
        shortest, longest = numbers(span) or [None, None]
        report.words(f"{name}: launches", count, str(len(milliseconds)))
        report.number(f"{name}: shortest, ms", shortest, milliseconds.min())
        report.number(f"{name}: longest, ms", longest, milliseconds.max())
        times += list(milliseconds)
        passed += [group["result"] == "got past"] * len(milliseconds)
        tracks += [group["track"]] * len(milliseconds)
    times, passed, tracks = np.array(times), np.array(passed), np.array(tracks)
    limit = best_limit(times, passed)
    wrong = (times < limit) != passed
    written = find(text, r"limit of (\d+) ms.{0,60}?sorts (\d+) of (?:these )?(\d+)")
    report.number("one limit for both tracks and both cars, ms", written[0], limit)
    report.words("launches it sorts correctly", written[1], str((~wrong).sum()))
    report.words("launches compared", written[2], str(len(times)))
    document = "0" if "wrong ones are all on B" in text else None
    report.words("wrongly sorted launches on A", document, str((wrong & (tracks == "A")).sum()))
    on_a, on_b = by_name["C2 on A, stalled"], by_name["C2 on B, got past"]
    random = np.random.default_rng(0)
    mean_a, mean_b = (random.choice(group, (RESAMPLES, len(group))).mean(axis=1) for group in (on_a, on_b))
    written = find(text, r"(\d+) ± (\d+)% by the time")
    report.number("C2 slower on A than on B by this time, %", written[0], 100 * (1 - on_b.mean() / on_a.mean()))
    report.number("  its standard error, percentage points", written[1], 100 * (mean_b / mean_a).std())


def check_shape(report, results, shape):
    text = chapter(results, "1.4")
    report.heading("1.4", "Shape of jump 3 (the table in the text against data/jump_3_shape.csv)")
    for row in shape:
        cells = table_row(text, row["quantity"], further=2)
        for track, cell in zip("AB", cells):
            name = f"{row['quantity']}, {track}"
            report.number(f"{name}, {row['unit']}", (numbers(cell) or [None])[0], float(row[track]))
            second = find(cell or "", r"\((.+)\)")[0]
            report.words(f"{name}, second", second, row[f"{track}_second_measurement"])


def check_motor_pitch(report, results, pitch):
    text = chapter(results, "1.6")
    report.heading("1.6", "Pitch of the motor hum, Hz (the table in the text against data/motor_pitch.csv)")
    value = {}
    for row in pitch:
        kind = "alone" if row["where"].startswith("motor alone") else row["where"][-2:]
        value[row["track"], row["cells"], kind] = float(row["pitch_hz"])
    for cells in "DE":
        for track in "AB":
            row = [r for r in table_rows(text) if r[0] == f"{track}, {cells}" and "±" not in r[1]]
            alone, clips = row[0][1:] if row else (None, None)
            report.number(f"{track}, {cells}: motor alone", alone, value[track, cells, "alone"])
            for car, written in zip(("C1", "C2"), numbers(clips) or (None, None)):
                report.number(f"{track}, {cells}: in the clip, before {car}", written, value[track, cells, car])

    def lower(cells, kind):
        return 100 * (1 - value["A", cells, kind] / value["B", cells, kind])

    alone = sorted(lower(cells, "alone") for cells in "DE")
    with_e = sorted(lower("E", car) for car in ("C1", "C2"))
    written = find(text, r"A hums (\d+) to (\d+)% lower")
    report.number("A lower than B, motor alone, smaller difference, %", written[0], alone[0])
    report.number("A lower than B, motor alone, larger difference, %", written[1], alone[1])
    below = find(text, r"below ([\d.]+)% with D")[0]
    largest = max(abs(lower("D", car)) for car in ("C1", "C2"))
    inside = below is not None and largest < float(below)
    report.words("A against B, clips with D, difference below, %", below, below if inside else f"{largest:.2f}")
    written = find(text, r"([\d.]+) to ([\d.]+)% with E")
    report.number("A lower than B, clips with E, smaller difference, %", written[0], with_e[0])
    report.number("A lower than B, clips with E, larger difference, %", written[1], with_e[1])


def check_wax(report, results, limits, wax, fitted):
    text = chapter(results, "1.7")
    counted = [row for row in wax if row["wall_friction"]]
    before = np.array([row["part"] == "before" for row in counted])
    columns = {
        "time": ("time for 54 cm of the upper bend", "time_54_cm_of_bend_ms"),
        "friction": ("friction in the upper bend", "wall_friction"),
        "speed": ("speed on the green ramp", "speed_green_ramp_m_s"),
    }
    values = {key: np.array([float(row[column]) for row in counted]) for key, (_, column) in columns.items()}
    report.heading("1.7", "Wax on B: groups of runs, mean and scatter")
    report.words("runs before", find(text, r"Before, n = (\d+)")[0], str(before.sum()))
    report.words("all counted runs", find(text, r"(\d+) counted runs")[0], str(len(counted)))
    written = find(text, r"run (\d+) stalled in the lower bend and run (\d+) stopped")
    no_lap = [row["run"] for row in counted if row["part"] == "after" and row["result"] != "full lap"]
    report.words(
        "runs after the wax without a complete lap", ", ".join(filter(None, written)) or None, ", ".join(no_lap)
    )
    for key, (label, _) in columns.items():
        old, new = values[key][before], values[key][~before]
        groups = {"before": old, "runs 1 to 4": new[:4], "runs 5 to 12": new[4:12], "last ten": new[-10:]}
        cells = table_row(text, label, further=4)
        for (name, group), cell in zip(groups.items(), cells):
            written = numbers(cell)
            if key == "friction" and name == "runs 1 to 4":
                for run, one in enumerate(group):
                    report.number(f"{key}, run {run + 1}", written[run] if run < len(written) else None, one)
                continue
            report.number(f"{key}, {name}: mean", (written + [None])[0], group.mean())
            report.number(f"{key}, {name}: scatter", (written + [None, None])[1], group.std(ddof=1))

    report.heading("1.7", "Change against the runs before the wax, % (95% range from resampling)")
    rows = {"time": "time in the bend", "friction": "friction", "speed": "speed on the green ramp"}
    percent = r"([+-][\d.]+)% \((?:95%: )?([+-][\d.]+) to ([+-][\d.]+)\)"
    three = f"time {percent}, friction {percent}, speed {percent}"
    all_runs = find(text, r"before: " + three)
    without_four = find(text, r"Without the first four runs: " + three)
    for number, key in enumerate(("time", "friction", "speed")):
        old, new = values[key][before], values[key][~before]
        cells = table_row(text, rows[key], further=2)
        last_ten = (numbers(cells[0]) + [None])[:1] + (numbers(cells[1]) + [None, None])[:2]
        for name, group, written in [
            ("last ten", new[-10:], last_ten),
            ("all 22", new, all_runs[3 * number : 3 * number + 3]),
            ("without the first four", new[4:], without_four[3 * number : 3 * number + 3]),
        ]:
            middle, low, high = change(group, old)
            report.number(f"{key}, {name}", written[0], middle)
            report.number(f"{key}, {name}: from", written[1], low, RESAMPLING_NOISE)
            report.number(f"{key}, {name}: to", written[2], high, RESAMPLING_NOISE)
    friction, time = values["friction"], values["time"]
    more, less = find(results, r"gave (\d+)% more friction in the first run and (\d+)% less in the last ten")
    usual = friction[before].mean()
    report.number("first run after the wax: more friction, %", more, 100 * (friction[~before][0] / usual - 1))
    report.number("last ten runs: less friction, %", less, 100 * (1 - friction[~before][-10:].mean() / usual))

    c2_on_a = np.mean([float(r["speed_edge_jump_3_m_s"]) for r in fitted if (r["track"], r["car"]) == ("A", "C2")])
    gain = values["speed"][~before][-10:].mean() / values["speed"][before].mean()
    lifted = find(results, r"would lift C2 on A from [\d.]+ to about ([\d.]+) m/s")[0]
    report.number("3.2: C2 on A if it gained as much speed, m/s", lifted, gain * c2_on_a)

    def per_run(group):
        return 100 * np.polyfit(np.arange(len(group)), group, 1)[0] / time[before].mean()

    slower, faster = find(limits, r"slower by ([\d.]+)% per run before the wax.{0,30}?faster by ([\d.]+)% per run")
    report.number("LIMITS: time in the bend, change per run before the wax, %", slower, per_run(time[before]))
    report.number("LIMITS: time in the bend, change per run, runs 5 to 22, %", faster, -per_run(time[~before][4:]))
    in_wax_clip, in_launch_clips = find(limits, r"\((\d+) against (\d+) ms for the same 54 cm\)")
    report.number("LIMITS: same 54 cm, wax clip before the wax, ms", in_wax_clip, time[before].mean())
    run = read_table("render/typical_run_B.csv")  # car C2, put together from 24 launches
    place, seconds = (np.array([float(row[key]) for row in run]) for key in ("place_mm", "time_s"))
    start, end = np.interp(BEND_54_CM, place, seconds)
    report.number("LIMITS: same 54 cm, launch clips, ms", in_launch_clips, 1000 * (end - start))


def past_by_speed(rows, borders=(0.91, 0.96)):
    """'24 of 456': how many got past, below the first border, between both and from the second up. The rows are
    simulated jumps with a result or filmed launches with a score."""
    speed = np.array([float(row["speed_edge_jump_3_m_s"]) for row in rows])
    past = np.array([row.get("result") == "got past" or row.get("score", "?") in GOT_PAST_JUMP_3 for row in rows])
    where = np.digitize(speed, borders)
    return [f"{past[where == i].sum()} of {(where == i).sum()}" for i in range(len(borders) + 1)]


def without_surplus(fitted, launches):
    """The fitted speeds of the first ten launches of each combination, 80 rows in all. The table of these speeds has no
    launch numbers. So a launch after the tenth is found by its score, and all rows of one combination with this score
    must lie in the same range of speed. Then it does not matter which of them is taken out."""
    names = ("track", "cells", "car", "score")
    rows, shown = list(fitted), first_ten(launches)
    for launch in launches:
        if launch in shown or launch["score"] == "-":
            continue
        same = [row for row in rows if all(row[name] == launch[name] for name in names)]
        in_ranges = [text.split()[-1] for text in past_by_speed(same)]
        assert sorted(in_ranges)[:2] == ["0", "0"], "the counts would depend on the choice"
        rows.remove(same[0])
    return rows


def check_simulated(report, results, jumps, older_jumps, fitted, launches):
    text = chapter(results, "3.3")
    report.heading("3.3", "Film: launches that got past jump 3 and the lower bend, %")
    for track, car in GROUPS:
        past, filmed = map(int, numbers(round_bend(pick(launches, track, car=car, scored=False))))
        film = table_row(text, f"{car} on {track}", further=2)[1]
        report.number(f"{car} on {track}", (numbers(film) or [None])[0], 100 * past / filmed)
    report.heading("3.3", "Got past jump 3, by speed: 1,000 simulated jumps, and the launches that have a score")
    counted = [row for row in fitted if row["score"] != "-"]
    for label, rows in (("simulated, got past", jumps), ("filmed, got past", counted)):
        written = table_row(text, label, further=3)
        for where, there, here in zip(("below 0.91", "0.91 to 0.96", "from 0.96"), written, past_by_speed(rows)):
            report.words(f"{label}, {where} m/s", there, here)
    written = find(text, r"There the counts are (\d+ of \d+), (\d+ of \d+) and (\d+ of \d+)")
    for where, there, here in zip(
        ("below 0.91", "0.91 to 0.96", "from 0.96"), written, past_by_speed(without_surplus(counted, launches))
    ):
        report.words(f"filmed, first ten of each, {where} m/s", there, here)
    report.heading("3.3", "The 1,000 simulated jumps in steps of 0.02 m/s")
    done, passed = Counter(), Counter()
    for row in jumps:
        step = f"{round(1000 * float(row['speed_edge_jump_3_m_s'])) // 20 * 0.02:.2f}"
        done[step] += 1
        passed[step] += row["result"] == "got past"
    last = max(done, key=float)  # has only the few jumps at the highest speed, named in the text
    steps = sorted(set(done) - {last}, key=float)
    for label, count in (("jumps", done), ("got past", passed)):
        in_text = dict(zip(table_row(text, "from m/s", further=len(steps)), table_row(text, label, further=len(steps))))
        for step in steps:
            report.words(f"{label}, from {step} m/s", in_text.get(step), str(count[step]))
    word, at = find(text, r"The (\w+) jumps at ([\d.]+) m/s got past too")
    report.words("jumps at the highest speed", at and f"{word} at {at}", f"{NUMBER_WORDS[passed[last]]} at {last}")
    report.heading("3.3", "165 simulated jumps of the test case that got past jump 3, of 15 for each speed")
    passed = Counter(row["speed_edge_jump_3_m_s"] for row in older_jumps if row["result"] == "got past")
    speeds = sorted({row["speed_edge_jump_3_m_s"] for row in older_jumps})
    in_text = dict(zip(table_row(text, "m/s", further=len(speeds)), table_row(text, "of 15", further=len(speeds))))
    for speed in speeds:
        report.words(f"{speed} m/s", in_text.get(speed), str(passed[speed]))


def check_counts(report, results, launches):
    """The numbers of launches that are named in the other chapters."""
    report.heading("Other chapters", "with numbers of launches")
    on_track = [len(pick(launches, track, scored=False)) for track in "AB"]
    misses = sum(row["score"] == "M" for row in launches)
    report.words("1.2: all launches", find(chapter(results, "1.2"), r"n = (\d+)")[0], str(len(launches)))
    report.words("1.5: misses", find(chapter(results, "1.5"), r"The (\d+) misses")[0], str(misses))
    written = find(chapter(results, "2.1"), r"n = (\d+) on A and (\d+) on B")
    for track, count, there in zip("AB", on_track, written):
        report.words(f"2.1: launches on {track}", there, str(count))


def check_limits(report, launches):
    limits = read_text("docs/LIMITS.md")
    report.heading("LIMITS.md")
    written = find(limits, r"\((\d+ of \d+) laps\)")[0]
    report.words("complete laps on A with E", written, laps(pick(launches, "A", "E")))
    on_b = pick(launches, "B", scored=False)
    written = find(limits, r"on B (\d+ of \d+) came")[0]
    straight = sum(row["came_by_itself"] for row in on_b)
    report.words("launches on B straight from the lap before", written, f"{straight} of {len(on_b)}")
    by_hand = find(limits, r"C2 still gives (\d+ of \d+) on A against (\d+ of \d+) on B")
    c1_laps = find(limits, r"no difference between A and B \((\d+ of \d+) against (\d+ of \d+)\)")
    c1_road = find(limits, r"in (\d+ of \d+) launches on A and in (\d+ of \d+) on B")
    for number, track in enumerate("AB"):
        c1, c2 = pick(launches, track, car="C1"), pick(launches, track, car="C2", by_hand=True)
        report.words(f"complete laps of C2 on {track}, fed by hand", by_hand[number], laps(c2))
        report.words(f"complete laps of C1 on {track}", c1_laps[number], laps(c1))
        report.words(f"C1 on {track}, stayed on the lower road", c1_road[number], on_road(c1))


def check_protocol(report, launches):
    protocol = read_text("docs/PROTOCOL.md")
    report.heading("PROTOCOL.md")
    clips = {clip: [row for row in launches if row["clip"] == clip] for clip in "1234"}
    in_order = {row[0]: row for row in (line.split() for line in protocol.splitlines()) if len(row) == 5}
    for clip, rows in clips.items():
        counts = table_row(protocol, clip, rows[0]["track"], rows[0]["cells"], further=3)
        for car, written, column in (("C1", counts[0], 3), ("C2", counts[1], 4)):
            letters = "".join(row["score"] for row in rows if row["car"] == car)
            report.words(f"clip {clip}, {car}: launches", written, str(len(letters)))
            report.words(f"clip {clip}, {car}: scores in order", in_order.get(clip, [None] * 5)[column], letters)
    total, fewest, most = find(protocol, r"\| (\d+), (\d+) to (\d+) per clip")
    report.words("all launches", total, str(len(launches)))
    report.words("fewest launches in a clip", fewest, str(min(map(len, clips.values()))))
    report.words("most launches in a clip", most, str(max(map(len, clips.values()))))
    for letter, count in sorted(Counter(row["score"] for row in launches).items()):
        report.words(f"launches with the score {letter}", table_row(protocol, letter, further=2)[1], str(count))

    # how the car came back to the rollers, from the score of the launch before, and the time between two launches
    pauses = {"R": [], "Y": [], "other": [], "other car": []}
    for before, launch in zip(launches, launches[1:]):
        pause = float(launch["seconds_after_first_launch"]) - float(before["seconds_after_first_launch"])
        if same_block(before, launch):
            pauses[before["score"] if before["score"] in "RY" else "other"].append(pause)
        elif before["clip"] == launch["clip"]:
            pauses["other car"].append(pause)
    for key, label in (("R", "a complete lap"), ("Y", "a stop at the roller entrance"), ("other", "a stall or a fall")):
        _, cases, span = table_row(protocol, label, further=3)
        shortest, longest = numbers(span) or [None, None]
        report.words(f"launches after {label}", cases, str(len(pauses[key])))
        report.number(f"shortest time after {label}, s", shortest, min(pauses[key]), ROUNDED_TIMES)
        report.number(f"longest time after {label}, s", longest, max(pauses[key]), ROUNDED_TIMES)
    shortest, longest = find(protocol, r"then all launches of C2, (\d+) to (\d+) s later")
    report.number("shortest time between the two cars, s", shortest, min(pauses["other car"]), ROUNDED_TIMES)
    report.number("longest time between the two cars, s", longest, max(pauses["other car"]), ROUNDED_TIMES)
    by_hand, by_itself = find(protocol, r"(\d+) launches were fed by hand and (\d+) by the car itself")
    straight = sum(row["came_by_itself"] for row in launches)
    report.words("launches fed by hand", by_hand, str(len(launches) - straight))
    report.words("launches fed by the car itself", by_itself, str(straight))


def check_methods(report, wax):
    methods = read_text("docs/METHODS.md")
    report.heading("METHODS.md")
    runs = [row["part"] for row in wax]
    before, after = find(methods, r"(\d+) runs before and (\d+) after waxing")
    report.words("runs before the wax", before, str(runs.count("before")))
    report.words("runs after the wax", after, str(runs.count("after")))
    pause = find(methods, r"The first run after it came (\d+) s after the last run before it")[0]
    seconds = [float(row["seconds_in_clip"]) for row in wax]
    first_after = runs.index("after")
    report.number("pause for the wax, s", pause, SLOW_MOTION * (seconds[first_after] - seconds[first_after - 1]))


def check_front_page(report, launches, fitted, shape, pitch, wax, jumps):
    """README.md: the table at the top and the numbers of the investigation."""
    readme = read_text("README.md")
    report.heading("README.md")
    for label, rows, car in (
        ("Complete laps, first 10 launches of each combination", first_ten(launches), None),
        ("Complete laps, all launches that count", launches, None),
        ("Complete laps with the same car (C2), all that count", launches, "C2"),
    ):
        for track, written in zip("AB", table_row(readme, label, further=2)):
            report.words(f"{label}, {track}", written, laps(pick(rows, track, car=car)))
    gaps = next(row for row in shape if row["quantity"] == "gap")
    in_text = find(readme, r"the gap is ([\d.]+) mm on A and ([\d.]+) mm on B")
    for track, written, again in zip("AB", table_row(readme, "Gap at jump 3", further=2), in_text):
        report.number(f"gap, {track}, mm", (numbers(written) or [None])[0], float(gaps[track]))
        report.number(f"gap in the text, {track}, mm", again, float(gaps[track]))
    of_c2 = [row for row in fitted if row["car"] == "C2"]
    speed = np.array([float(row["speed_edge_jump_3_m_s"]) for row in of_c2])
    on_a = np.array([row["track"] == "A" for row in of_c2])
    needed, slow, fast = find(readme, r"at least ([\d.]+) m/s needed \| ([\d.]+) m/s \| ([\d.]+) m/s")
    passed = np.array([row["score"] in GOT_PAST_JUMP_3 for row in of_c2])
    report.number("speed C2 needs, m/s", needed, *speed_for_half(speed, passed))
    report.number("speed of C2, A, m/s", slow, speed[on_a].mean())
    report.number("speed of C2, B, m/s", fast, speed[~on_a].mean())
    for track, written in zip("AB", find(readme, r"reaches jump 3 with ([\d.]+) m/s on A and ([\d.]+) m/s on B")):
        report.number(f"speed of C2 in the text, {track}, m/s", written, speed[on_a == (track == "A")].mean())
    check_front_page_test(report, readme, launches)
    check_front_page_motor(report, readme, pitch)
    counted = [r for r in wax if r["wall_friction"]]
    usual, after = ([float(r["wall_friction"]) for r in counted if r["part"] == part] for part in ("before", "after"))
    more, less = find(readme, r"(\d+)% more friction in the first run, (\d+)% less in the last ten")
    report.number("first run after the wax, more friction, %", more, 100 * (after[0] / np.mean(usual) - 1))
    report.number("last ten, less friction, %", less, 100 * (1 - np.mean(after[-10:]) / np.mean(usual)))
    for run, group in (("before the wax", counted[:10]), ("after it", counted[-10:])):
        written = find(readme, rf"([\d.]+) m/s in the (?:ten laps|last ten) {run}")[0]
        times = np.array([float(row["time_54_cm_of_bend_ms"]) for row in group])
        report.number(
            f"average speed in the bend {run}, m/s", written, np.mean((BEND_54_CM[1] - BEND_54_CM[0]) / times)
        )
    in_a_row = find(readme, r"(\d+) complete laps in a row before the wax and (\d+) in a row after it")
    for part, written in zip(("before", "after"), in_a_row):
        longest = max(
            map(len, "".join("x" if r["result"] == "full lap" else " " for r in wax if r["part"] == part).split())
        )
        report.words(f"most laps in a row {part} the wax", written, str(longest))
    pattern = (
        r"On film, (\d+ of \d+) launches below 0\.91 m/s got past jump 3\. Above 0\.96 m/s it was (\d+ of \d+), "
        r"in between (\d+ of \d+)"
    )
    slow, fast, between = find(readme, pattern)
    film = past_by_speed([row for row in fitted if row["score"] != "-"])
    for where, there, here in zip(("below 0.91", "in between", "above 0.96"), (slow, between, fast), film):
        report.words(f"filmed, got past {where} m/s", there, here)
    pattern = (
        r"Of (1,000) jumps, (\d+ of \d+) got past below 0\.91 m/s and (\d+ of \d+) from 0\.96 m/s up, "
        r"in between (\d+ of \d+)"
    )
    count, slow, fast, between = find(readme, pattern)
    report.words("simulated jumps", count, f"{len(jumps):,}")
    for where, there, here in zip(
        ("below 0.91", "in between", "from 0.96"), (slow, between, fast), past_by_speed(jumps)
    ):
        report.words(f"simulated, got past {where} m/s", there, here)


def check_front_page_test(report, readme, launches):
    count, fewest, most = find(readme, r"We filmed (\d+) launches at 120 pictures per second, (\d+) to (\d+) for each")
    groups = Counter((row["track"], row["cells"], row["car"]) for row in launches)
    report.words("filmed launches", count, str(len(launches)))
    report.words("fewest launches of a combination", fewest, str(min(groups.values())))
    report.words("most launches of a combination", most, str(max(groups.values())))
    for track, written in zip("AB", find(readme, r"became a full lap: (\d+ of \d+)\. On B it was (\d+ of \d+)")):
        report.words(f"complete laps in the text, {track}", written, laps(pick(launches, track)))
    fell, stuck = find(readme, r"(\d+) cars fell down, (\d+) landed and got stuck")
    ended = Counter(row["score"] for row in first_ten(launches) if row["track"] == "A")
    report.words("first ten of each combination on A: fell down", fell, str(ended["M"]))
    report.words("first ten of each combination on A: got stuck", stuck, str(ended["B"]))


def check_front_page_motor(report, readme, pitch):
    alone = {(r["track"], r["cells"]): float(r["pitch_hz"]) for r in pitch if r["where"].startswith("motor alone")}
    number = r"([\d.]+)"
    written = find(readme, rf"{number} against {number} Hz with the Duracells, {number} against {number} Hz with the E")
    for (track, cells), there in zip((("A", "D"), ("B", "D"), ("A", "E"), ("B", "E")), written):
        report.number(f"pitch of motor {track}, {cells}, Hz", there, alone[track, cells])
    lower = sorted(100 * (1 - alone["A", cells] / alone["B", cells]) for cells in "DE")
    for there, here in zip(find(readme, r"Motor A hums (\d+) to (\d+)% lower"), lower):
        report.number("motor A lower than motor B, %", there, here)


def main():
    results, launches = read_text("docs/RESULTS.md"), read_launches()
    names = ("edge_speed_fitted.csv", "jump_3_shape.csv", "motor_pitch.csv", "wax_runs.csv")
    fitted, shape, pitch, wax = map(read_table, names)
    jumps, older_jumps = map(read_table, ("simulated_1000_jumps.csv", "simulated_jumps.csv"))
    report = Report()
    check_laps(report, results, launches)
    check_lead(report, results, launches)
    check_edge_speed(report, results, fitted)
    check_last_24_cm(report, results)
    check_shape(report, results, shape)
    check_motor_pitch(report, results, pitch)
    check_wax(report, results, read_text("docs/LIMITS.md"), wax, fitted)
    check_simulated(report, results, jumps, older_jumps, fitted, launches)
    check_counts(report, results, launches)
    check_limits(report, launches)
    check_protocol(report, launches)
    check_methods(report, wax)
    check_front_page(report, launches, fitted, shape, pitch, wax, jumps)

    agree = report.compared - len(report.different) - len(report.missing)
    print(f"\n{report.compared} numbers compared, {agree} are the same.")
    print("Not checked here, because the private photos and clips are needed: the table in 1.2, chapters 1.5, 1.8,")
    print(
        "2.1 and 2.2, rows 2 to 4 in the first table of 1.3 and the launch speeds in 1.6. README.md names their scripts."
    )
    for text, found in (("different", report.different), ("not found in the text", report.missing)):
        if found:
            print(f"\n{len(found)} {text}:")
            for what in found:
                print(f"  {what}")
    if report.different or report.missing:
        return 1
    print("\nEverything agrees.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
