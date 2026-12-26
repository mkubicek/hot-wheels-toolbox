# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Times for the last 24 cm of road before the edge, sorted per group. Makes the second table of docs/RESULTS.md, 1.3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/same_road_times.py

Input   work/jump3_clips_second/all_speeds.json (all_times.py)
Output  sorted times (in pictures, 1/120 s) and speeds; how much slower C2 is on A by five measures; speed at equal time
Time    about 1 second

The times in the first block are the ones in ../last_24_cm_times.json. The ratio B/A of 1.107 +- 0.011 gives the "10
+- 1%" in the document.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


LAUNCHES = json.load(open("jump3_clips_second/all_speeds.json"))
LAUNCHES = [r for r in LAUNCHES if r["use"]]
number = lambda r, k: np.nan if r[k] is None else float(r[k])
for r in LAUNCHES:
    r["T1"] = number(r, "e") - number(r, "t358")
    r["T0"] = number(r, "t358") - number(r, "t246")
group = lambda T_, c, s: [r for r in LAUNCHES if r["T"] == T_ and r["car"] == c and r["sc"] in s]


def show_sorted(name, key, g, rev=False):
    v = np.array(sorted([number(r, key) for r in g if np.isfinite(number(r, key))], reverse=rev))
    print("  %-14s" % name, " ".join("%.2f" % x for x in v))


sets = (
    ("A C2 stuck", group("A", "C2", "B")),
    ("B C1 stuck", group("B", "C1", "B")),
    ("B C1 through", group("B", "C1", "RXY-")),
    ("B C2 through", group("B", "C2", "RXY-")),
)
for key, t in (
    ("T1", "time 358 deg -> edge, frames (small = fast; same road on both tracks)"),
    ("ps", "time the car needs to pass the edge, frames"),
    ("vm", "speed from all times"),
    ("va", "speed from the jump"),
    ("vc", "speed from the second jump analysis"),
):
    print(t)
    [show_sorted(n, key, g, key[0] == "v") for n, g in sets]
# how do the measures compare with each other: ratio B/A for C2
for key in ("T1", "ps", "vm", "va", "vc"):
    a = np.array([number(r, key) for r in group("A", "C2", "B")])
    b = np.array([number(r, key) for r in group("B", "C2", "RXY-")])
    q = np.nanmean(b) / np.nanmean(a) if key[0] == "v" else np.nanmean(a) / np.nanmean(b)
    rng = np.random.default_rng(0)
    bs = [(np.nanmean(rng.choice(b, len(b))) / np.nanmean(rng.choice(a, len(a)))) for _ in range(2000)]
    bs = bs if key[0] == "v" else [1 / x for x in bs]  # a time: its ratio is the other way round
    print("B/A speed ratio C2 by %s: %.3f +- %.3f" % (key, q, np.std(bs)))
# relation between T1 and each speed, per track
for key in ("vm", "va", "vc"):
    for T_ in "AB":
        g = [
            r
            for r in LAUNCHES
            if r["T"] == T_ and r["sc"] in "BRXY-M" and np.isfinite(r["T1"]) and np.isfinite(number(r, key))
        ]
        x = np.log([r["T1"] for r in g])
        y = np.log([number(r, key) for r in g])
        p = np.polyfit(x - np.log(27), y, 1)
        print(
            key,
            T_,
            "speed at T1=27 frames %.3f, exponent %.2f, scatter %.1f %%, n %d"
            % (np.exp(p[1]), p[0], 100 * np.std(y - np.polyval(p, x - np.log(27))), len(g)),
        )
