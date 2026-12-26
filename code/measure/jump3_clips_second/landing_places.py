# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Where the rear axle comes down. Makes the column "Second analysis" of the last table in docs/RESULTS.md, chapter 1.5.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/landing_places.py

Input   the same as launch_speeds.py
Output  median and scatter per group, 4.6 to 6.7 pictures (about 47 ms) after the nose touches: about -9, -5.5, +4 and
        +7 mm; all launches; the best limit for the place: 2.5 mm short of the edge, 3 of 58 launches wrong
Time    about 2 seconds

In the output "mine" is this second analysis and "theirs" or "claimed" is the first one in jump3_clips/.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips_second.landing_road import landing_edge
from jump3_clips_second.launch_speeds import FIRST_RESULTS, LANDED, RESULTS, SPEEDS, group_of, median, scatter

print("\n\n=== after the landing, tail method, all launches")
TO_METRES_PER_SECOND = 119.974 / 1000
rows = []


def speed_between(t, y, a, b):
    m = (t >= a) & (t <= b) & np.isfinite(y)
    return np.polyfit(t[m], y[m], 1)[0] * TO_METRES_PER_SECOND if m.sum() >= 4 else np.nan


for f in LANDED:
    q = RESULTS[f]["tail"]
    if isinstance(q, str):
        continue
    t = np.array([a[0] for a in q])
    d = np.array([np.nan if a[1] is None else a[1] for a in q]) - landing_edge(f[0], 0)
    s = FIRST_RESULTS[f]["series"]
    tt = np.array(s["t"]) - FIRST_RESULTS[f]["t_contact"] if FIRST_RESULTS[f]["t_contact"] else None
    dr = np.array([np.nan if v is None else v for v in s["d_rear_axle"]], float) - (57.5 if f[0] == "A" else 57.3)
    e = (t >= 4.6) & (t <= 6.7)
    mine = np.nanmean(d[e])
    th = np.nanmean(dr[(tt >= 4.6) & (tt <= 6.7)]) if tt is not None else np.nan
    m7 = np.nanmean(d[(t >= 6.7) & (t <= 8.8)])
    t7 = np.nanmean(dr[(tt >= 6.7) & (tt <= 8.8)]) if tt is not None else np.nan
    rows.append(
        (
            f,
            group_of(f),
            FIRST_RESULTS[f]["outcome"],
            SPEEDS[f],
            mine,
            th,
            m7,
            t7,
            speed_between(t, d, 7.4, 13),
            FIRST_RESULTS[f]["v_landed_m_s"],
            speed_between(t, d, 10, 25),
            FIRST_RESULTS[f]["v_settled_m_s"],
            speed_between(t, d, 4.6, 9.2),
            speed_between(tt, dr, 4.6, 9.2) if tt is not None else np.nan,
        )
    )
G2 = [(("A", "C2"), "stalled"), (("B", "C1"), "stalled"), (("B", "C1"), "through"), (("B", "C2"), "through")]
for G_, o_ in G2:
    a = np.array([[x if x is not None else np.nan for x in r[3:]] for r in rows if r[1] == G_ and r[2] == o_], float)
    print(
        G_,
        o_,
        len(a),
        "| rear axle past lip 5-6.5 frames after contact: mine %.1f(%.1f) theirs %.1f; at 7-8.5: mine %.1f(%.1f) "
        "theirs %.1f | speed 7.5-13: mine %.2f(%.2f) claimed %.2f | 10-25: mine %.2f(%.2f) claimed %.2f | 4.6-9.2: "
        "mine %.2f theirs %.2f"
        % (
            median(a[:, 1]),
            scatter(a[:, 1]),
            median(a[:, 2]),
            median(a[:, 3]),
            scatter(a[:, 3]),
            median(a[:, 4]),
            median(a[:, 5]),
            scatter(a[:, 5]),
            median(a[:, 6]),
            median(a[:, 7]),
            scatter(a[:, 7]),
            median(a[:, 8]),
            median(a[:, 9]),
            median(a[:, 10]),
        ),
    )
for r in sorted(rows, key=lambda r: (r[1], r[3])):
    print(
        r[0],
        r[1],
        r[2][:7],
        "v %.3f | rear axle past lip at 5-6.5: %.1f (theirs %.1f) at 7-8.5: %.1f (%.1f) | v 7.5-13 %.2f (%s)"
        % (r[3], r[4], r[5], r[6], r[7], r[8], r[9]),
    )
# separation of outcomes by the place of the rear axle
for nm, i in (("mine 5-6.5", 4), ("theirs 5-6.5", 5), ("mine 7-8.5", 6), ("theirs 7-8.5", 7)):
    a = [(r[i], r[2] == "through") for r in rows if np.isfinite(r[i])]
    best = min(((sum(1 for v, y in a if (v > c) != y)), c) for c in np.arange(-15, 25, 0.5))
    print(nm, "best cut at %.1f mm: %d of %d wrong" % (best[1], best[0], len(a)))
