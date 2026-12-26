# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Speeds of all launches in the second analysis of the jump, and the limits that sort them.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/launch_speeds.py

Input   work/jump3_clips_second/all_<first>.json (track_launches.py), work/jump3_clips/launches.json
Output  a table per group with the medians (A C1 0.744, A C2 0.878, B C1 0.863, B C2 0.946 m/s) and their ratio to the
        first analysis (1.02 to 1.04), the best limits, work/jump3_clips_second/speeds.json
Time    about 1 second

The speeds in docs/RESULTS.md, chapter 1.3, are not these but the ones of the first analysis times 1.025, see
collect_results.py.

In the output "mine" is this second analysis and "theirs" or "claimed" is the first one in jump3_clips/.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips_second.camera_and_places import FOLDER

FIRST_RESULTS = {x["id"]: x for x in json.load(open("jump3_clips/launches.json"))["launches"]}
RESULTS = {}
for f in glob.glob(FOLDER + "all_*.json"):
    RESULTS.update(json.load(open(f)))
RESULTS = {k: RESULTS[k] for k in FIRST_RESULTS if k in RESULTS and RESULTS[k] and FIRST_RESULTS[k]["use"]}
IDS = list(RESULTS)
print(len(IDS), "launches")
group_of = lambda f: (f[0], FIRST_RESULTS[f]["car"])
median = lambda a: np.nanmedian(np.array(a, float))
scatter = lambda a: 1.48 * np.nanmedian(np.abs(np.array(a, float) - np.nanmedian(np.array(a, float))))
SPEEDS = {f: RESULTS[f]["fix"]["x"][1] / 1000 for f in IDS}
SPEEDS_FREE_DRIFT = {f: RESULTS[f]["free"]["x"][1] / 1000 for f in IDS}
FIRST_SPEEDS = {f: FIRST_RESULTS[f]["v_takeoff_m_s"] for f in IDS}
for G_ in (("A", "C2"), ("B", "C2"), ("B", "C1"), ("A", "C1")):
    L = [f for f in IDS if group_of(f) == G_]
    a = np.array(
        [
            [
                SPEEDS[f],
                FIRST_SPEEDS[f],
                SPEEDS[f] / FIRST_SPEEDS[f],
                SPEEDS_FREE_DRIFT[f] / FIRST_SPEEDS[f],
                RESULTS[f]["free"]["x"][2],
                RESULTS[f]["fix"]["tc"] - RESULTS[f]["fix"]["tn"],
                RESULTS[f]["fix"]["x"][0]
                + RESULTS[f]["fix"]["tc"]
                - FIRST_RESULTS[f]["on_frame_at_t0"]
                - (FIRST_RESULTS[f]["t_contact"] or np.nan),
                FIRST_RESULTS[f]["t_contact"] or np.nan,
                RESULTS[f]["fix"]["place"],
                FIRST_RESULTS[f]["d_contact_minus_lip"]
                if FIRST_RESULTS[f]["d_contact_minus_lip"] is not None
                else np.nan,
                RESULTS[f]["fix"]["pitch"],
                FIRST_RESULTS[f]["pitch_at_contact_deg"] or np.nan,
                np.degrees(RESULTS[f]["fix"]["off"][1]),
                FIRST_RESULTS[f]["pitch_at_rear_off_deg"] or np.nan,
                RESULTS[f]["fix"]["off"][2],
                FIRST_RESULTS[f]["pitch_rate_rad_s"] or np.nan,
                (RESULTS[f]["fix"]["x"][0] + RESULTS[f]["fix"]["off"][0] * 119.974)
                - FIRST_RESULTS[f]["on_frame_at_t0"],
                FIRST_RESULTS[f]["t_rear_axle_off"] or np.nan,
                RESULTS[f]["fix"]["mn"],
                RESULTS[f]["fix"]["x"][0] + RESULTS[f]["fix"]["tn"] - FIRST_RESULTS[f]["on_frame_at_t0"],
                RESULTS[f]["fix"]["x"][5],
            ]
            for f in L
        ],
        float,
    )
    print(
        G_,
        len(L),
        "v mine %.3f(%.3f) theirs %.3f(%.3f) ratio %.3f(%.3f) free-m ratio %.3f(%.3f), m %.3f(%.3f)"
        % (
            median(a[:, 0]),
            scatter(a[:, 0]),
            median(a[:, 1]),
            scatter(a[:, 1]),
            median(a[:, 2]),
            scatter(a[:, 2]),
            median(a[:, 3]),
            scatter(a[:, 3]),
            median(a[:, 4]),
            scatter(a[:, 4]),
        ),
        "corr %.3f" % np.corrcoef(a[:, 0], a[:, 1])[0, 1],
        "\n      contact after own nose zero %.2f(%.2f), abs. minus theirs %+.2f(%.2f), theirs %.2f; place "
        "%.1f(%.1f) theirs %.1f; pitch %.1f(%.1f) theirs %.1f"
        % (
            median(a[:, 5]),
            scatter(a[:, 5]),
            median(a[:, 6]),
            scatter(a[:, 6]),
            median(a[:, 7]),
            median(a[:, 8]),
            scatter(a[:, 8]),
            median(a[:, 9]),
            median(a[:, 10]),
            scatter(a[:, 10]),
            median(a[:, 11]),
        ),
        "\n      rear axle off: pitch %.1f theirs %.1f; rate %.1f theirs %.1f; time on their zero %.2f theirs %.2f; "
        "belly room %.2f; own zero - theirs %+.2f(%.2f); height offset %.2f"
        % (
            median(a[:, 12]),
            median(a[:, 13]),
            median(a[:, 14]),
            median(a[:, 15]),
            median(a[:, 16]),
            median(a[:, 17]),
            median(a[:, 18]),
            median(a[:, 19]),
            scatter(a[:, 19]),
            median(a[:, 20]),
        ),
    )
print()


def best_limit(L, SPEEDS, nm):
    s = sorted((SPEEDS[f], FIRST_RESULTS[f]["outcome"] == "through", f) for f in L)
    v = np.array([a[0] for a in s])
    y = np.array([a[1] for a in s])
    c = np.r_[v[0] - 0.02, (v[1:] + v[:-1]) / 2, v[-1] + 0.02]
    w = [int((y[v < q]).sum() + (~y[v >= q]).sum()) for q in c]
    m = min(w)
    cs = c[np.array(w) == m]
    print(
        "  ",
        nm,
        len(L),
        "stalls up to %s, through from %s; best limit %.3f..%.3f with %d wrong"
        % (
            max([a for a in s if not a[1]], default=("-",))[::2],
            min([a for a in s if a[1]], default=("-",))[::2],
            cs.min(),
            cs.max(),
            m,
        ),
    )
    # logistic with width
    best = None
    for c0 in np.arange(0.80, 1.05, 0.002):
        for wd in (0.002, 0.004, 0.006, 0.01, 0.015, 0.02, 0.03, 0.04):
            p = 1 / (1 + np.exp(-(v - c0) / wd))
            p = np.clip(p, 0.01, 0.99)
            l = np.log(np.where(y, p, 1 - p)).sum()
            if best is None or l > best[0]:
                best = (l, c0, wd)
    print("      soft limit %.3f width %.3f logL %.2f" % (best[1], best[2], best[0]))
    return best


LANDED = [f for f in IDS if FIRST_RESULTS[f]["outcome"] != "missed"]
for nm, W in (("mine, m fixed", SPEEDS), ("mine, m free", SPEEDS_FREE_DRIFT), ("theirs", FIRST_SPEEDS)):
    print(nm)
    a = best_limit([f for f in LANDED if group_of(f) == ("A", "C2")], W, "A C2")
    b = best_limit([f for f in LANDED if group_of(f) == ("B", "C2")], W, "B C2")
    c = best_limit([f for f in LANDED if group_of(f) == ("B", "C1")], W, "B C1")
    d = best_limit([f for f in LANDED if f[0] == "B"], W, "B all")
    e = best_limit([f for f in LANDED if group_of(f)[1] == "C2"], W, "C2 both tracks")
    h = best_limit(LANDED, W, "all")
    print(
        "   one limit for all: logL %.2f; own limit per track %.2f; per group %.2f"
        % (h[0], a[0] + d[0], a[0] + b[0] + c[0])
    )
print("missed / not missed")
for nm, W in (("mine", SPEEDS), ("theirs", FIRST_SPEEDS)):
    for G_ in (("A", "C1"), ("A", "C2"), ("B", "C1")):
        L = [f for f in IDS if group_of(f) == G_]
        print(
            "  ",
            nm,
            G_,
            "missed up to",
            max([(W[f], f) for f in L if FIRST_RESULTS[f]["outcome"] == "missed"], default="-"),
            "reaches road from",
            min([(W[f], f) for f in L if FIRST_RESULTS[f]["outcome"] != "missed"], default="-"),
        )
json.dump({f: [SPEEDS[f], SPEEDS_FREE_DRIFT[f], FIRST_SPEEDS[f]] for f in IDS}, open(FOLDER + "speeds.json", "w"))
