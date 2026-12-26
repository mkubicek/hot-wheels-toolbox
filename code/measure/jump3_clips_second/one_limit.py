# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Does track A need another speed at jump 3 than track B? One limit for both on the time for the last 24 cm of road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/one_limit.py

Makes "one limit of 223 ms sorts 55 of 58 launches" in docs/RESULTS.md, chapter 1.3, and in docs/LIMITS.md the 2 to 5%
more or 2% less speed on A at equal time and the 3 +- 1 mm of the rear axle. check_results.py repeats the sorting with
last_24_cm_times.json.

Input   work/jump3_clips_second/all_speeds.json (all_times.py), work/jump3_clips/launches.json
Output  A minus B at equal time for speeds and places; for six measures the best limit and the number of mistakes
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


TIMES = {r["id"]: r for r in json.load(open("jump3_clips_second/all_speeds.json"))}
JUMP = {j["id"]: j for j in json.load(open("jump3_clips/launches.json"))["launches"]}
f = lambda x: np.nan if x is None else float(x)
rows = []
for i, r in TIMES.items():
    if not r["use"]:
        continue
    j = JUMP[i]
    s = j["series"]
    t = np.array([f(x) for x in s["t"]])
    d = np.array([f(x) for x in s["d_mid"]])
    ra = np.array([f(x) for x in s["d_rear_axle"]])
    ok = np.isfinite(t) & np.isfinite(d)
    at = lambda a, q: np.interp(a, t[ok], q[ok]) if t[ok].max() >= a else np.nan
    rows.append(
        (
            r["T"] == "A",
            r["car"] == "C2",
            r["sc"],
            f(r["e"]) - f(r["t358"]),
            f(r["ps"]),
            f(r["vm"]),
            f(r["va"]),
            f(r["vc"]),
            at(8, d),
            at(16, d),
            at(16, ra),
            f(r["t358"]) - f(r["t246"]),
        )
    )


def compare_at_equal_time(name, col, sel, unit="", pct=False):
    X = [q for q in rows if sel(q) and np.isfinite(q[3]) and np.isfinite(q[col])]
    a = np.array([q[0] for q in X], float)
    c = np.array([q[1] for q in X], float)
    x = np.array([q[3] - 27 for q in X])
    y = np.array([q[col] for q in X])
    y = np.log(y) if pct else y
    M = np.c_[np.ones(len(X)), x, a, c]
    M = M if c.std() > 0 else M[:, :3]
    p, _, _, _ = np.linalg.lstsq(M, y, rcond=None)
    s = np.sqrt(((y - M @ p) ** 2).sum() / (len(X) - M.shape[1]) * np.linalg.inv(M.T @ M).diagonal())
    k = 100 if pct else 1
    print("%-58s A minus B %+.2f +- %.2f %s (n %d)" % (name, p[2] * k, s[2] * k, "%" if pct else unit, len(X)))


landed = lambda q: q[2] in "BRXY-"
landed_c2 = lambda q: landed(q) and q[1]
print("at equal travel time over the last stretch of road:")
for nm, sel in (("both cars", landed), ("C2 only", landed_c2)):
    compare_at_equal_time("  time to pass the edge, " + nm, 4, sel, pct=True)
    compare_at_equal_time("  speed from all times, " + nm, 5, sel, pct=True)
    compare_at_equal_time("  speed from the jump, " + nm, 6, sel, pct=True)
    compare_at_equal_time("  speed from the second jump analysis, " + nm, 7, sel, pct=True)
    compare_at_equal_time("  middle of the car 8 frames after the edge (in flight), " + nm, 8, sel, "mm")
    compare_at_equal_time("  middle of the car 16 frames after the edge, " + nm, 9, sel, "mm")
    compare_at_equal_time("  rear axle 16 frames after the edge, " + nm, 10, sel, "mm")
# sorting stuck / through with one limit on each measure, landed cars only
for nm, c, sg in (
    ("travel time", 3, -1),
    ("time to pass the edge", 4, -1),
    ("speed from all times", 5, 1),
    ("speed from the jump", 6, 1),
    ("second jump analysis", 7, 1),
    ("rear axle 16 frames after the edge", 10, 1),
):
    X = [q for q in rows if landed(q) and np.isfinite(q[c])]
    y = np.array([q[2] != "B" for q in X])
    v = sg * np.array([q[c] for q in X])
    A = np.array([q[0] for q in X])
    z = np.sort(v)
    cut = [(z[k] + z[k + 1]) / 2 for k in range(len(z) - 1)]
    e = [((v > q) != y).sum() for q in cut]
    k = int(np.argmin(e))
    print(
        "one limit for all on %-36s wrong %d of %d (A %d, B %d), limit %.2f"
        % (nm, e[k], len(X), ((v > cut[k]) != y)[A].sum(), ((v > cut[k]) != y)[~A].sum(), sg * cut[k])
    )
