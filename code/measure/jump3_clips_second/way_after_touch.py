# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Way of the car in the 5 pictures after the nose touches, against the 5 pictures before, for A and B at equal time.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/way_after_touch.py

Makes "at equal time before the edge the gap is 13 +- 2 percentage points" in docs/RESULTS.md, chapter 1.5 (output:
-0.129 +- 0.018).

Input   work/jump3_clips_second/all_speeds.json (all_times.py), work/jump3_clips/launches.json
Output  way before and after the touch per group, and the difference between A and B at equal time for the last 24 cm
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


np.set_printoptions(linewidth=200, precision=2, suppress=True)
TIMES = {r["id"]: r for r in json.load(open("jump3_clips_second/all_speeds.json"))}
JUMP = json.load(open("jump3_clips/launches.json"))["launches"]
number = lambda x: np.nan if x is None else float(x)
out = []
for j in JUMP:
    if not j["use"]:
        continue
    r = TIMES[j["id"]]
    s = j["series"]
    T1 = number(r["e"]) - number(r["t358"])
    tc = number(j["t_contact"])
    if isinstance(s, dict):
        t = np.array([number(x) for x in s[[k for k in s if k in ("t", "frame", "frames", "f")][0]]])
        d = np.array([number(x) for x in s["d_mid"]])
        yaw = np.array([number(x) for x in s.get("yaw", s.get("yaw_deg", [np.nan] * len(t)))])
    else:
        t = np.array([number(x["t"]) for x in s])
        d = np.array([number(x["d_mid"]) for x in s])
    ok = np.isfinite(t) & np.isfinite(d)
    t, d = t[ok], d[ok]
    if len(t) < 12 or not np.isfinite(tc) or t.max() < tc + 6:
        continue
    g = lambda a: np.interp(a, t, d)
    out.append(
        (
            j["track"],
            j["car"],
            r["sc"],
            T1,
            g(tc) - g(tc - 5),
            g(tc + 5) - g(tc),
            g(tc + 3) - g(tc),
            g(tc + 5.6),
            j["id"],
            number(j["v_takeoff_m_s"]),
        )
    )
print(len(out), "launches with a full series")
for key, sel in (
    ("A C2 stuck", ("A", "C2", "B")),
    ("B C1 stuck", ("B", "C1", "B")),
    ("B C1 through", ("B", "C1", "RXY-")),
    ("B C2 through", ("B", "C2", "RXY-")),
):
    g = [o for o in out if o[0] == sel[0] and o[1] == sel[1] and o[2] in sel[2]]
    if not g:
        continue
    a = np.array([[o[3], o[4], o[5], o[6], o[7]] for o in g])
    k = a[:, 2] / a[:, 1]
    k3 = a[:, 3] / a[:, 1] * 5 / 3
    print(
        "%-13s n=%2d T1 %.2f | way in 5 frames before contact %.1f mm, after %.1f mm, ratio %.3f +- %.3f, first 3 "
        "frames %.3f +- %.3f | middle of the car 5.6 frames after contact %.1f +- %.1f mm"
        % (
            key,
            len(g),
            np.median(a[:, 0]),
            np.median(a[:, 1]),
            np.median(a[:, 2]),
            np.median(k),
            k.std() / len(k) ** 0.5 * 1.25,
            np.median(k3),
            k3.std() / len(k3) ** 0.5 * 1.25,
            np.median(a[:, 4]),
            a[:, 4].std(),
        )
    )
# at equal travel time T1 (scale-free): ratio after/before, A against B
A = np.array([(o[3], o[5] / o[4], o[7], o[5] / o[4]) for o in out if o[0] == "A" and o[1] == "C2" and o[2] == "B"])
B = np.array([(o[3], o[5] / o[4], o[7]) for o in out if o[0] == "B" and o[2] in "BRXY-"])
for lo, hi in ((25.8, 26.8), (26.7, 27.3), (27.3, 28.3)):
    a = A[(A[:, 0] >= lo) & (A[:, 0] < hi)]
    b = B[(B[:, 0] >= lo) & (B[:, 0] < hi)]
    print(
        "T1 %.1f-%.1f: ratio A %s (n %d), B %s (n %d) | place after 5.6 frames A %s, B %s"
        % (
            lo,
            hi,
            "%.2f" % np.median(a[:, 1]) if len(a) else "-",
            len(a),
            "%.2f" % np.median(b[:, 1]) if len(b) else "-",
            len(b),
            "%.0f" % np.median(a[:, 2]) if len(a) else "-",
            "%.0f" % np.median(b[:, 2]) if len(b) else "-",
        )
    )
X = np.vstack(
    [np.c_[A[:, 0] - 27, np.ones(len(A)), A[:, 1], A[:, 2]], np.c_[B[:, 0] - 27, np.zeros(len(B)), B[:, 1], B[:, 2]]]
)
M = np.c_[np.ones(len(X)), X[:, 0], X[:, 1]]
for n, c in (("ratio after/before", 2), ("place of the car middle 5.6 frames after contact, mm", 3)):
    p, res, _, _ = np.linalg.lstsq(M, X[:, c], rcond=None)
    s = np.sqrt(((X[:, c] - M @ p) ** 2).sum() / (len(X) - 3) * np.linalg.inv(M.T @ M).diagonal())
    print("%s at equal T1: A minus B = %.3f +- %.3f (slope per frame %.3f)" % (n, p[2], s[2], p[1]))
