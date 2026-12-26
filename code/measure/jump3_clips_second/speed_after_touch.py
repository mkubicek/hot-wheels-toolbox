# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""How much of its speed the car keeps right after the nose touches the lower road (docs/RESULTS.md, chapter 1.5).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/speed_after_touch.py

Input   the same as launch_speeds.py
Output  share of the flight speed that is left, per group; speed at which the rear axle would reach the limit place
Time    about 2 seconds

The two readings are 0.67 on A and 0.90 on B from the tail places, and 0.85 on A and 1.02 on B from the first
analysis. The numbers in the document, 80 and 97%, are a judgement between them (collect_results.py). The +- 7 and +-
6 typed there are about the scatter between launches, not standard errors.

In the output "mine" is this second analysis and "theirs" or "claimed" is the first one in jump3_clips/.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips_second.landing_road import landing_edge
from jump3_clips_second.launch_speeds import FIRST_RESULTS, FIRST_SPEEDS, LANDED, RESULTS, SPEEDS, group_of
from jump3_clips_second.ramp_edge import edge_place
from jump3_clips_second.rolling_model import PICTURE_TIME, motion

print(
    "\n=== forward speed between the nose contact and the landing of the rear wheels, own measurement (mechanics up "
    "to the contact, tail place 4.6..6.7 frames after it)"
)
rows = []
for f in LANDED:
    q = RESULTS[f]["tail"]
    x = RESULTS[f]["fix"]["x"]
    t = f[0]
    L = edge_place(t, x[3])
    tr, off, _ = motion(t, x[1], x[3], x[2], x[4], tmax=0.13)
    tc = RESULTS[f]["fix"]["tc"]
    dr0 = np.interp(tc * PICTURE_TIME, tr[:, 0], tr[:, 1]) - landing_edge(t, 0)
    th0 = np.interp(tc * PICTURE_TIME, tr[:, 0], tr[:, 3])
    a = np.array([[u, (v if v is not None else np.nan)] for u, v in q], float)
    m = (a[:, 0] >= 4.6) & (a[:, 0] <= 6.7) & np.isfinite(a[:, 1])
    if m.sum() < 1:
        continue
    d1 = np.mean(a[m, 1]) - landing_edge(t, 0)
    t1 = np.mean(a[m, 0])
    com = (d1 + 21.7) - (dr0 + 21.7 * np.cos(th0) + 0.8 * np.sin(th0))
    v = com / t1 * 119.974 / 1000
    # their series, same interval
    s = FIRST_RESULTS[f]["series"]
    k = np.array(s["on_frame"], float)
    y = np.array([np.nan if z is None else z for z in s["d_com"]], float)
    kc = FIRST_RESULTS[f]["on_frame_at_t0"] + (FIRST_RESULTS[f]["t_contact"] or np.nan)
    vt = (np.interp(kc + 5, k, y) - np.interp(kc, k, y)) / 5 * 119.974 / 1000 if np.isfinite(kc) else np.nan
    rows.append(
        (f, group_of(f), FIRST_RESULTS[f]["outcome"], SPEEDS[f], dr0, d1, v, v / SPEEDS[f], vt, vt / FIRST_SPEEDS[f])
    )
for G_ in (("A", "C2"), ("B", "C2"), ("B", "C1")):
    for lo, hi in ((0.80, 0.87), (0.87, 0.915), (0.915, 0.97), (0.97, 1.1)):
        a = np.array([r[3:] for r in rows if r[1] == G_ and lo <= r[3] < hi], float)
        if len(a):
            print(
                G_,
                "%.3f-%.3f" % (lo, hi),
                len(a),
                "v %.3f | rear axle at contact %.1f, after 5.7 frames %.1f past lip | speed in between %.2f = %.2f "
                "of flight (sd %.2f) | theirs over 5 frames %.2f = %.2f (sd %.2f)"
                % (
                    np.mean(a[:, 0]),
                    np.mean(a[:, 1]),
                    np.mean(a[:, 2]),
                    np.nanmedian(a[:, 3]),
                    np.nanmedian(a[:, 4]),
                    np.nanstd(a[:, 4]),
                    np.nanmedian(a[:, 5]),
                    np.nanmedian(a[:, 6]),
                    np.nanstd(a[:, 6]),
                ),
            )
for t in "AB":
    a = np.array([r[3:] for r in rows if r[1][0] == t], float)
    print(
        t,
        "all",
        len(a),
        "mine %.3f sd %.3f se %.3f | theirs %.3f sd %.3f se %.3f"
        % (
            np.nanmedian(a[:, 4]),
            np.nanstd(a[:, 4]),
            np.nanstd(a[:, 4]) / len(a) ** 0.5,
            np.nanmedian(a[:, 6]),
            np.nanstd(a[:, 6]),
            np.nanstd(a[:, 6]) / len(a) ** 0.5,
        ),
    )
print("\n=== speed needed so that the rear axle comes down at the dividing place")

rr = []
for f in LANDED:
    q = RESULTS[f]["tail"]
    a = np.array([[u, (v if v is not None else np.nan)] for u, v in q], float)
    m = (a[:, 0] >= 4.6) & (a[:, 0] <= 6.7) & np.isfinite(a[:, 1])
    mine = np.mean(a[m, 1]) - landing_edge(f[0], 0) if m.any() else np.nan
    s = FIRST_RESULTS[f]["series"]
    tt = np.array(s["t"]) - (FIRST_RESULTS[f]["t_contact"] or np.nan)
    dr = np.array([np.nan if v is None else v for v in s["d_rear_axle"]], float) - (57.5 if f[0] == "A" else 57.3)
    e = (tt >= 4.6) & (tt <= 6.7)
    th = np.nanmean(dr[e]) if e.any() else np.nan
    rr.append((f, group_of(f), FIRST_RESULTS[f]["outcome"] == "through", SPEEDS[f], FIRST_SPEEDS[f], mine, th))
rng = np.random.default_rng(1)
for nm, iv, ip, cut in (("mine", 3, 5, -2.5), ("theirs", 4, 6, -0.5)):
    for G_ in (("A", "C2"), ("B", "C2"), ("B", "C1")):
        a = np.array([(r[iv], r[ip]) for r in rr if r[1] == G_], float)
        a = a[np.isfinite(a).all(1)]
        b = np.polyfit(a[:, 0], a[:, 1], 1)
        bs = []
        for _ in range(2000):
            q = a[rng.integers(0, len(a), len(a))]
            c = np.polyfit(q[:, 0], q[:, 1], 1)
            bs.append((cut - c[1]) / c[0] if c[0] > 5 else np.nan)
        print(
            nm,
            G_,
            len(a),
            "place = %.1f + %.0f*(v-0.9); reaches the cut (%.1f mm) at v = %.3f (68 %%: %.3f..%.3f)"
            % (np.polyval(b, 0.9), b[0], cut, (cut - b[1]) / b[0], *np.nanpercentile(bs, [16, 84])),
            "scatter %.1f mm" % np.std(a[:, 1] - np.polyval(b, a[:, 0])),
        )
    # common slope, two offsets
    a = np.array([(r[iv], r[ip], r[1][0] == "A", r[1][1] == "C1") for r in rr], float)
    a = a[np.isfinite(a).all(1)]
    A = np.c_[np.ones(len(a)), a[:, 0] - 0.9, a[:, 2], a[:, 3]]
    c, res, _, _ = np.linalg.lstsq(A, a[:, 1], rcond=None)
    e = a[:, 1] - A @ c
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (e @ e) / (len(a) - 4))
    print(
        nm,
        "common slope %.0f+-%.0f mm per m/s; A against B at equal speed %.1f+-%.1f mm; C1 against C2 %.1f+-%.1f mm"
        % (c[1], se[1], c[2], se[2], c[3], se[3]),
    )
