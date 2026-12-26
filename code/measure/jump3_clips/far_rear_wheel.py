# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Where the low rear wheel comes down, measured from the edge of the lower road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/far_rear_wheel.py

Makes the column "First analysis" of the last table in docs/RESULTS.md, chapter 1.5: -8.8, -7.8, -0.9 and -1.3 mm.

Input   work/jump3_clips/trk7/ (track_roll.py), scal.pkl
Output  medians and scatter per group, all places sorted, the best limit for the place and for the speeds
Time    about 4 seconds
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.landing import BY_LAUNCH, read_roll_track
from jump3_clips.painted_car import DEGREE
from jump3_clips.road_contact import LANDING_EDGE, WHEEL_RADIUS
from jump3_clips.speed_limits import take_off_speed
from jump3_clips.split_limit import best_split
from jump3_clips.track_roll import road_surface


def far_wheel_touch(o, z, lev=0.5):
    """place of the far rear wheel when its bottom comes down to road level (straight on from the 3 frames before), its
    smallest distance to the lip corner minus the wheel radius, roll/pitch/yaw then
    """
    T = o["track"]
    K = z["k"]
    tc = z["tc"]
    c = z["cen"][:, 3]
    n = c[:, 2]
    air = np.array([a[1] - WHEEL_RADIUS - road_surface(T, max(a[0], LANDING_EDGE[T][0]), a[2]) for a in c])
    j = next((a for a in range(1, len(K)) if K[a] > tc + 2 and air[a] < lev + 1.0), None)
    if j is None:
        return None
    q = [a for a in range(max(0, j - 3), j + (1 if air[j] > lev else 0)) if K[a] > tc + 0.5]
    if len(q) < 2:
        return None
    pa = np.polyfit(K[q], air[q], 1)
    pd = np.polyfit(K[q], c[q, 0], 1)
    t0 = (lev - pa[1]) / pa[0]
    f = lambda y: np.interp(t0, K, y)
    lip = LANDING_EDGE[T][0]
    y0 = road_surface(T, lip, n[j])
    ds = np.hypot(c[:, 0] - lip, c[:, 1] - y0) - WHEEL_RADIUS
    w = (c[:, 0] < lip + 0.5) & (K > tc + 2)
    # clearance when the wheel centre passes the lip: height of the wheel bottom over the road there
    i = next((a for a in range(1, len(K)) if K[a] > tc + 2 and c[a - 1, 0] <= lip < c[a, 0]), None)
    clr = np.nan
    if i is not None:
        u = (lip - c[i - 1, 0]) / (c[i, 0] - c[i - 1, 0])
        clr = air[i - 1] * (1 - u) + air[i] * u
    return dict(
        t=t0 - tc,
        d=np.polyval(pd, t0) - lip,
        v=pd[0],
        vz=pa[0],
        dist=ds[w].min() if w.any() else np.nan,
        roll=f(z["P"][:, 5]) / DEGREE,
        pitch=f(z["P"][:, 2]) / DEGREE,
        yaw=f(z["P"][:, 3]) / DEGREE,
        clr=clr,
        n=f(n),
    )


if __name__ == "__main__":
    trk = sys.argv[1] if len(sys.argv) > 1 else "trk7"
    R = []
    for key, o in BY_LAUNCH.items():
        if key in (("A-D-1", 11), ("B-D-3", 5)):
            continue
        z = read_roll_track(key, trk)
        if z is None:
            continue
        r = far_wheel_touch(o, z)
        if r is None:
            continue
        c = z["com"][:, 0]
        K = z["k"]
        tc = z["tc"]
        m = (K >= tc + 7.5) & (K <= tc + 13)
        m1 = (K >= tc + 0.5) & (K <= tc + 4.6)
        m0 = K <= tc + 0.2
        r.update(
            g=o["track"] + o["car"],
            sc=o["sc"],
            v0=take_off_speed(o)[0],
            va=np.polyfit(K[m], c[m], 1)[0] if m.sum() > 3 else np.nan,
            v1=np.polyfit(K[m1], c[m1], 1)[0],
            key=key,
        )
        R.append(r)
    X = [r for r in R if r["sc"] != "M"]
    md = lambda q, n: (
        "%.1f(%.1f)"
        % (
            np.nanmedian([r[n] for r in q]),
            1.48 * np.nanmedian(np.abs(np.array([r[n] for r in q]) - np.nanmedian([r[n] for r in q]))),
        )
    )
    for g, f in (
        ("AC2 stall", lambda r: r["g"] == "AC2"),
        ("BC1 stall", lambda r: r["g"] == "BC1" and r["sc"] == "B"),
        ("BC1 thru", lambda r: r["g"] == "BC1" and r["sc"] != "B"),
        ("BC2 thru", lambda r: r["g"] == "BC2"),
    ):
        q = [r for r in X if f(r)]
        print(
            g,
            len(q),
            " ".join(
                n + " " + md(q, n)
                for n in ("v0", "v1", "t", "d", "v", "vz", "roll", "pitch", "yaw", "clr", "dist", "va", "n")
            ),
        )
    print("place of the far rear wheel at road level, minus lip (mm), sorted")
    for g in ("AC2", "BC1", "BC2"):
        q = sorted([r for r in X if r["g"] == g], key=lambda r: r["d"])
        print(g, " ".join("%.1f%s" % (r["d"], r["sc"]) for r in q))
    y = np.array([r["sc"] != "B" for r in X])
    G_ = np.array([r["g"] for r in X])
    for n in ("d", "clr", "v0", "v1"):
        x = np.array([r[n] for r in X])
        for nm, m in (("C2", G_ != "BC1"), ("B C1", G_ == "BC1"), ("all", np.ones(len(X), bool))):
            print(n, nm, "fewest wrong %d at %.2f..%.2f of %d" % best_split(x[m], y[m]))
    d = np.array([r["d"] for r in X])
    va = np.array([r["va"] for r in X])
    v0 = np.array([r["v0"] for r in X])
    ok = np.isfinite(d) & np.isfinite(va)
    from scipy.stats import spearmanr

    print(
        "rank correlation of the speed after the landing with: place %.2f, take-off speed %.2f"
        % (spearmanr(d[ok], va[ok])[0], spearmanr(v0[ok], va[ok])[0])
    )
    q = np.polyfit(v0[ok], d[ok], 1)
    print(
        "place against take-off speed: slope %.1f mm per mm/frame, scatter %.1f; by group rest"
        % (q[0], np.std(d[ok] - np.polyval(q, v0[ok]))),
        {g: round(float(np.median((d - np.polyval(q, v0))[ok & (G_ == g)])), 1) for g in ("AC2", "BC1", "BC2")},
    )
