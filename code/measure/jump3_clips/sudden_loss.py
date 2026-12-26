# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""The sudden loss of speed after the first touch: a broken line through the places of the centre of mass.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/sudden_loss.py

Input   work/jump3_clips/scal.pkl (launch_numbers.py)
Output  speed before and after the break and place of the rear axle at the break, per group and per launch
Time    about 1 second
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.road_contact import LANDING_EDGE, WHEEL_RADIUS, road_height
from jump3_clips.speed_limits import take_off_speed
from jump3_clips.split_limit import LAUNCH_NUMBERS
from jump3_clips.take_off_speed import centre_of_mass


def touch_time(o):
    t = o["t_contact"] if np.isfinite(o["t_contact"]) else o["t_height"]
    return t + o["t0"]


def broken_line(K, y, lo, hi):
    best = None
    for tb in np.arange(lo, hi, 0.1):
        A = np.c_[np.ones(len(K)), np.minimum(K - tb, 0), np.maximum(K - tb, 0)]
        c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ c
        s = r @ r
        if best is None or s < best[0]:
            best = (s, tb, c[1], c[2], c[0])
    return best


def sudden_loss(o, a=0.8, b=12.5):
    tc = touch_time(o)
    K = o["K"]
    c = centre_of_mass(o)[:, 0]
    m = (K >= tc + a) & (K <= tc + b) & (o["P"][:, 7] > 90)
    if m.sum() < 8:
        return None
    s, tb, v1, v2, _ = broken_line(K[m], c[m], tc + 3, tc + 9.5)
    one = np.polyfit(K[m], c[m], 1)
    s1 = np.sum((c[m] - np.polyval(one, K[m])) ** 2)
    f = lambda y: np.interp(tb, K, y)
    t = o["track"]
    ra = o["ra"]
    rb = ra[:, 1] - WHEEL_RADIUS - np.array([road_height(t, max(x, LANDING_EDGE[t][0])) for x in ra[:, 0]])
    # before the hit: wheel path straight on from the 4 frames before tb-0.7
    j = [i for i in range(len(K)) if tb - 4.8 <= K[i] <= tb - 0.7]
    ex = lambda y: np.polyval(np.polyfit(K[j], y[j], 1), tb) if len(j) >= 3 else np.nan
    return dict(
        tb=tb - tc,
        v1=v1,
        v2=v2,
        rms=np.sqrt(s / m.sum()),
        rms1=np.sqrt(s1 / m.sum()),
        d_ra=f(ra[:, 0]),
        air=f(rb),
        pitch=np.degrees(f(o["P"][:, 2])),
        yaw=np.degrees(f(o["P"][:, 3])),
        d_nose=f(o["nose"][:, 0]),
        d_ex=ex(ra[:, 0]),
        air_ex=ex(rb),
        yaw_after=np.degrees(np.interp(tb + 6, K, o["P"][:, 3])),
    )


if __name__ == "__main__":
    R = []
    for o in LAUNCH_NUMBERS:
        if o["key"] in (("A-D-1", 11), ("B-D-3", 5)) or o["sc"] == "M":
            continue
        h = sudden_loss(o)
        if h is None:
            continue
        R.append((o["track"] + o["car"], o["sc"], take_off_speed(o)[0], h, o["key"]))
    G = np.array([r[0] + ("t" if r[1] != "B" else "s") for r in R])
    md = lambda x: (np.nanmedian(x), 1.48 * np.nanmedian(np.abs(x - np.nanmedian(x))))
    for g in ("AC2s", "BC1s", "BC1t", "BC2t"):
        q = [r for r, k in zip(R, G) if k == g]
        print(
            g,
            len(q),
            "v0 %.2f" % np.median([r[2] for r in q]),
            " ".join(
                "%s %.2f(%.2f)" % (n, *md(np.array([r[3][n] for r in q])))
                for n in (
                    "tb",
                    "v1",
                    "v2",
                    "rms",
                    "rms1",
                    "d_ra",
                    "air",
                    "d_ex",
                    "air_ex",
                    "pitch",
                    "yaw",
                    "yaw_after",
                    "d_nose",
                )
            ),
        )
    print("launches: v0 -> v2, rear axle place at the break")
    for g in ("AC2", "BC1", "BC2"):
        q = sorted([r for r in R if r[0] == g], key=lambda r: r[2])
        print(g, " ".join("%.2f%s:%.1f->%.1f@%.0f" % (r[2], r[1], r[3]["v1"], r[3]["v2"], r[3]["d_ra"]) for r in q))
