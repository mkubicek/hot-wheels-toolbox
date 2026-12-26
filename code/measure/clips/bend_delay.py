# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Where the car on A falls behind the car on B: time since a place at the start of the upper bend, place by place.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/bend_delay.py

Input   work/clips/st_<clip>_<launch>.npz, bend.json (bend_speeds.py), work/photos/path.npz
Output  work/clips/delay.npy (passing times of all launches) and a table. The delay grows along the whole bend.
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.bend_speeds import passing_times
from clips.launch_list import LAUNCH_SECONDS, SCORES

z = np.load("photos/path.npz")
th, s = z["th"], z["s"]
b = json.load(open("clips/bend.json"))
all_times = {}
for l in LAUNCH_SECONDS:
    nC1 = len(LAUNCH_SECONDS[l].split("|")[0].split())
    sc = SCORES[l].replace(" ", "")
    for i in range(len(sc)):
        S = np.load(f"clips/st_{l}_{i:02d}.npz")["S2"]
        r = next(x for x in b if x["clip"] == l and x["i"] == i)
        T = np.full((len(th), 2), np.nan)
        t0 = r["t240"]
        for j in range(len(th)):
            c = passing_times(S[:, j], max(int(t0) - 8, 1), min(int(r["t360"]) + 22, len(S) - 1))
            if c and 0.8 < c[1] - c[0] < 16:
                T[j] = c
        all_times[(l, i)] = (T, "C1" if i < nC1 else "C2", sc[i])
np.save("clips/delay.npy", all_times, allow_pickle=True)


def launches_of(t, c, scs=None):
    return np.array([v[0] for k, v in all_times.items() if k[0][0] == t and v[1] == c and (scs is None or v[2] in scs)])


ref = (th >= 240) & (th <= 250)
out = {}
for c in ("C1", "C2"):
    for t in "AB":
        G = launches_of(t, c)
        fr = G[:, :, 0]
        re = G[:, :, 1]
        mid = (fr + re) / 2
        r0 = np.nanmedian(mid[:, ref], 1)[:, None]
        out[(c, t)] = dict(front=fr - r0, rear=re - r0, mid=mid - r0, dur=re - fr)
print(
    "milliseconds after passing 245 deg (car middle); A, B, and A minus B +- error | frames the car needs to pass "
    "one spot (A, B)"
)
for c in ("C1", "C2"):
    print(c)
    for a in list(range(238, 281, 6)) + [294, 298] + list(range(314, 369, 5)):
        k = (th >= a - 1) & (th <= a + 1)
        q = []
        for t in "AB":
            m = np.nanmedian(out[(c, t)]["mid"][:, k], 1) * 1000 / 120
            m = m[np.isfinite(m)]
            d = np.nanmedian(out[(c, t)]["dur"][:, k], 1)
            q.append(
                (np.median(m) if len(m) else np.nan, 1.25 * np.std(m) / max(len(m), 1) ** 0.5, len(m), np.nanmedian(d))
            )
        (ma, ea, na, da), (mb, eb, nb, db) = q
        print(
            f"  {a:3d} deg  A {ma:6.1f} ({na:2d})  B {mb:6.1f} ({nb:2d})   A-B {ma - mb:+6.1f} +- "
            f"{np.hypot(ea, eb):.1f} ms  | {da:.2f} {db:.2f}"
        )
