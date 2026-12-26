# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Offset between the clocks of launch_strips.py and long_strips.py, found in the piece of jump 2 that both contain.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/clock_offset.py

Input   work/clips/up_<clip>_<launch>.npz, on_<clip>_<launch>.npz, nose.json
Output  work/route/sync.json: offset in real pictures and how clear it is, for every launch
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.launch_list import LAUNCH_SECONDS
from friction_second.places import TIMES


def best_shift(a, b, lo, hi):
    best = []
    for d in np.arange(lo, hi + 1):
        i0 = max(0, -d)
        i1 = min(len(a), len(b) - d)
        best.append(np.mean((a[i0:i1] - b[i0 + d : i1 + d]) ** 2) if i1 - i0 > 9 else np.inf)
    best = np.array(best)
    j = int(np.argmin(best))
    s = np.sort(best)
    y = best[max(j - 1, 0) : j + 2]
    sub = 0.0
    if 0 < j < len(best) - 1:
        sub = 0.5 * (y[0] - y[2]) / (y[0] - 2 * y[1] + y[2])
    return int(np.arange(lo, hi + 1)[j]), float(s[1] / s[0]), float(sub)


if __name__ == "__main__":
    out = {}
    allr = []
    for l, i in TIMES:
        u = np.load(f"clips/up_{l}_{i:02d}.npz")["jump"].astype(np.float32)
        o = np.load(f"clips/on_{l}_{i:02d}.npz")["jump"].astype(np.float32)[:, 0].mean(1)
        u = np.abs(u - np.median(u, 0)).max(-1)
        o = np.maximum(o - np.median(o, 0), 0)
        k = int(round({(r["clip"], r["i"]): r for r in json.load(open("clips/nose.json"))}[(l, i)]["tn0"]))
        o = o[k - 7 : k + 8] * 1.0
        d, sh, sub = best_shift(o, u, k - 7 + 29, k - 7 + 38)
        d -= k - 7
        out.setdefault(l, {})[i] = [d, round(sh, 2), round(sub, 2)]
        allr.append((l, i, d, sh, sub))
    json.dump(out, open("route/sync.json", "w"))
    import collections

    for l in LAUNCH_SECONDS:
        g = [a for a in allr if a[0] == l]
        print(
            l,
            collections.Counter(a[2] for a in g),
            "sharpness %.1f..%.1f" % (min(a[3] for a in g), max(a[3] for a in g)),
            "fraction",
            np.round([a[4] for a in g], 1).tolist(),
        )
