# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Mean, scatter and trend of the launch speed for every track, car and set of cells.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/launch_statistics.py

Makes the table of launch speeds in docs/RESULTS.md, chapter 1.6, for example A, D, C1: 4.35 +- 0.08 m/s.

Input   work/route/launches.json (complete, after ramp_speed_final.py)
Output  a printed table for the launch, jump 2 and the ramp
Time    about 1 minute
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


launches = json.load(open("route/launches.json"))
for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4"):
    for c in ("C1", "C2"):
        g = [d for d in launches if d["clip"] == l and d["car"] == c and d["sc"] != "-"]
        i = np.array([d["i"] for d in g], float)
        for key, nm in (("vL", "launch"), ("vJ", "jump 2"), ("vramp", "ramp")):
            v = np.array([d[key] for d in g], float)
            q = np.isfinite(v)
            x = i[q] - i[q].mean()
            s = (x * v[q]).sum() / (x**2).sum()
            r = v[q] - v[q].mean() - s * x
            se = r.std(ddof=1) / np.sqrt((x**2).sum()) * np.sqrt((len(r) - 1) / (len(r) - 2))
            print(
                l,
                c,
                g[0]["bat"],
                "%-7s n=%2d mean %.3f sd %.3f (%.1f %%) drift per launch %+.4f+-%.4f (%.1f sigma), scatter without "
                "drift %.3f, neighbour differences/sqrt2 %.3f"
                % (
                    nm,
                    len(r),
                    v[q].mean(),
                    v[q].std(ddof=1),
                    100 * v[q].std(ddof=1) / v[q].mean(),
                    s,
                    se,
                    s / se,
                    r.std(ddof=2),
                    np.std(np.diff(v[q])) / np.sqrt(2),
                ),
            )
