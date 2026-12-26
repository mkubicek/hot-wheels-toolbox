# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Puts the times and speeds of all analyses side by side for every launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/all_times.py

Input   work/clips/takeoff.json (clips/read_times.py), work/friction/launch.json (friction/edge_speed.py), clock.json
        (friction/clock_offset.py), work/jump3_clips/launches.json, work/jump3_clips_second/speeds.json
        (launch_speeds.py)
Output  work/jump3_clips_second/all_speeds.json and a table per group
Time    about 1 second

t358 is the time at the beginning of the last 24 cm of road, e the time at which the nose passes the edge, both in real
pictures (1/120 s). vm is the speed from friction/, va the one from jump3_clips/, vc the one from this folder.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


np.set_printoptions(linewidth=200, precision=2, suppress=True)
TIMES = {(r["clip"], r["i"]): r for r in json.load(open("clips/takeoff.json"))}
EDGE_SPEEDS = {(r["clip"], r["i"]): r for r in json.load(open("friction/launch.json"))}
JUMP = {(r["clip"], r["i"]): r for r in json.load(open("jump3_clips/launches.json"))["launches"]}
SECOND = json.load(open("jump3_clips_second/speeds.json"))
CLOCK = json.load(open("friction/clock.json"))


def clock_offset(k):
    q = f"{k[0]}_{k[1]:02d}"
    if isinstance(CLOCK, dict):
        for a in (q, f"{k[0]}_{k[1]}", str(k)):
            if a in CLOCK:
                return CLOCK[a] if not isinstance(CLOCK[a], dict) else list(CLOCK[a].values())[0]
        for v in CLOCK.values():
            if isinstance(v, dict) and q in v:
                return v[q]
    return None


rows = []
for k, t in TIMES.items():
    j = JUMP.get(k)
    c = SECOND.get(f"{k[0]}_{k[1]:02d}")
    l = EDGE_SPEEDS.get(k)
    o = clock_offset(k)
    rows.append(
        dict(
            id=f"{k[0]}_{k[1]:02d}",
            T=t["track"],
            car=t["car"],
            bat=t["bat"],
            sc=t["sc"],
            t246=t["t246"],
            t358=t["t358"],
            tn=t["tn"],
            ps=t["pass"],
            vm=l["v"] / 1000 if l else np.nan,
            va=j["v_takeoff_m_s"] if j else np.nan,
            vc=(c[0] if c else np.nan),
            vc2=(c[1] if c else np.nan),
            off=o,
            e=j["on_frame_at_t0"] if j else np.nan,
            use=j["use"] if j else False,
            out=j["outcome"] if j else None,
        )
    )
json.dump(rows, open("jump3_clips_second/all_speeds.json", "w"), default=float)
f = lambda r, k: np.nan if r[k] is None else float(r[k])
G = lambda T_, c, s=None: [
    r for r in rows if r["T"] == T_ and r["car"] == c and (s is None or r["sc"] in s) and r["use"]
]
print(
    "scores",
    {
        (a, b): {s: sum(r["sc"] == s for r in rows if r["T"] == a and r["car"] == b) for s in "RXYBM-"}
        for a in "AB"
        for b in ("C1", "C2")
    },
)
print(
    "\ngroup              n   pass   358->nose(old clock)  358->edge(new clock)  246->358   v all times  v jump  v "
    "jump second"
)
for a in "AB":
    for b in ("C1", "C2"):
        for s in ("M", "B", "RXY-"):
            g = G(a, b, s)
            if not g:
                continue
            md = lambda q: np.nanmedian(q)
            t1 = [f(r, "tn") - f(r, "t358") for r in g]
            t2 = [f(r, "e") - f(r, "t358") for r in g]
            print(
                "%s %s %-5s %3d  %6.2f  %8.2f  %14.2f  %14.2f    %.3f    %.3f    %.3f"
                % (
                    a,
                    b,
                    s,
                    len(g),
                    md([f(r, "ps") for r in g]),
                    md(t1),
                    md(t2),
                    md([f(r, "t358") - f(r, "t246") for r in g]),
                    md([f(r, "vm") for r in g]),
                    md([f(r, "va") for r in g]),
                    md([f(r, "vc") for r in g]),
                )
            )
