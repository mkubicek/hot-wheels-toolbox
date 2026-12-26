# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Puts all times and speeds of every launch on one clock.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/gather.py

Input   work/route/sync.json, nose_ramp.json, track_<clip>.json, work/clips/sections.json, nose.json, takeoff.json
Output  work/route/launches.json, one entry per launch. launch_speed.py and ramp_speed_final.py add their results to it.
Time    about 3 seconds
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import friction_second.bend_motion as bendv
import friction_second.nose_speed as nosev
from friction_second.places import TIMES

launch_times = {(r["clip"], r["i"]): r for r in json.load(open("clips/sections.json"))}
jump_2 = {(r["clip"], r["i"]): r for r in json.load(open("clips/nose.json"))}
offsets = json.load(open("route/sync.json"))


def all_launches():
    O = {}
    [O.update(bendv.fit_bend_motion(t)[0]) for t in "AB"]
    V, E = nosev.fit_nose_speed(-30.0, 5.0)
    V2, _ = nosev.fit_nose_speed(-26.0, 8.0)
    out = []
    for k, r in TIMES.items():
        s, n = launch_times[k], jump_2[k]
        of = offsets[k[0]][str(k[1])][0]
        d = dict(
            clip=k[0],
            i=k[1],
            track=r["track"],
            car=r["car"],
            bat=r["bat"],
            sc=r["sc"],
            tr=s["tr"] - of,
            tl=s["tl"] - of,
            tj=s["tj"] - of,
            tn0=n["tn0"],
            vjn=n["v"],
            sj=s["sj"],
            sr=s["sr"],
            pas=r["pass"],
            tn=r["tn"],
            sn=r["sn"],
            st=r["st"],
        )
        if k in O:
            for q in (240, 300, 366, 430, 466, 495):
                t, v = bendv.time_and_speed_at(O[k], float(q))
                d[f"t{q}"] = float(t)
                d[f"v{q}"] = float(v)
            d["P"] = [float(x) for x in O[k]]
        if k in V:
            d["vr"], d["evr"], d["t0r"], d["nr"] = V[k]
        if k in V2:
            d["vr2"] = V2[k][0]
        out.append(d)
    return out


if __name__ == "__main__":
    L = all_launches()
    json.dump(L, open("route/launches.json", "w"))
    g = lambda f, t, c, b: np.array([f(d) for d in L if (d["track"], d["car"], d["bat"]) == (t, c, b)], float)
    m = lambda a: "%.2f+-%.2f" % (np.nanmedian(a), 1.48 * np.nanmedian(np.abs(a - np.nanmedian(a))))
    for t in "AB":
        for c in ("C1", "C2"):
            for b in "DE":
                print(
                    t,
                    c,
                    b,
                    "tj-tn0",
                    m(g(lambda d: d["tj"] - d["tn0"], t, c, b)),
                    "tj-tr",
                    m(g(lambda d: d["tj"] - d["tr"], t, c, b)),
                    "t240-tj",
                    m(g(lambda d: d["t240"] - d["tj"], t, c, b)),
                    "v240",
                    m(g(lambda d: d["v240"], t, c, b)),
                    "t495-t240",
                    m(g(lambda d: d["t495"] - d["t240"], t, c, b)),
                    "v495",
                    m(g(lambda d: d["v495"], t, c, b)),
                    "nose edge-t495",
                    m(g(lambda d: d["t0r"] - d["t495"], t, c, b)),
                    "vr",
                    m(g(lambda d: d["vr"], t, c, b)),
                    "pass",
                    m(g(lambda d: d["pas"], t, c, b)),
                )
