# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Where the energy goes between jump 2 and the green ramp, for all four laws, for car C2 on A and on B.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/energy_budget.py

Makes the energy shares in docs/RESULTS.md, chapter 2.2: on A the first contact takes 35 to 51%, wall friction and
scrubbing of the wheels together 34 to 61%. Only the law "bank" fits the two apart, the others take 60% for the wall.
The wider range in the document (27 to 53) was set by hand in summary.py, to cover unknown points too.

Input   work/route/rob_<law>_base.json (robustness.py), launches.json
Output  work/route/budget.json, in joules per kilogram
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.bend_model import G, g
from friction_second.fit_laws import CB, DS, KP, MID, S0, SB, Law, N, cr, run_all, tk, vJ


def energy_shares(law, t, c="C2"):
    r = json.load(open(f"route/rob_{law}_base.json"))
    f = Law(law)
    f.th = dict(r["th"])
    q = (tk == t) & (cr == c)
    vj = np.full(N, np.nanmean(vJ[q]))
    K1 = vj[0] ** 2 / 2
    fall = g * (295.8 - G["y"][71]) / 1000
    p = f.pars(f.th, t, c)
    K0 = f.v0(f.th, np.zeros(N), vj)[q][:1] ** 2 / 2
    T, V = run_all(K0, p, law)
    m = MID < 668
    v2 = ((V[0, 1:] ** 2 + V[0, :-1] ** 2) / 2)[m]
    k, cb, sb = KP[m], CB[m], SB[m]
    h = DS / 1000
    if law == "bank":
        Nw = np.maximum(v2 * k * cb - g * sb, 0)
        Nr = g * cb + v2 * k * sb
        wall = (p["mu"] * Nw).sum() * h
        scrub = (p["q"] * np.minimum(k / 8.0, 1.2) * Nr).sum() * h
        roll = (p["c"] * Nr).sum() * h
        jnt = 0.0
        mu_ = p["mu"]
    else:
        ff = np.array(
            [
                1.0 if law != "seg" else p["f%d" % (0 if s < 240 else 1 if s < 366 else 2 if s < 495 else 3)]
                for s in MID[m]
            ]
        )
        fr = (p["mu"] * ff * v2 * k).sum() * h
        wall = 0.6 * fr
        scrub = 0.4 * fr
        roll = p["c"] * g * m.sum() * h
        jnt = 0.0
        mu_ = float((p["mu"] * ff * k).sum() / k.sum())
        if law == "joint":
            for dl, sj in ((p["d2"], 366.0), (p["d3"], 497.0)):
                jnt += (
                    dl
                    * v2
                    / (4 * 0.009)
                    * ((np.abs(MID[m] - (sj - 21.5)) < 4.6) + (np.abs(MID[m] - (sj + 21.5)) < 4.6))
                ).sum() * h
    Kr = float(V[0, int((668 - S0) / DS)] ** 2 / 2)
    first = K1 + fall - float(K0[0])
    tot = first + wall + scrub + roll + jnt
    return dict(
        jump=K1,
        fall_in_the_jump=fall,
        after_first_contact=float(K0[0]),
        ramp=Kr,
        first_contact=first,
        wall=float(wall),
        wheel_scrub=float(scrub),
        rolling=float(roll),
        joints=float(jnt),
        total_lost=float(tot),
        mean_mu=mu_,
    )


if __name__ == "__main__":
    O = {}
    for t in "AB":
        for law in ("simple", "bank", "seg", "joint"):
            b = energy_shares(law, t)
            O[f"{t}_{law}"] = {k: round(v, 3) for k, v in b.items()}
            s = b["total_lost"]
            print(
                t,
                law,
                "jump %.2f +fall %.2f -> after contact %.2f -> ramp %.2f | lost: first contact %.2f (%.0f %%), wall "
                "%.2f (%.0f %%), scrub %.2f (%.0f %%), rolling %.2f (%.0f %%), joints %.2f (%.0f %%) | mean mu %.3f"
                % (
                    b["jump"],
                    b["fall_in_the_jump"],
                    b["after_first_contact"],
                    b["ramp"],
                    b["first_contact"],
                    100 * b["first_contact"] / s,
                    b["wall"],
                    100 * b["wall"] / s,
                    b["wheel_scrub"],
                    100 * b["wheel_scrub"] / s,
                    b["rolling"],
                    100 * b["rolling"] / s,
                    b["joints"],
                    100 * b["joints"] / s,
                    b["mean_mu"],
                ),
            )
    json.dump(O, open("route/budget.json", "w"))
