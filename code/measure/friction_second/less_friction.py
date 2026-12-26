# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""What less friction in the upper bend would do to the speed at jump 3, for every law that fits the launches.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/less_friction.py

Input   the same as fit_laws.py
Output  a table: change of the ramp speed in percent for 5, 10, 20 and 30% less friction
Time    about 1 minute

The numbers in docs/RESULTS.md, chapter 3.2 ("5, 10 or 20% less wall friction") come from here through summary.py.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.bend_model import G, g
from friction_second.fit_laws import Law, cr, print_fit, tk, vJ


def with_less_friction(f, x, kind, share=1.0):
    """x: relative reduction of the friction; kind 'bend': wall/turning friction only; 'both': also the friction part
    (80 %) of the loss at the first contact
    """
    th = dict(f.th)
    for t in "AB":
        th["mu" + t] = th["mu" + t] * (1 - x * share)
    if "q" in th and share == 1.0 and f.law == "bank" and kind != "wall":
        th["q"] = th["q"] * (1 - x)
    if kind == "both":
        for k in ("lA", "lB", "dC1"):
            th[k] = th[k] * (1 - 0.8 * x * share)
    return th


def gain_table(f, xs=(0.05, 0.10, 0.20, 0.30)):
    v0 = f.predict(vJ)
    out = {}
    for kind, share in (("bend", 1.0), ("both", 1.0), ("wall", 0.6)):
        k = (
            "bend friction"
            if kind == "bend"
            else "bend friction and first contact"
            if kind == "both"
            else "only 60 % of the bend friction sits on the wall"
        )
        if f.law == "bank" and kind == "wall":
            share = 1.0
            k = "only the wall part (law bank)"
        out[k] = {
            t + c: [
                round(
                    100
                    * float(
                        np.nanmedian((f.predict(vJ, with_less_friction(f, x, kind, share)) / v0)[(tk == t) & (cr == c)])
                    )
                    - 100,
                    1,
                )
                for x in xs
            ]
            for t in "AB"
            for c in ("C1", "C2")
        }
    return out


if __name__ == "__main__":
    for law in ("simple", "bank", "seg", "joint"):
        f = Law(law).go()
        print_fit(f)
        # budget of the loss, C2
        for t in "AB":
            q = (tk == t) & (cr == "C2")
            K1 = np.nanmean(vJ[q] ** 2 / 2)
            K2 = np.nanmean(f.v0(f.th, f.eps * 0)[q] ** 2 / 2)
            Kr = np.nanmean(f.predict(vJ)[q] ** 2 / 2)
            dg = g * (G["y"][71] - np.interp(668, G["s"], G["y"])) / 1000
            fall = g * (295.8 - G["y"][71]) / 1000
            print(
                "    ",
                t,
                "energy (J/kg): jump %.2f, after the first contact %.2f, ramp %.2f; gained by height %.2f+%.2f | "
                "lost at first contact %.2f, on the way %.2f" % (K1, K2, Kr, fall, dg, K1 - K2 + fall, K2 + dg - Kr),
            )
        for k, v in gain_table(f).items():
            print("    %-48s" % k, v)
