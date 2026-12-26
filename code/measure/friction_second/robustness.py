# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""How much the friction fit moves when a speed scale is wrong, or when the first contact is the same on both tracks.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/robustness.py <law> <variant> [<variant> ...]

It was run as: simple base jm3 jp3 / simple rm25 rp25 tie / seg base tie / bank base tie jm3 / joint base. Variants:
base, jm3 and jp3 (speed in jump 2 scaled by -3 and +3%), rm25 and rp25 (ramp speed scaled by -2.5 and +2.5%), tie (same
loss at the first contact on both tracks).

Makes the second fit in docs/RESULTS.md, chapter 2.1: "simple base" gives A 0.274 and B 0.235, ratio 1.16 to 1.17,
"simple tie" 1.14. All runs together give ratios from 1.14 to 1.32.

Input   the same as fit_laws.py
Output  work/route/rob_<law>_<variant>.json
Time    about 15 seconds per variant
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import friction_second.fit_laws as law2
import friction_second.less_friction as whatif
from friction_second.fit_laws import Law, cr, tk


class SameFirstContact(Law):
    def v0(f, th, eps, vj=None):
        th = dict(th)
        th["lB"] = th["lA"]
        return Law.v0(f, th, eps, vj)


def run_variant(tag, law):
    vs = dict(jm3=0.97, jp3=1.03).get(tag, 1.0)
    rs = dict(rm25=0.975, rp25=1.025).get(tag, 1.0)
    law2.vJ = law2.vJ / law2.one_scale * vs if hasattr(law2, "one_scale") else law2.vJ * vs
    law2.one_scale = vs
    whatif.vJ = law2.vJ
    f = (SameFirstContact(law, fix=("lB",)) if tag == "tie" else Law(law, scale=rs)).go()
    if tag == "tie":
        f.th["lB"] = f.th["lA"]
    p = f.predict(law2.vJ)
    e = np.log(f.vR / p)
    T = whatif.gain_table(f)
    th = dict(f.th)
    swap = {}
    for name, keys in (("friction as on B", ["mu"]), ("first contact as on B", ["l"]), ("both as on B", ["mu", "l"])):
        t2 = dict(th)
        for k in keys:
            t2[k + "A"] = th[k + "B"]
        swap[name] = round(100 * float(np.nanmedian((f.predict(law2.vJ, t2) / p)[(tk == "A") & (cr == "C2")])) - 100, 1)
    return dict(
        tag=tag,
        law=law,
        chi=float(f.chi),
        th={k: round(float(v), 4) for k, v in f.th.items()},
        sd={k: round(float(v), 4) for k, v in f.sd.items()},
        scatter=float(100 * np.nanstd(e)),
        table=T,
        swap=swap,
    )


if __name__ == "__main__":
    law = sys.argv[1]
    for tag in sys.argv[2:]:
        r = run_variant(tag, law)
        json.dump(r, open(f"route/rob_{law}_{tag}.json", "w"))
        t = r["th"]
        k0 = "bend friction"
        k1 = "bend friction and first contact"
        k2 = [k for k in r["table"] if k.startswith("only")][0]
        print(
            law,
            tag,
            "chi2 %.0f" % r["chi"],
            " ".join(f"{k} {v:.3f}" for k, v in t.items()),
            "ratio A/B %.2f" % (t["muA"] / t["muB"]),
            "scatter %.1f" % r["scatter"],
            "| A C2 less friction 5/10/20/30: wall",
            r["table"][k2]["AC2"],
            "all",
            r["table"][k0]["AC2"],
            "with contact",
            r["table"][k1]["AC2"],
            "| A with B",
            r["swap"],
            flush=True,
        )
