# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""CHECK: does the friction law predict launches it has not seen? Fitted on every second launch, tested on the others.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/predict_other_half.py

Makes the sentence in docs/METHODS.md, chapter 6: a plain rule predicts the ramp speed equally well, so the friction law
is not proven. The law misses the ramp speed by 2.8% on both halves. The plain rule, "the car keeps a fixed share of its
speed in jump 2", misses it by 2.5 and 2.9%.

Input   the same as fit_laws.py
Output  typical and largest miss for the law, the plain rule and two kinds of plain mean values
Time    about 1 minute
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.fit_laws import GR, NOSE, L, Law, N, cr, t0r, tj, tk, vJ, vR

number_in_group = np.zeros(N, int)
for g_ in set((d["clip"], d["car"]) for d in L):
    q = [n for n, d in enumerate(L) if (d["clip"], d["car"]) == g_]
    number_in_group[q] = np.arange(len(q))
group = np.array([d["track"] + d["car"] + d["bat"] for d in L])
track_and_car = np.array([d["track"] + d["car"] for d in L])


def score(p, tested, name):
    e = np.log(vR[tested] / p[tested])
    e = e[np.isfinite(e)]
    return "%s: rms %.1f %%, bias %+.1f %%, worst %.1f %% (n=%d)" % (
        name,
        100 * np.sqrt((e**2).mean()),
        100 * e.mean(),
        100 * np.abs(e).max(),
        len(e),
    )


if __name__ == "__main__":
    for law in ("simple", "seg"):
        E = []
        for half in (0, 1):
            fitted = number_in_group % 2 == half
            tested = (number_in_group % 2 != half) & np.isfinite(vJ)
            f = Law(law, use=fitted).go()
            p = f.predict(vJ)
            E.append(np.log(vR / p) * np.where(tested, 1, np.nan))
            print(law, "fitted on half", half, " ".join("%s %.3f" % (k, v) for k, v in f.th.items()))
            print("   ", score(p, tested, "law, held-out half"))
            # arrival time at the ramp edge, measured from jump 2
            T, V = f.sim(f.th, np.zeros(N))
            ta = np.array([np.interp(708.7 - NOSE, GR, T[n]) for n in range(N)]) + f.tc
            e = (t0r - ta)[tested & np.isfinite(t0r)]
            print(
                "    arrival of the nose at the ramp edge: off by %.2f +- %.2f frames of about %.0f"
                % (e.mean(), e.std(), np.nanmean(t0r - tj))
            )
            if law == "simple":
                group_mean = {g_: np.nanmean(vR[fitted & (group == g_)]) for g_ in set(group)}
                print(
                    "   ",
                    score(np.array([group_mean[g_] for g_ in group]), tested, "mean of the same track, car and cells"),
                )
                track_mean = {g_: np.nanmean(vR[fitted & (track_and_car == g_)]) for g_ in set(track_and_car)}
                print(
                    "   ",
                    score(np.array([track_mean[g_] for g_ in track_and_car]), tested, "mean of the same track and car"),
                )
                share_kept = {g_: np.nanmean((vR / vJ)[fitted & (track_and_car == g_)]) for g_ in set(track_and_car)}
                print(
                    "   ",
                    score(
                        np.array([share_kept[g_] for g_ in track_and_car]) * vJ, tested, "fixed share of the jump speed"
                    ),
                )
        E = np.array(E)
        e = np.nanmean(E, 0)
        print(
            law,
            "both halves held out: rms %.1f %%" % (100 * np.sqrt(np.nanmean(e**2))),
            {
                t + c: "%.1f" % (100 * np.sqrt(np.nanmean(e[(tk == t) & (cr == c)] ** 2)))
                for t in "AB"
                for c in ("C1", "C2")
            },
        )
        worst = np.argsort(-np.abs(np.nan_to_num(e)))[:5]
        print("   largest misses:", [(L[n]["clip"], L[n]["i"], L[n]["sc"], "%.0f%%" % (100 * e[n])) for n in worst])
