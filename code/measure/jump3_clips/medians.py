# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0"]
# ///
"""Median curves and numbers per group. Makes the row "tracking of the jump" in docs/RESULTS.md, chapter 1.3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/medians.py

Input   work/jump3_clips/launches.json (launch_results.py)
Output  work/jump3_clips/medians.json. Medians of v_takeoff_m_s: A C1 0.723, A C2 0.847, B C1 0.837, B C2 0.917.
Time    10 to 30 seconds
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


J = "jump3_clips/"
DATA = json.load(open(J + "launches.json"))
LAUNCHES = DATA["launches"]
TIMES = np.arange(-5, 46)
CURVES = (
    "d_nose",
    "h_nose",
    "d_mid",
    "h_mid",
    "d_tail",
    "h_tail",
    "d_com",
    "h_com",
    "d_front_axle",
    "h_front_axle",
    "d_rear_axle",
    "h_rear_axle",
    "pitch_deg",
    "yaw_deg",
    "roll_deg",
)


def curve(r):
    s = r["series"]
    t = np.array(s["t"], float)
    out = []
    for c in CURVES:
        y = np.array([np.nan if v is None else v for v in s[c]], float)
        v = np.full(len(TIMES), np.nan)
        if len(t) > 1:
            m = (TIMES >= t[0] - 0.6) & (TIMES <= t[-1] + 0.3)
            j = np.clip(np.searchsorted(t, TIMES) - 1, 0, len(t) - 2)
            u = np.clip((TIMES - t[j]) / (t[j + 1] - t[j]), 0, 1)
            v = np.where(m, y[j] * (1 - u) + y[j + 1] * u, np.nan)
        out.append(v)
    return np.array(out)


def group(q):
    A = np.array([curve(r) for r in q])
    n = np.isfinite(A[:, 2]).sum(0)
    need = max(3, int(np.ceil(0.5 * len(q))))
    G = dict(n_launches=len(q), ids=[r["id"] for r in q], t=[int(t) for t in TIMES], n=[int(a) for a in n])
    for i, c in enumerate(CURVES):
        k = np.isfinite(A[:, i]).sum(0)
        ok = k >= need
        for nm, p in (("median", 50), ("p16", 16), ("p84", 84)):
            with np.errstate(all="ignore"):
                v = np.array([np.nanpercentile(A[:, i, a], p) if ok[a] else np.nan for a in range(len(TIMES))])
            G.setdefault(c, {})[nm] = [None if not np.isfinite(x) else round(float(x), 1) for x in v]
    S = {}
    for k in (
        "v_takeoff_m_s",
        "pitch_at_rear_off_deg",
        "pitch_rate_rad_s",
        "t_rear_axle_off",
        "t_contact",
        "d_contact_minus_lip",
        "pitch_at_contact_deg",
        "pitch_max_deg",
        "roll_max_deg",
        "v_flight_m_s",
        "t_far_rear_wheel_down",
        "d_far_rear_wheel_minus_lip",
        "v_before_rear_lands_m_s",
        "v_landed_m_s",
        "v_settled_m_s",
    ):
        x = np.array([r.get(k) for r in q if r.get(k) is not None], float)
        if len(x) > 2:
            S[k] = dict(
                median=round(float(np.median(x)), 3),
                p16=round(float(np.percentile(x, 16)), 3),
                p84=round(float(np.percentile(x, 84)), 3),
                n=len(x),
            )
    G["scalars"] = S
    return G


launches_of = lambda t, c, f=lambda r: True: [
    r for r in LAUNCHES if r["use"] and r["track"] == t and r["car"] == c and f(r)
]
stalled = lambda r: r["outcome"] == "stalled"
got_past = lambda r: r["outcome"] == "through"
missed = lambda r: r["outcome"] == "missed"
GROUPS = {
    "A-C2": launches_of("A", "C2"),
    "B-C2": launches_of("B", "C2"),
    "B-C1": launches_of("B", "C1"),
    "A-C1": launches_of("A", "C1"),
    "A-C2 stalled": launches_of("A", "C2", stalled),
    "A-C2 missed": launches_of("A", "C2", missed),
    "B-C1 stalled": launches_of("B", "C1", stalled),
    "B-C1 through": launches_of("B", "C1", got_past),
    "B-C1 missed": launches_of("B", "C1", missed),
    "M dive": [r for r in LAUNCHES if r["how"] == "dive"],
    "M bounce": [r for r in LAUNCHES if r["how"] == "bounce"],
    "M slides_back": [r for r in LAUNCHES if r["how"] == "slides_back"],
}
MEDIANS = {k: group(q) for k, q in GROUPS.items()}
json.dump(
    dict(
        about="median and 16/84 % of the curves in launches.json, frames after the nose passed d=0 (1/120 s). null "
        'where fewer than half of the launches are seen. "A-C2" etc. mix outcomes; for a model comparison use '
        "the split groups.",
        groups=MEDIANS,
    ),
    open(J + "medians.json", "w"),
    separators=(",", ":"),
)
if __name__ == "__main__":
    for k, m in MEDIANS.items():
        print(
            k,
            m["n_launches"],
            {
                a: (b["median"], b["p16"], b["p84"])
                for a, b in m["scalars"].items()
                if a
                in (
                    "v_takeoff_m_s",
                    "t_rear_axle_off",
                    "t_contact",
                    "pitch_at_contact_deg",
                    "pitch_max_deg",
                    "v_before_rear_lands_m_s",
                    "v_landed_m_s",
                    "v_settled_m_s",
                    "d_far_rear_wheel_minus_lip",
                )
            },
        )
