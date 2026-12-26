# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""The simple law as a formula: ramp speed from the speed in jump 2, speed in jump 2 from the launch speed.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/closed_form.py

Input   work/route/rob_simple_base.json (robustness.py), launches.json
Output  work/route/closed.json; prints how well the formula agrees with the step-by-step sum (0.0001 m/s)
Time    less than 30 seconds
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import friction_second.loop_model as loop
from friction_second.bend_model import g
from friction_second.fit_laws import DS, GR, KP, MID, YP, Law, bt, cr, eR, tk, vJ, vR
from friction_second.launch_speed import JUMP_SCALE, LOOP_DRAG

r = json.load(open("route/rob_simple_base.json"))
th = r["th"]
q = MID < 668
h = DS / 1000 * np.ones(q.sum())
h[-1] = (668 - GR[:-1][q][-1]) / 1000
kap = KP[q]
yp = YP[q]
dth = kap * h
TH = dth.sum()
left = TH - np.cumsum(dth) + dth / 2  # turning still to come from the middle of each step


def H(mu):
    w = np.exp(-2 * mu * left)
    return float(2 * g * (-yp * w * h).sum()), float(2 * g * (w * h).sum())


def ramp_speed_formula(vj, mu, c, first_contact_loss):
    a, b = H(mu)
    return np.sqrt(np.maximum((1 - first_contact_loss) ** 2 * vj**2 * np.exp(-2 * mu * TH) + a - c * b, 0))


def first_contact_loss(t, c):
    return th["l" + t] + (th["dC1"] if c == "C1" else 0)


if __name__ == "__main__":
    print("turning from the first contact to the ramp %.3f rad, length %.3f m" % (TH, h.sum()))
    M = np.linspace(0.12, 0.36, 13)
    A = np.array([H(m) for m in M])
    py = np.polyfit(M, A[:, 0], 2)
    pc = np.polyfit(M, A[:, 1], 2)
    print(
        "Hy(mu) =",
        py.round(4),
        " Hc(mu) =",
        pc.round(3),
        "fit errors",
        np.abs(np.polyval(py, M) - A[:, 0]).max(),
        np.abs(np.polyval(pc, M) - A[:, 1]).max(),
    )
    f = Law("simple")
    f.th.update(th)
    p = f.predict(vJ)
    cf = np.array(
        [ramp_speed_formula(v, th["mu" + t], th["c" + c], first_contact_loss(t, c)) for v, t, c in zip(vJ, tk, cr)]
    )
    print("closed form against the step-by-step sum: largest difference %.4f m/s" % np.abs(cf - p).max())
    e = np.log(vR / cf)
    GRP = [(t, c, b) for t in "AB" for c in ("C1", "C2") for b in "DE"]
    out = dict(turning_rad=TH, Hy=py.tolist(), Hc=pc.tolist())
    print(
        "scatter of ln(measured/closed form) %.1f %%, own error of the measurement %.1f %%"
        % (100 * e.std(), 100 * np.sqrt(np.mean((eR / vR) ** 2)))
    )
    g_ = {}
    for t, c, b in GRP:
        k = (tk == t) & (cr == c) & (bt == b)
        s = e[k].std(ddof=1)
        m = np.sqrt(np.mean((eR / vR)[k] ** 2))
        g_[t + c + b] = dict(
            n=int(k.sum()),
            bias=float(100 * e[k].mean()),
            sd=float(100 * s),
            true_sd=float(100 * np.sqrt(max(s**2 - m**2, 0))),
        )
        print(
            "  ",
            t,
            c,
            b,
            "n=%d bias %+.1f %% scatter %.1f %% (without reading error %.1f %%)"
            % (k.sum(), g_[t + c + b]["bias"], g_[t + c + b]["sd"], g_[t + c + b]["true_sd"]),
        )
    v = np.linspace(4.0, 4.85, 18)
    lj = {}
    for c in ("C1", "C2"):
        y = (loop.run_loop(v, LOOP_DRAG[c])[3] * JUMP_SCALE) ** 2
        al, be = np.polyfit(v**2, y, 1)
        lj[c] = (al, -be)
        print(
            "launch -> jump",
            c,
            "jump^2 = %.4f launch^2 - %.3f" % (al, -be),
            "largest error %.4f m/s" % np.abs(np.sqrt(al * v**2 + be) - np.sqrt(y)).max(),
        )
    n = {}
    for t in "AB":
        for c in ("C1", "C2"):
            a = np.log(
                ramp_speed_formula(3.3 * 1.02, th["mu" + t], th["c" + c], first_contact_loss(t, c))
                / ramp_speed_formula(3.3 * 0.98, th["mu" + t], th["c" + c], first_contact_loss(t, c))
            ) / np.log(1.02 / 0.98)
            n[t + c] = float(a)
            print(
                t,
                c,
                "ramp at jump 3.3: %.3f, exponent n %.2f, share of jump speed left after the first contact %.3f, "
                "exp(-mu TH) %.3f, H %.3f"
                % (
                    ramp_speed_formula(3.3, th["mu" + t], th["c" + c], first_contact_loss(t, c)),
                    a,
                    1 - first_contact_loss(t, c),
                    np.exp(-th["mu" + t] * TH),
                    H(th["mu" + t])[0] - th["c" + c] * H(th["mu" + t])[1],
                ),
            )
    out.update(
        th=th,
        sd=r["sd"],
        groups=g_,
        launch_jump={c: dict(al=float(a), be=float(b)) for c, (a, b) in lj.items()},
        n=n,
        scatter=float(100 * e.std()),
    )
    json.dump(out, open("route/closed.json", "w"))
