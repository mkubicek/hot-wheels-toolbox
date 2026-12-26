# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Collects the second friction analysis into two files.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/summary.py

Makes the ranges of the second fit in docs/RESULTS.md, chapters 2.1 and 2.2, and the effect of less friction in 3.2.
Attention: some of these ranges are typed in by hand below. The author of this analysis chose them after comparing the
four laws and all variants of robustness.py. They are judgement, not statistics.

The first version also held the lower road. That part made no number in docs/RESULTS.md and is left out here.

Input   work/route/launches.json, closed.json, budget.json, rob_*.json, holdpack_*.json (predict_other_cells.py)
Output  work/route/speeds.json (one entry per launch), result.json (formulas, numbers, ranges)
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction_second.closed_form import TH, first_contact_loss, ramp_speed_formula, th
from friction_second.ramp_speed import READINGS, L, all_readings

J = lambda f: json.load(open(f"route/{f}.json"))
C = J("closed")
LAWS = {k: J(f"rob_{k}_base") for k in ("simple", "bank", "seg", "joint")}
rounded = lambda x, n=3: None if x is None or not np.isfinite(x) else round(float(x), n)
X = np.exp(all_readings())
g = 9.81
# ---------- per launch
S = []
for n, d in enumerate(L):
    v = d["vramp"]
    p = float(
        ramp_speed_formula(d["vJ"], th["mu" + d["track"]], th["c" + d["car"]], first_contact_loss(d["track"], d["car"]))
    )
    pas = d["pas"]
    okp = np.isfinite(pas) and abs(np.log(93 * 0.12 / pas / v)) < 0.12
    S.append(
        dict(
            clip=d["clip"],
            i=d["i"],
            track=d["track"],
            car=d["car"],
            bat=d["bat"],
            outcome=d["sc"],
            excluded=d["sc"] == "-",
            launch_mps=rounded(d["vL"]),
            jump2_mps=rounded(d["vJ"]),
            ramp_mps=rounded(v),
            ramp_sd=rounded(d["evramp"], 4),
            ramp_from=(
                {
                    nm.replace(" ", "_"): rounded(a)
                    for nm, a in zip(READINGS, X[n])
                    if np.isfinite(a) and abs(np.log(a / v)) < 0.25
                }
            ),
            pass_frames=rounded(pas, 2) if okp else None,
            pass_times_speed_mm=rounded(pas * v / 0.12, 1) if okp else None,
            upper_bend_mps={
                a: rounded(d.get("v" + b), 3)
                for a, b in (("241deg", "240"), ("s300", "300"), ("309deg", "366"), ("s430", "430"), ("370deg", "495"))
            },
            ramp_model_mps=rounded(p),
            ramp_minus_model_pct=rounded(100 * np.log(v / p), 1),
            nose_leaves_ramp_frame=rounded(d["t0r"], 2),
        )
    )
json.dump(
    dict(
        units="m/s; frames = 1/120 s on the clock of the on_ files; common scale error of all ramp speeds +-2.5 % (1 "
        "sd), of launch and jump speeds +-3.5 %, not in the per-launch sd",
        launches=S,
    ),
    open("route/speeds.json", "w"),
    indent=1,
)
# ---------- what less friction does
XS = [5, 10, 20, 30]
TC = ["AC1", "AC2", "BC1", "BC2"]
W = {}
for t in TC:
    wall = np.array(
        [
            LAWS[k]["table"][[a for a in LAWS[k]["table"] if a.startswith("only")][0]][t]
            for k in ("simple", "bank", "seg")
        ]
    )
    low = np.array(LAWS["joint"]["table"][[a for a in LAWS["joint"]["table"] if a.startswith("only")][0]][t])
    high = np.max([LAWS[k]["table"]["bend friction and first contact"][t] for k in ("simple", "bank", "seg")], 0)
    alls = np.mean([LAWS[k]["table"]["bend friction"][t] for k in ("simple", "bank", "seg")], 0)
    W[t] = dict(
        less_wall_friction_pct=XS,
        ramp_change_pct_best=wall.mean(0).round(1).tolist(),
        ramp_change_pct_low=low.tolist(),
        ramp_change_pct_high=high.tolist(),
        if_all_bend_friction_sits_on_the_wall=alls.round(1).tolist(),
    )
# ---------- groups
tk = np.array([d["track"] for d in L])
cr = np.array([d["car"] for d in L])
bt = np.array([d["bat"] for d in L])
sc = np.array([d["sc"] for d in L])
G = {}
f = lambda k: np.array([d[k] for d in L], float)
vL, vJ, vR = f("vL"), f("vJ"), f("vramp")
idx = f("i")
for t in "AB":
    for c in ("C1", "C2"):
        for b in "DE":
            q = (tk == t) & (cr == c) & (bt == b) & (sc != "-")
            o = {}
            for nm, v in (("launch", vL), ("jump2", vJ), ("ramp", vR)):
                x = idx[q] - idx[q].mean()
                s = (x * v[q]).sum() / (x**2).sum()
                r = v[q] - v[q].mean() - s * x
                o[nm] = dict(
                    mean=rounded(v[q].mean()),
                    sd=rounded(v[q].std(ddof=1)),
                    drift_per_launch=rounded(s, 4),
                    drift_err=rounded(np.sqrt((r**2).sum() / (q.sum() - 2) / (x**2).sum()), 4),
                )
            G[t + c + b] = dict(
                clip=L[int(np.flatnonzero(q)[0])]["clip"],
                n=int(q.sum()),
                **o,
                ramp_scatter_at_equal_jump_speed_pct=rounded(C["groups"][t + c + b]["true_sd"], 1),
            )
# ---------- share of A C2 launches that would get round, if A's landing works like B's at the same ramp speed
q = (tk == "A") & (cr == "C2")
lim, wd = 0.872, 0.012
P = {}
for nm in ("low", "best", "high"):
    P[nm] = [
        rounded(norm.cdf((vR[q] * (1 + a / 100) - lim) / wd).mean(), 2) for a in [0] + W["AC2"]["ramp_change_pct_" + nm]
    ]
al, be = C["launch_jump"]["C2"]["al"], C["launch_jump"]["C2"]["be"]

need_L = lambda r: float(
    np.sqrt(
        (
            brentq(lambda v: ramp_speed_formula(v, th["muA"], th["cC2"], first_contact_loss("A", "C2")) - r, 2.5, 5)
            ** 2
            + be
        )
        / al
    )
)
rob = {}
for k in ("simple_jm3", "simple_jp3", "simple_rm25", "simple_rp25", "simple_tie", "bank_tie", "bank_jm3", "seg_tie"):
    try:
        r = J("rob_" + k)
        a = [x for x in r["table"] if x.startswith("only")][0]
        rob[k] = dict(
            th=r["th"],
            AC2_wall=r["table"][a]["AC2"],
            AC2_with_contact=r["table"]["bend friction and first contact"]["AC2"],
            A_with_friction_of_B=r["swap"]["friction as on B"],
        )
    except FileNotFoundError:
        pass
out = dict(
    about="speed of the car before jump 3; m/s, rad, m; frames = 1/120 s",
    a_launch_to_ramp=dict(
        launch_to_jump=dict(
            formula="jump2 = sqrt(al*launch^2 - be); launch = speed at the 65 mm mark of the orange ramp",
            C1=C["launch_jump"]["C1"],
            C2=C["launch_jump"]["C2"],
            loop_drag_share_of_normal_force=dict(C1=0.050, C2=0.041, range_C1=[0.046, 0.054], range_C2=[0.036, 0.045]),
        ),
        jump_to_ramp=dict(
            formula="ramp = sqrt((1-lam)^2*jump2^2*exp(-2*mu*TH) + Hy(mu) - c*Hc(mu)); polynomials highest power first",
            TH=TH,
            Hy=C["Hy"],
            Hc=C["Hc"],
            mu=dict(A=th["muA"], B=th["muB"]),
            mu_fit_sd=dict(A=C["sd"]["muA"], B=C["sd"]["muB"]),
            mu_mean_over_the_bend_range_between_laws=dict(A=[0.16, 0.28], B=[0.12, 0.24]),
            ratio_A_over_B=dict(best=1.17, range=[1.14, 1.32]),
            c=dict(C1=th["cC1"], C2=th["cC2"], range=[0.02, 0.07]),
            lam=dict(
                AC1=first_contact_loss("A", "C1"),
                AC2=first_contact_loss("A", "C2"),
                BC1=first_contact_loss("B", "C1"),
                BC2=first_contact_loss("B", "C2"),
                bounds=[0.14, 0.30],
            ),
            check="equals the step-by-step sum to 0.0001 m/s",
            exponent_dln_ramp_dln_jump=dict(law=C["n"], data=[0.97, 0.08]),
        ),
        ramp_at_jump_3p3=dict(AC1=0.761, AC2=0.831, BC1=0.884, BC2=0.936, sd=0.01),
        scatter_ramp_at_equal_jump_pct=2.6,
        scatter_measured_pct=2.7,
        reading_error_pct=0.8,
        heldout=dict(
            alternate_launches=dict(
                rms_pct=[2.8, 2.8],
                bias_pct=[0.3, 0.1],
                worst_pct=[5.6, 10.9],
                by_group_pct=dict(AC1=2.5, AC2=3.7, BC1=2.7, BC2=2.0),
                plain_share_of_jump_speed_rms_pct=[2.5, 2.9],
                group_mean_rms_pct=[3.6, 3.7],
            ),
            other_battery_pack={
                ("fit_D_predict_E" if b == "D" else "fit_E_predict_D"): J("holdpack_" + b) for b in "DE"
            },
        ),
        energy_C2_J_per_kg=J("budget"),
        share_of_loss_A_C2=dict(
            one_off_first_contact=dict(best=0.36, range=[0.27, 0.53]),
            wall_friction_in_the_bend=dict(best=0.38, range=[0.20, 0.60]),
            wheel_scrub=dict(best=0.21, range=[0.0, 0.24]),
            rolling=dict(best=0.04, range=[0.03, 0.05]),
            upper_limit_everything_that_slips=0.88,
            note="the split 60 % wall / 40 % wheel scrub comes from one law (bank) and is weakly known",
        ),
        less_wall_friction=W,
        A_with_the_friction_of_B_ramp_change_pct=dict(best=17, range=[15, 19]),
        laws={k: dict(chi2=LAWS[k]["chi"], th=LAWS[k]["th"]) for k in LAWS},
        robustness=rob,
    ),
    c_groups=G,
    sampling=dict(
        steps=[
            "launch ~ N(mean, sd) of the group (no drift needed)",
            "jump2 from launch_to_jump",
            "ramp from jump_to_ramp times exp(N(0, scatter)) with ramp_scatter_at_equal_jump_speed_pct of the group "
            "(or 2.6 %)",
            "for less wall friction multiply ramp by 1+change/100 from less_wall_friction; draw the change once per "
            "simulation run between low and high",
        ],
        common_scale_error=dict(ramp=0.025, launch_and_jump=0.035),
    ),
    A_C2=dict(
        share_that_gets_round_if_A_lands_like_B=dict(
            less_wall_friction_pct=[0] + XS, **P, note="extrapolation; measured 0 of 22"
        ),
        launch_for_half=rounded(need_L(0.873), 2),
        launch_for_90_percent=rounded(need_L(0.905), 2),
        launch_now=dict(D=G["AC2D"]["launch"]["mean"], E=G["AC2E"]["launch"]["mean"]),
    ),
)
json.dump(out, open("route/result.json", "w"), indent=1, default=float)
print(json.dumps(W, indent=0)[:1500])
print("A C2 gets round:", P, "launch needed", out["A_C2"]["launch_for_half"], out["A_C2"]["launch_for_90_percent"])
print({k: (v["launch"], v["ramp"], v["ramp_scatter_at_equal_jump_speed_pct"]) for k, v in G.items()})
pp = np.array([s["pass_times_speed_mm"] or np.nan for s in S])
print(
    "pass times speed: C1 %.1f+-%.1f, C2 %.1f+-%.1f, missing %d"
    % (
        np.nanmean(pp[cr == "C1"]),
        np.nanstd(pp[cr == "C1"]),
        np.nanmean(pp[cr == "C2"]),
        np.nanstd(pp[cr == "C2"]),
        np.isnan(pp).sum(),
    )
)
m = lambda n: np.nanmedian(np.where(np.abs(np.log(X[:, n] / vR)) < 0.25, X[:, n] / vR, np.nan))
print("readings against best:", {READINGS[n]: round(float(m(n)), 3) for n in range(len(READINGS))})
