# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Calculates the way from the launch ramp through the loop to jump 2: times and speeds for a given launch speed.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/loop_model.py

Input   work/photos/ramp.npy, loop.npz, work/route/launches.json (gather.py)
Output  launch speed and drag in the loop that fit the median times of each group
Time    about 3 seconds

The drag is a fixed share c of the force on the road. launch_speed.py imports run_loop().
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.loop_line import LOOP_ANGLES, loop_points

RL = np.load("photos/ramp.npy")


def line_of_car(ds=4.0):
    lp = loop_points(10)
    O = np.array([-112.5, 305.8, -37.5])
    t = np.array([-0.52227, 0, -0.85278])
    tr = RL[-1] - RL[-30]
    tr /= np.linalg.norm(tr)
    n0 = np.cross(np.cross(tr, [0, 1, 0]), tr)
    n0 /= np.linalg.norm(n0)
    R = RL + 10 * n0
    a, b = R[-1], lp[0]
    ta = tr
    tb = lp[3] - lp[0]
    tb /= np.linalg.norm(tb)
    q = np.linspace(0, 1, 80)[1:-1, None]
    h = np.linalg.norm(b - a) * 1.02
    mid = (
        (2 * q**3 - 3 * q**2 + 1) * a
        + (q**3 - 2 * q**2 + q) * h * ta
        + (-2 * q**3 + 3 * q**2) * b
        + (q**3 - q**2) * h * tb
    )
    c, d = lp[-1], O
    tc = lp[-1] - lp[-4]
    tc /= np.linalg.norm(tc)
    h2 = np.linalg.norm(d - c)
    q2 = np.linspace(0, 1, 30)[1:, None]
    end = (
        (2 * q2**3 - 3 * q2**2 + 1) * c
        + (q2**3 - 2 * q2**2 + q2) * h2 * tc
        + (-2 * q2**3 + 3 * q2**2) * d
        + (q2**3 - q2**2) * h2 * t
    )
    jump = O + np.arange(4, 64.1, 4)[:, None] * t
    X = np.r_[R, mid, lp, end, jump]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    rs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(RL, axis=0), axis=1))]
    s65 = np.interp(65, rs, s[: len(RL)])
    i0 = len(R) + len(mid)
    s78 = np.interp(-78, -LOOP_ANGLES, s[i0 : i0 + len(lp)])
    sO = s[i0 + len(lp) + len(end) - 1]
    S = np.arange(s65, sO + 60 + 0.1, ds)
    Y = np.c_[[np.interp(S, s, X[:, k]) for k in range(3)]].T
    Y = np.c_[[gaussian_filter1d(Y[:, k], 3, mode="nearest") for k in range(3)]].T
    T = np.gradient(Y, S, axis=0)
    C = np.gradient(T, S, axis=0) * 1000
    return dict(S=S - s65, y=Y[:, 1], C=C, up=np.array([0, 1.0, 0]), s78=s78 - s65, sO=sO - s65, T=T)


P = line_of_car()


def run_loop(vL, c, out=False):
    """vL (array) at the 65 mm mark of the ramp; returns times (frames) to phase 78, to 60 mm after the edge, and
    speeds there
    """
    vL = np.atleast_1d(np.asarray(vL, float))
    S = P["S"] / 1000
    K = vL**2 / 2
    t = np.zeros_like(K)
    T = [t]
    V = [vL]
    for i in range(len(S) - 1):
        h = S[i + 1] - S[i]
        dy = (P["y"][i + 1] - P["y"][i]) / 1000
        Cm = (P["C"][i] + P["C"][i + 1]) / 2
        Tm = P["T"][i]
        gn = 9.81 * (np.array([0, 1.0, 0]) - Tm[1] * Tm)
        N = np.sqrt(((2 * K[:, None] * Cm + gn) ** 2).sum(1)) if P["S"][i] < P["sO"] else 0 * K
        Kn = np.maximum(K - 9.81 * dy - c * N * h, 1e-3)
        t = t + h * 120 / np.sqrt(K + Kn)
        K = Kn
        T.append(t)
        V.append(np.sqrt(2 * K))
    T, V = np.array(T), np.array(V)
    f = lambda A, s: np.array([np.interp(s, P["S"], A[:, j]) for j in range(A.shape[1])])
    r = (f(T, P["s78"]), T[-1], f(V, P["s78"]), V[-1])
    return (r + (T, V)) if out else r


if __name__ == "__main__":
    print(
        "path from the mark: loop 78 deg at %.0f, edge at %.0f, +60 at %.0f mm; heights mark %.0f, top %.0f, edge %.0f"
        % (P["s78"], P["sO"], P["S"][-1], P["y"][0], P["y"].max(), P["y"][-1])
    )
    for c in (0, 0.02, 0.04, 0.06):
        for v in (3.9, 4.1, 4.3):
            a = run_loop(v, c)
            print(
                "c %.2f vL %.1f: t78 %.2f  t78->jump %.2f total %.2f  v78 %.2f  vJ %.2f"
                % (c, v, a[0][0], (a[1] - a[0])[0], a[1][0], a[2][0], a[3][0])
            )
    L = json.load(open("route/launches.json"))
    from scipy.optimize import least_squares

    for t in "AB":
        for car in ("C1", "C2"):
            for b in "DE":
                g = [d for d in L if (d["track"], d["car"], d["bat"]) == (t, car, b)]
                x = np.array([(d["tl"] - d["tr"], d["tj"] - d["tl"]) for d in g])
                m = np.nanmedian(x, 0)
                r = least_squares(
                    lambda p: [
                        run_loop(p[0], p[1])[0][0] - m[0],
                        (run_loop(p[0], p[1])[1] - run_loop(p[0], p[1])[0])[0] - m[1],
                    ],
                    [4.1, 0.03],
                    diff_step=1e-3,
                )
                a = run_loop(*r.x)
                print(
                    t,
                    car,
                    b,
                    "times %.2f %.2f" % tuple(m),
                    "-> vL %.2f c %.3f v78 %.2f vJ %.2f" % (r.x[0], r.x[1], a[2][0], a[3][0]),
                    "| slopes: vL %.2f v78 %.2f vJ %.2f nose vJ %.2f"
                    % (
                        0.12 / np.median([d["sr"] for d in g]),
                        np.nan,
                        0.12 / np.median([d["sj"] for d in g]),
                        np.nanmedian([d["vjn"] for d in g]),
                    ),
                )
