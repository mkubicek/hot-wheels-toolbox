# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Curvature, bank and height of the driving line, and the equation of motion of the car in the upper bend.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/friction_second/bend_model.py

Input   work/route/geo.npz and the driving lines, launches.json (gather.py)
Output  a table of the line; friction per place without a fitted law
Time    about 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from friction.car_outline import make_lines

B, J = make_lines()
g = 9.81


def line_properties():
    s = B.s
    X = B.at(s)
    hd = np.unwrap(np.arctan2(np.gradient(X[:, 2]), np.gradient(X[:, 0])))
    hd = gaussian_filter1d(hd, 14, mode="nearest")
    kap = np.gradient(hd, s) * 1000
    y = gaussian_filter1d(X[:, 1], 6, mode="nearest")
    yp = np.gradient(y, s)
    return dict(
        s=s,
        kap=np.maximum(kap, 0),
        bank=np.radians(gaussian_filter1d(B.bank, 6, mode="nearest")),
        y=y,
        yp=yp,
        hd=np.degrees(hd),
    )


G = line_properties()


def run_bend(K0, s0, s1, mu, c, ds=2.0, drag=0.0, out=False, a0=0.0):
    """integrate from s0 to s1 (mm): dK/ds = -g y' - mu*(v^2 k cos b - g sin b)+ - c*(g cos b + v^2 k sin b) - a0"""
    n = max(int(np.ceil(abs(s1 - s0) / ds)), 1)
    h = (s1 - s0) / n
    sm = s0 + h * (np.arange(n) + 0.5)
    k = np.interp(sm, G["s"], G["kap"])
    b = np.interp(sm, G["s"], G["bank"])
    yp = np.interp(sm, G["s"], G["yp"])
    K = np.asarray(K0, float)
    t = np.zeros_like(K)
    Ks = [K]
    cb, sb = np.cos(b), np.sin(b)
    for i in range(n):
        f = lambda Q: (
            -g * yp[i]
            - mu * np.maximum(2 * Q * k[i] * cb[i] - g * sb[i], 0)
            - c * (g * cb[i] + 2 * Q * k[i] * sb[i])
            - a0
            - drag * 2 * Q
        )
        Km = np.maximum(K + f(K) * h / 2000, 1e-4)
        Kn = np.maximum(K + f(Km) * h / 1000, 1e-4)
        t = t + h / 1000 / np.sqrt(2 * Km)
        K = Kn
        Ks.append(K)
    return (K, t * 120, np.array(Ks)) if out else (K, t * 120)


if __name__ == "__main__":
    print("  s  angle heading curvature(1/m) bank height")
    for q in range(0, 720, 30):
        i = int(q)
        print(
            "%4d %4.0f %5.0f %5.1f %5.1f %6.1f"
            % (q, np.interp(q, B.s, B.ang), G["hd"][i], G["kap"][i], np.degrees(G["bank"][i]), G["y"][i])
        )
    L = json.load(open("route/launches.json"))
    from friction_second.bend_motion import time_and_speed_at

    C = np.arange(245, 500, 25.0)
    print(
        "\nfriction-like deceleration / (v^2 * curvature): measured -(v dv/ds) - g y'  over v^2 k, by place (s=%s)"
        % C.astype(int).tolist()
    )
    for t in "AB":
        for c in ("C1", "C2"):
            for b in "DE":
                P = [np.array(d["P"]) for d in L if (d["track"], d["car"], d["bat"]) == (t, c, b) and "P" in d]
                v = lambda s: np.median([time_and_speed_at(p, s)[1] for p in P], 0)
                a = -(v(C + 8) ** 2 - v(C - 8) ** 2) / 2 / 0.016 - g * np.interp(C, G["s"], G["yp"])
                k = np.interp(C, G["s"], G["kap"])
                bk = np.interp(C, G["s"], G["bank"])
                Nw = v(C) ** 2 * k * np.cos(bk) - g * np.sin(bk)
                Nr = g * np.cos(bk) + v(C) ** 2 * k * np.sin(bk)
                print(
                    t,
                    c,
                    b,
                    " ".join("%.2f" % x for x in a / (v(C) ** 2 * k)),
                    "| with mu on wall only (c=.03):",
                    " ".join("%.2f" % x for x in (a - 0.03 * Nr) / Nw),
                )
