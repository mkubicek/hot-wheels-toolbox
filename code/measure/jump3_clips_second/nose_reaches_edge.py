# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""A speed scale without the camera: at which speed does the nose just reach the edge of the lower road?

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/nose_reaches_edge.py

Input   work/jump3_photos/geometry.json, work/car/result.json
Output  the speed below which a car dives through the gap, for the measured shapes and for small changes of them
Time    about 7 seconds

Compared with the slowest launch that did not dive, this shows how far off the speed scale of the clips is.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips_second.landing_road import landing_edge, road_height
from jump3_clips_second.ramp_edge import edge_place
from jump3_clips_second.rolling_model import KG, SIDE_START, WR, XC, motion


def edge_seen_from_car(t, v, n0=None, m=-0.04, fa=1.0, gapadd=0.0, dropadd=0.0, xc=XC, kg=KG):
    """car coordinates of the front edge of the lower road (at the car's middle line) while the nose comes down: x when
    the edge is at y=3.9 (lower lip) and y=7 (front of the nose)
    """
    n0 = SIDE_START[t][0] if n0 is None else n0
    L = edge_place(t, n0)
    tr, off, _ = motion(t, v, n0, m, fa, xc=xc, kg=kg, tmax=0.13)
    out = []
    for tt, dr, hr, th, _ in tr[tr[:, 0] > 0.03]:
        n = n0 + m * (dr + 50 - L)
        D = landing_edge(t, n) + gapadd - dr
        H = road_height(t, 58, n) - dropadd - hr
        x = D * np.cos(th) - H * np.sin(th)
        y = D * np.sin(th) + H * np.cos(th) + WR
        out.append((y, x, th))
    o = np.array(out)

    def at(yy, c):
        i = np.nonzero((o[:-1, 0] < yy) & (o[1:, 0] >= yy))[0]
        if len(i) == 0:
            return np.nan
        i = i[0]
        f = (yy - o[i, 0]) / (o[i + 1, 0] - o[i, 0])
        return o[i, c] + f * (o[i + 1, c] - o[i, c])

    return at(3.9, 1), at(7.0, 1), np.degrees(at(5.0, 2))


def find_speed(t, target, which, **k):
    a, b = 550.0, 1000.0
    for _ in range(26):
        c = (a + b) / 2
        x = edge_seen_from_car(t, c, **k)[which]
        if x > target:
            a = c
        else:
            b = c
    return c


if __name__ == "__main__":
    for t in "AB":
        for nm, k in (
            ("best", {}),
            ("fa .94", dict(fa=0.94)),
            ("fa 1.06", dict(fa=1.06)),
            ("gap +.45", dict(gapadd=0.45)),
            ("drop +.4", dict(dropadd=0.4)),
            ("xc 20.1", dict(xc=20.1)),
            ("xc 23.3", dict(xc=23.3)),
            ("kg 22.9", dict(kg=22.9)),
        ):
            print(
                t,
                nm,
                "dive below %.0f mm/s, lands on the road (edge 0/3/6 mm behind the lower lip) above %.0f %.0f %.0f"
                % (
                    find_speed(t, 56.1, 1, **k),
                    find_speed(t, 55.6, 0, **k),
                    find_speed(t, 52.6, 0, **k),
                    find_speed(t, 49.6, 0, **k),
                ),
                "pitch then %.0f" % edge_seen_from_car(t, 760, **k)[2],
            )
