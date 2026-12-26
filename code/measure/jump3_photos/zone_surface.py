# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""The surface of jump 3 on both tracks: ramp, lower road, and the road behind the first joint.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos/zone_surface.py

Input   shape_model.py with its files, work/jump3_photos/farA.json (behind_joint_lines.py)
Output  work/jump3_photos/sections_A.npz, sections_B.npz (cross-sections with 13 points each), zone_A.obj, zone_B.obj
Time    about 2 seconds

The left corner is soft and in the shade. Its points were read on a grid of 1 mm in the photos of A and typed here, B
has the same points moved.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator as PC
from scipy.interpolate import UnivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_photos.average_runs as avg
import jump3_photos.shape_model as MO
from jump3_photos.smooth_surfaces import FOLDER

# Corners between floor and wall. The left ones are sharp at both ends and soft in between. They were read on a grid
# of 1 mm and checked by triangulating the darkest line.
_ramp_left = np.array(
    [[-88, -15.5], [-80, -16.0], [-64, -16.9], [-48, -17.8], [-32, -18.6], [-16, -19.1], [-3.8, -19.2]]
)
_road_left = np.array(
    [
        [57.3, -34.0],
        [64, -34.3],
        [72, -34.1],
        [80, -33.7],
        [88, -33.1],
        [96, -32.5],
        [104, -31.8],
        [112, -31.1],
        [120, -30.4],
        [128, -29.5],
        [136, -28.4],
        [144, -27.3],
        [152, -26.2],
        [160, -25.2],
        [168, -24.2],
        [176.9, -23.1],
    ]
)
RAMP_CORNER_LEFT = {"A": _ramp_left, "B": _ramp_left + [-1.4, 2.25]}
ROAD_CORNER_LEFT = {
    "A": _road_left,
    "B": _road_left
    + np.c_[np.full(len(_road_left), -0.25), np.interp(_road_left[:, 0], [57, 130, 177], [0.9, 0.9, 0.6])],
}
RAMP_CORNER_RIGHT = {t: np.array(MO.RAMP_CORNER_RIGHT[t]) for t in "AB"}
ROAD_CORNER_RIGHT = {t: np.array(MO.CORNER_RIGHT[t]) for t in "AB"}
f1 = lambda a: PC(a[:, 0], a[:, 1], extrapolate=True)
TOP_LEFT = {t: np.array(MO.WALL_TOP_LEFT[t]) for t in "AB"}
TOP_RIGHT = {t: np.array(MO.WALL_TOP_RIGHT[t]) for t in "AB"}  # outer top edges
ERRORS = {
    "A": {"gap": [0.10, 0.10, 0.10], "drop": [0.15, 0.15, 0.15]},
    "B": {"gap": [0.35, 0.15, 0.10], "drop": [0.3, 0.15, 0.25]},
}
middle_of = lambda q: (np.array(q["P0"]) + np.array(q["P1"])) / 2


def right_corner(t):
    F = json.load(open(FOLDER + f"far{t}.json"))
    line = np.array([middle_of(o[0]) for o in F["RC"]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, [0, 2]], axis=0), axis=1))]
    fd, fn, fh = [UnivariateSpline(s, line[:, k], k=3, s=c) for k, c in ((0, 0.3), (2, 0.3), (1, 0.1))]

    def P(u, w, bank=0.12, curl=0.0):
        p = np.array([fd(u), fn(u)])
        g = np.array([fd.derivative()(u), fn.derivative()(u)])
        g /= np.linalg.norm(g)
        q = p + w * np.array([g[1], -g[0]])
        return np.array([q[0], fh(u) + bank * w + curl * w * w, q[1]])  # w>0: to the left

    return P, s


def gapdrop(t):
    a = np.mean([avg.LIPS[r] for r in avg.RUNS[t]], 0)
    o = {}
    for i in range(5):
        o[str(int(a[i, 0]))] = dict(gap=round(a[i, 3] - a[i, 1], 2), drop=round(a[i, 2] - a[i, 4], 2))
    for n, k in (("-12", 0), ("0", 1), ("12", 2)):
        o[n].update(gap_sd=ERRORS[t]["gap"][k], drop_sd=ERRORS[t]["drop"][k])
    return o


def slope(f, d, n, e=1.0):
    return float(np.degrees(np.arctan((f([d + e], [n])[0] - f([d - e], [n])[0]) / (2 * e))))


def ramp_h(t, d, n):
    return float(MO.RAMP[t]([d], [n])[0])


def road_h(t, d, n):
    return float(MO.ROAD[t]([min(d, 175.0)], [n])[0])


# --- behind the joint: right corner measured on A (8 pieces of 9 mm), B = the same moved; bank from the triangulated
# left corner, floor in between as a parabola
CORNER, sl = right_corner("A")
B_SHIFT = np.array([0.0, -2.25, 0.6])


def right_corner_of(t, s):
    q = CORNER(s, 0.0)
    return q + (B_SHIFT if t == "B" else 0)


def to_the_left(s):
    return CORNER(s, 1.0, 0.0) - CORNER(s, 0.0, 0.0)


FLOOR_WIDTH = PC([0, 4, 10, 66], [41.0, 39.0, 38.0, 38.0])
LEFT_CORNER_HEIGHT = PC([0, 10, 22, 66], [4.5, 5.6, 6.5, 6.5])
JOINT_STEP = {
    "A": road_h("A", 173, 17.0) - right_corner_of("A", 0)[1] - 0.05,
    "B": road_h("B", 172.7, 17.6) - right_corner_of("B", 0)[1] - 0.34,
}  # flush (A) / 0.3 lower (B) at the right end of the joint


def floor_height(s, w):
    W, U = float(FLOOR_WIDTH(s)), float(LEFT_CORNER_HEIGHT(s))
    a = 0.10
    b = (U - a * W) / W**2
    return a * w + b * w * w


def floor_behind_joint(t, s, w):
    q = right_corner_of(t, s) + w * to_the_left(s)
    return np.array([q[0], q[1] + JOINT_STEP[t] * np.exp(-s / 12.0) + floor_height(s, w), q[2]])


LEFT_TOP = np.array([[187.9, 257.02, -13.91], [205.9, 258.73, -7.18], [222.1, 260.66, 0.65], [237.6, 262.66, 10.49]])
RIGHT_TOP = np.array([[174.6, 240.14, 28.41], [201.1, 239.39, 35.58], [222.5, 239.34, 48.15]])


def wall_top_hit(t, s, C):
    C = C + (B_SHIFT if t == "B" else 0)
    a = right_corner_of(t, s)
    l = to_the_left(s)
    nr = np.array([-l[2], 0, l[0]])
    e = (C - a) @ nr
    if e.min() > 0 or e.max() < 0:
        return None
    i = np.argsort(e)
    return float(np.interp(0, e[i], ((C - a) @ l)[i])), float(np.interp(0, e[i], C[i, 1]))


_S = np.linspace(0, 64, 65)
_TAB = {}


def wall_top_in_section(t, s, C):
    """outer top line -> (w,h) in the section s; outside the measured part the distance from the right corner is held
    and the height goes on as a straight line
    """
    k = (t, round(float(C[0, 0]), 1))
    if k not in _TAB:
        q = [(u, *h) for u in _S for h in [wall_top_hit(t, u, C)] if h is not None]
        q = np.array(q)
        _TAB[k] = (q[:, 0], q[:, 1], q[:, 2], np.polyfit(q[:, 0], q[:, 2], 1)[0])
    u, w, h, m = _TAB[k]
    x = np.clip(s, u[0], u[-1])
    return float(np.interp(x, u, w)), float(np.interp(x, u, h) + m * (s - x))


# --- cross-sections for the 3D surface: left inner top, left corner, 9 floor points, right corner, right inner top
def sections(t):
    F = np.linspace(0, 1, 11)
    ramp = []
    road = []
    back = []
    th = 1.8
    gl, gr = f1(RAMP_CORNER_LEFT[t]), f1(RAMP_CORNER_RIGHT[t])
    d0 = -86.5 - (1.4 if t == "B" else 0)
    sh = np.array([-1.4, -0.8, 2.25]) if t == "B" else np.zeros(3)
    for u in np.linspace(0, 1, 18):
        d = d0 + u * (-3.0 - d0)
        nn = float(gl(min(d, -3.8))) + F * (float(gr(min(d, -2.0))) - float(gl(min(d, -3.8))))
        dd = d0 + u * (np.array([float(MO.lip_place(t, x, "g")) for x in nn]) - d0)
        fl = [[a, ramp_h(t, a, b), b] for a, b in zip(dd, nn)]
        dl, dr = dd[0] - sh[0], dd[-1] - sh[0]
        tl = [
            dd[0],
            293.0 - 0.08 * (dl + 75) + sh[1],
            -14.4 - 0.0733 * (dl + 75) + (-0.6 * max(0, (dl + 45) / 41)) * 0 + sh[2],
        ]
        tr = [dd[-1], 279.5 - 0.0167 * (dr + 75) + sh[1], 26.5 - 0.107 * (dr + 75) + sh[2]]
        ramp.append([tl] + fl + [tr])
    cl, cr = f1(ROAD_CORNER_LEFT[t]), f1(ROAD_CORNER_RIGHT[t])
    tl = lambda d: [
        d,
        float(np.interp(d, TOP_LEFT[t][:, 0], TOP_LEFT[t][:, 1])),
        float(np.interp(d, TOP_LEFT[t][:, 0], TOP_LEFT[t][:, 2])) + th,
    ]
    tr = lambda d: [
        d,
        float(np.interp(d, TOP_RIGHT[t][:, 0], TOP_RIGHT[t][:, 1])),
        float(np.interp(d, TOP_RIGHT[t][:, 0], TOP_RIGHT[t][:, 2])) - th,
    ]
    # the joint is skewed: d = 172.7 at n 0, about 176.5 at the left corner, 169.9 at the right one
    jd = lambda n: float(np.interp(n, [-23, -12, 0, 17], [176.6, 175.3, 172.6, 169.9])) - (0.2 if t == "B" else 0)
    for u in np.linspace(0, 1, 30):
        d = 57.2 + u * (172.6 - 57.2)
        a, b = float(cl(d)), float(cr(min(d, 169.9 if t == "A" else 169.4)))
        nn = a + F * (b - a)
        dd = np.array([float(MO.lip_place(t, x, "b")) for x in nn])
        dd = dd + u * (np.array([jd(x) for x in nn]) - dd)
        fl = [[x, road_h(t, x, y), y] for x, y in zip(dd, nn)]
        road.append([tl(dd[0])] + fl + [tr(dd[-1])])
    for s in np.linspace(0, 64, 17):
        W = float(FLOOR_WIDTH(s))
        wl, hl = wall_top_in_section(t, s, LEFT_TOP)
        wr, hr = wall_top_in_section(t, s, RIGHT_TOP)
        a = right_corner_of(t, s)
        l = to_the_left(s)
        q = a + (wl - th) * l
        r = a + (wr + th) * l
        back.append(
            [[q[0], hl, q[2]]] + [floor_behind_joint(t, s, w).tolist() for w in W * (1 - F)] + [[r[0], hr, r[2]]]
        )
    return np.array(ramp), np.array(road), np.array(back)


def write_obj(fn, parts):
    with open(fn, "w") as f:
        f.write(
            "# d h n in mm (d along the take-off, h up, n to the right looking along d). Inner surfaces only, slots "
            "left out, sheet without thickness\n"
        )
        k = 1
        for nm, q in parts:
            f.write(f"o {nm}\n")
            m, n = q.shape[:2]
            for r in q:
                f.writelines("v %.3f %.3f %.3f\n" % tuple(p) for p in r)
            for i in range(m - 1):
                for j in range(n - 1):
                    a = k + i * n + j
                    f.write(f"f {a} {a + 1} {a + n}\nf {a + 1} {a + n + 1} {a + n}\n")
            k += m * n


if __name__ == "__main__":
    for t in "AB":
        g, r, b = sections(t)
        np.savez(FOLDER + f"sections_{t}.npz", ramp=g, road=r, back=b)
        write_obj(FOLDER + f"zone_{t}.obj", (("ramp", g), ("road", r), ("road_behind_joint", b)))
        print(t, "offset at the joint", round(JOINT_STEP[t], 2), "gap/drop", gapdrop(t))
        print(
            "  ramp floor width at start/mid/lip",
            [round(float(q[11][2] - q[1][2]), 1) for q in (g[0], g[9], g[-1])],
            "road floor width",
            [
                (
                    round(q[6][0]),
                    round(float(np.linalg.norm(q[11] - q[1])), 1),
                    round(float((q[11][2] + q[1][2]) / 2), 2),
                )
                for q in r[::4]
            ],
        )
        print(
            "  left wall height",
            [round(float(q[0][1] - q[1][1]), 1) for q in r[::6]],
            "leans in by",
            [round(float(q[0][2] - q[1][2]), 1) for q in r[::6]],
            "right wall height",
            [round(float(q[12][1] - q[11][1]), 1) for q in r[::6]],
            "leans out by",
            [round(float(q[12][2] - q[11][2]), 1) for q in r[::6]],
        )
        print(
            "  behind: width",
            [round(float(FLOOR_WIDTH(s)), 1) for s in (0, 10, 30, 60)],
            "left wall height",
            [round(float(q[0][1] - q[1][1]), 1) for q in b[::4]],
            "right",
            [round(float(q[12][1] - q[11][1]), 1) for q in b[::4]],
        )
        print(
            "  middle: joint before",
            r[-1][6].round(2).tolist(),
            "after",
            b[0][6].round(2).tolist(),
            b[4][6].round(2).tolist(),
            b[8][6].round(2).tolist(),
            b[-1][6].round(2).tolist(),
        )
