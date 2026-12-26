# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""The car rolls off the edge as plain mechanics. This motion is fitted to the edges in all pictures of a launch.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/rolling_model.py

Input   work/jump3_photos/geometry.json, work/car/result.json
Output  a table for five speeds: when the rear axle leaves the ramp, and pitch and turning speed then
Time    about 1 second

Free numbers: tf (picture in which the front axle passes the edge), v (speed), m (drift sideways per mm), n0 (place
sideways at the edge), fa (factor on the turning), dh (height). Gravity sets the time scale and the lengths of car and
jump set the size, so the speed does not hang on the camera alone. track_launches.py uses fit_motion().
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips_second.outline_tracker import DIRECTIONS, Clip, find_edges, place_points, rotation, to_pixels
from jump3_clips_second.ramp_edge import HEIGHT_FIX, SHAPE, edge_place

PICTURE_TIME = 1 / 119.974
g = 9810.0
# centre of mass in front of the rear axle and above the road, radius of gyration, wheel radius, wheelbase, in mm.
# The first three are guesses from the shape of the car.
XC, YC, KG, WR, WB = 21.7, 7.0, 21.7, 6.24, 44.0
CLEARANCES = []


def underside(x):
    return min(
        np.interp(x, [-13.7, -12.9, -11.6, -2.8, 49.3], [12.1, 9.2, 3.9, 4.2, 2.8]),
        np.interp(x, [-7.6, -4.3, -1.9, 0, 1.9, 4.3, 6.2, 8.5], [3.7, 2.0, 1.3, 1.1, 1.3, 1.8, 2.5, 3.9])
        if -7.6 <= x <= 8.5
        else 9.0,
    )


def motion(t, v, n0, m, fa=1.0, xc=XC, kg=KG, dt=0.0005, tmax=0.105, belly=None):
    """returns arrays time (s, 0 = front axle at the lip), d_axle,h_axle(rear), theta, com speed; belly: height of the
    low rails above the road plane or None
    """
    yc = YC - WR
    co = SHAPE[t]["surface"]["ramp"]["coef"]
    L = edge_place(t, n0)
    surf = lambda d: (lambda x, y: co[0] + co[1] * x + co[2] * x * x + co[3] * y + co[4] * x * y + co[5] * y * y)(
        d / 40, (n0 + m * (d - L)) / 10
    )
    out = []
    # start: front axle at the lip, both axles on the ramp
    dr = L - WB
    th = np.arctan2(surf(dr) - surf(L), WB)
    w = 0.0
    tt = 0.0
    dc = dr + xc * np.cos(th) + yc * np.sin(th)
    hr = surf(dr) + WR
    phase = 1
    vh = 0.0
    hc = None
    mn = 9.0
    for i in range(400):  # back on the ramp
        s = -i * dt
        d = dr + v * s
        if s < -0.035:
            break
        a = np.arctan2(surf(d) - surf(d + WB), WB)
        out.append((s, d, surf(d) + WR, a, v))
    out = out[::-1]
    while tt < tmax:
        if phase == 1:
            c, s = np.cos(th), np.sin(th)
            ax = xc * c + yc * s  # centre of mass minus axle
            # vertical: com accel = axle accel(0) + d2/dt2 ay ; N=m(g+ay'') ; kg^2 th'' = N/m*ax  (th nose
            # down; force up at the axle behind the com turns the nose down)
            day = -xc * c - yc * s
            dday = xc * s - yc * c
            al = fa * (g + dday * w * w) * ax / (kg * kg - day * ax * fa)
            w += al * dt
            th += w * dt
            dc += v * dt
            dr = dc - (xc * np.cos(th) + yc * np.sin(th))
            hr = surf(min(dr, L)) + WR
            if dr < L:
                q = L - dr
                y = surf(L) - hr  # lip point seen from the axle, car coordinates
                yb = y * np.cos(th) + q * np.sin(th) + WR
                xb = q * np.cos(th) - y * np.sin(th)
                cl = underside(xb) - yb
                mn = min(mn, cl) if xb < WB - 7 else mn
                CLEARANCES.append((tt / PICTURE_TIME, xb, cl))
            if dr >= L:
                phase = 2
                toff = tt + dt
                hc = hr + (-xc * np.sin(th) + yc * np.cos(th))
                vh = (-xc * np.cos(th) - yc * np.sin(th)) * w - v * np.tan(np.arctan2(surf(L - 1) - surf(L), 1)) * 1.0
                off = (toff, th, w)
        else:
            vh -= g * dt
            hc += vh * dt
            dc += v * dt
            th += w * dt
            dr = dc - (xc * np.cos(th) + yc * np.sin(th))
            hr = hc - (-xc * np.sin(th) + yc * np.cos(th))
        tt += dt
        out.append((tt, dr, hr, th, v))
    return np.array(out), off, mn


def pose(tr, ts, n0, m, L, dh, ps):
    d = np.interp(ts, tr[:, 0], tr[:, 1])
    h = np.interp(ts, tr[:, 0], tr[:, 2]) + dh
    th = np.interp(ts, tr[:, 0], tr[:, 3])
    n = n0 + m * (d - L)
    # axle -> road point (x=0,y=0)
    out = []
    for a, b, c, e in zip(d, h, th, n):
        o = np.array([a, b, e]) - np.array([0, WR, 0]) @ rotation(c, 0.0, ps)
        out.append([o[0], o[1], c, 0.0, ps, o[2]])
    return np.array(out)


SIDE_START = dict(A=(-2.9, -0.028), B=(-1.0, -0.028))
FREE_NAMES = ["tf", "v", "m", "n0", "fa", "dh"]
STEPS = np.array([0.05, 8.0, 0.004, 0.3, 0.03, 0.2])
PRIOR = dict(m=0.5, n0=0.8, fa=0.06, dh=0.3)  # priors (m free)


def fit_motion(f, free, x0, M, tb=9.3, ta=-2.0, tcut=None, it=8, trim=2.2, phi=DIRECTIONS, verbose=False, prior=PRIOR):
    c = Clip(f)
    t = f[0]
    x = np.array(x0, float)
    ref = x.copy()
    ref[2] = SIDE_START[t][1]
    ref[3] = SIDE_START[t][0]
    ref[4] = 1.0
    ref[5] = HEIGHT_FIX[t]
    D = {}

    def poses(x, ks):
        L = edge_place(t, x[3])
        tr, off, mn = motion(t, x[1], x[3], x[2], x[4])
        return pose(tr, (ks - x[0]) * PICTURE_TIME, x[3], x[2], L, x[5], np.arctan(x[2])), off, mn

    for n_ in range(it):
        # nose at d=0 about 1.8 frames before the front axle passes the lip
        ks = np.array([k for k in c.k if ta - 1.8 <= k - x[0] <= tb - 1.8])
        P, off, mn = poses(x, ks)
        E = []
        for k, p in zip(ks, P):
            if k not in D:
                D[k] = c.diff(k)
            p2 = to_pixels(c.cam, place_points(M, p))
            e = find_edges(c, D[k], p2, phi)
            E.append((p2, e))
        Js = [np.array([a[0] for a in e], int) for _, e in E]
        Q = []
        for i in free:
            y = x.copy()
            y[i] += STEPS[i]
            Pi, _, _ = poses(y, ks)
            Q.append(
                [
                    (to_pixels(c.cam, place_points(M[j], p)) - p2[j]) if len(j) else np.zeros((0, 2))
                    for (p2, e), p, j in zip(E, Pi, Js)
                ]
            )
        A = []
        Yv = []
        Wt = []
        Kf = []
        for q, (k, (p2, e)) in enumerate(zip(ks, E)):
            if not e:
                continue
            dr = np.array([[np.cos(a[1]), -np.sin(a[1])] for a in e])
            A.append(np.stack([(Q[i][q] * dr).sum(1) / STEPS[free[i]] for i in range(len(free))], 1))
            Yv.append([a[2] for a in e])
            Wt.append(np.array([a[3] for a in e]) / np.sqrt(len(e) / 12))
            Kf += [k] * len(e)
        A = np.vstack(A)
        y = np.concatenate(Yv)
        w = np.concatenate(Wt)
        lim = max(trim, 5.0 - n_)
        ww = w / np.sqrt(1 + y**2) * (np.abs(y) < lim * 2)
        R = [A * np.sqrt(ww)[:, None]]
        b = [y * np.sqrt(ww)]
        for i, nm in enumerate(FREE_NAMES):
            if i in free and nm in prior:
                r = np.zeros(len(free))
                r[free.index(i)] = 1.2 / prior[nm]
                R.append(r[None])
                b.append([(ref[i] - x[i]) * 1.2 / prior[nm]])
        R = np.vstack(R)
        b = np.concatenate(b)
        dl = np.linalg.lstsq(R, b, rcond=None)[0]
        dl = np.clip(
            dl, -np.array([1.5, 120, 0.03, 1.5, 0.15, 1.0])[free], np.array([1.5, 120, 0.03, 1.5, 0.15, 1.0])[free]
        )
        x[free] += dl
        if np.all(np.abs(dl) < np.array([0.005, 0.5, 0.0005, 0.02, 0.003, 0.01])[free]):
            break
    Kf = np.array(Kf)
    rms = np.sqrt(np.mean(np.clip(y, -3, 3) ** 2))
    C = np.linalg.pinv(R.T @ R) * rms**2 * 4  # 4: neighbouring directions and frames are not independent
    med = [(int(k), float(np.median(y[Kf == k])), int((Kf == k).sum())) for k in ks if (Kf == k).any()]
    return x, np.sqrt(np.diag(C)), rms, med, off, mn


if __name__ == "__main__":
    for v in (750, 850, 900, 950, 1000):
        for t in "AB":
            CLEARANCES.clear()
            tr, off, mn = motion(t, v, SIDE_START[t][0], -0.028)
            print(
                t,
                v,
                "rear axle off after %.2f frames, pitch %.1f deg, rate %.2f rad/s = %.2f deg/frame; room under the "
                "belly %.2f mm"
                % (off[0] / PICTURE_TIME, np.degrees(off[1]), off[2], np.degrees(off[2]) * PICTURE_TIME, mn),
                " ".join("%.0f:%.1f/%.1f" % CLEARANCES[i] for i in range(0, len(CLEARANCES), 12)),
            )
