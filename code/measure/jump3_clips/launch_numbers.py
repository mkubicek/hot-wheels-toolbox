# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Numbers of every launch: speed, times, angles, first touch, speed after the landing.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/launch_numbers.py

Run it once after track_outline.py and once more after track_roll.py.

Input   work/jump3_clips/trk6/, nosetmp.npz, wall.npz, work/clips/takeoff.json
Output  work/jump3_clips/scal.pkl and a table. Times are in pictures (1/120 s) after the nose passes the edge.
Time    about 1 second
"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.launch_reader import FOLDER, KEYS, LAUNCHES
from jump3_clips.nose_places import NOSES, nose_in_mm
from jump3_clips.ramp_speed import NOSE_TO_TRACK, rear_axle_places
from jump3_clips.ramp_tools import pose_on_ramp
from jump3_clips.road_contact import (
    CAR_LENGTH,
    FRONT_AXLE,
    LANDING_EDGE,
    RAMP_EDGE,
    REAR_AXLE,
    WHEEL_RADIUS,
    first_touch,
    point_of_car,
    road_height,
)

TO_DEGREES = 180 / np.pi
REAR_BEHIND = REAR_AXLE - CAR_LENGTH / 2
FRONT_AHEAD = CAR_LENGTH / 2 - FRONT_AXLE
WALL_DELAY = dict(
    A=0.0, B=0.5
)  # wall signal comes this much early compared with the tracked height (one number per track)


def all_poses(key, q):
    """all frames: k, d,h,pitch,yaw,side, source (0 ramp picture fit of the nose, 1 filled, 2 outline fit), se_d,
    visible area
    """
    t = key[0][0]
    z = np.load(FOLDER + f"trk6/{key[0]}_{key[1]:02d}.npz")
    T = {int(k): np.r_[p, 2, s[0], a] for k, p, s, a in zip(z["k"], z["P"], z["se"], z["area"])}
    R = {}
    if f"{key[0]}_{key[1]:02d}" in NOSES.files:
        for r in nose_in_mm(key):
            if r[3] > 0.5 and r[1] < -22 and int(r[0]) not in T:
                d = r[1] + NOSE_TO_TRACK[key[0]]
                h, th = pose_on_ramp(t, d)
                R[int(r[0])] = np.array(
                    [d, h, th, 0.3 * np.pi / 180, dict(A=-1.9, B=0.0)[t] - 0.028 * (d + 36), 0, 0.7, 200.0]
                )
    k0 = min(T)
    v, c = q
    for k in range(min(list(R) + [k0]), k0):  # gap between the two sources: straight line for d, smooth pitch
        if k not in R:
            d = v * k + c
            R[k] = np.array(
                [d, np.nan, np.nan, 0.3 * np.pi / 180, dict(A=-1.9, B=0.0)[t] - 0.028 * (d + 36), 1, 1.0, 200.0]
            )
    for k in range(min(R) if R else k0, -6, -1):
        k -= 1
        if k < -5:
            break
        d = v * k + c
        h, th = pose_on_ramp(t, d)
        R[k] = np.array([d, h, th, 0.3 * np.pi / 180, dict(A=-1.9, B=0.0)[t] - 0.028 * (d + 36), 1, 1.5, 0.0])
    A = {**R, **T}
    K = np.array(sorted(A))
    P = np.array([A[k] for k in K])
    m = np.isfinite(P[:, 1])
    for j in (1, 2):
        P[~m, j] = np.interp(K[~m], K[m], P[m, j])
    return K, P


def lowest_front_point(p):
    q = [point_of_car(p, 1.0, 4.4), point_of_car(p, 4.0, 3.6)]
    a = point_of_car(p, FRONT_AXLE, WHEEL_RADIUS)
    return min(q + [(a[0], a[1] - WHEEL_RADIUS)], key=lambda x: x[1])


def crossing(K, y, lev, k1=-9, k2=99):
    for a, b, ya, yb in zip(K[:-1], K[1:], y[:-1], y[1:]):
        if a >= k1 and b <= k2 and ya < lev <= yb:
            return a + (lev - ya) / (yb - ya)
    return np.nan


def mean_speed(K, y, a, b, n=4):
    m = (K >= a) & (K <= b)
    return np.polyfit(K[m], y[m], 1)[0] if m.sum() >= n else np.nan


def numbers_of_launch(key):
    t = key[0][0]
    r = LAUNCHES[key]
    s = rear_axle_places(key)
    m = s[:, 1] < -6
    if key == ("A-D-1", 11):
        m[:] = False
    if m.sum() >= 5:
        c, cv = np.polyfit(s[m, 0], s[m, 1], 1, cov=True)
        v, se = c[0], np.sqrt(cv[0, 0])
        q = (v, c[1] + REAR_BEHIND)
    else:
        v = se = np.nan
        q = (7.3, -35.0)
    K, P = all_poses(key, q)
    d, h, th = P[:, 0], P[:, 1], P[:, 2]
    nose = np.array([point_of_car(p, 0.0, 6.0) for p in P])
    tail = np.array([point_of_car(p, CAR_LENGTH, 8.0) for p in P])
    ra = np.array([point_of_car(p, REAR_AXLE, WHEEL_RADIUS) for p in P])
    fa = np.array([point_of_car(p, FRONT_AXLE, WHEEL_RADIUS) for p in P])
    t0 = crossing(K, nose[:, 0], 0.0, -9, 12)
    o = dict(
        key=key,
        clip=key[0],
        i=key[1],
        track=t,
        car=r["car"],
        bat=r["bat"],
        sc=r["sc"],
        v_ramp=v,
        v_se=se,
        t0=t0,
        n0=int(round(r["tn"])),
        K=K,
        P=P,
        nose=nose,
        tail=tail,
        ra=ra,
        fa=fa,
    )
    rl = RAMP_EDGE[t][0]
    ll = LANDING_EDGE[t][0]
    tr = crossing(K, ra[:, 0], rl, 0, 30)
    tf = crossing(K, fa[:, 0], rl, -4, 20)
    o["t_front_off"] = tf - t0
    o["t_rear_off"] = tr - t0
    tc, amp, k1 = first_touch(key)
    low = np.array([lowest_front_point(p) for p in P])
    gap = low[:, 1] - np.array([road_height(t, max(x, ll)) for x in low[:, 0]])
    ks = [
        j
        for j, k in enumerate(K)
        if gap[j] > 0.8 and gap[j] < 14 and t0 + 4 < k < (np.ceil(tc) if tc is not None and amp > 0.3 else t0 + 13)
    ][-3:]
    th_c = np.nan
    if len(ks) >= 2:
        pf = np.polyfit(K[ks], gap[ks], 1)
        th_c = -pf[1] / pf[0] if pf[0] < -0.5 else np.nan
    near = amp is not None and amp > 0.3
    tw = tc + WALL_DELAY[t] if near else np.nan
    tcon = np.nanmean([tw, th_c]) if near and np.isfinite(th_c) and abs(tw - th_c) < 1.5 else (tw if near else np.nan)
    o.update(t_contact=tcon - t0, t_wall=tw - t0, t_height=th_c - t0, wall_amp=amp if amp is not None else np.nan)
    # place of the lowest front point when road height is reached (straight on from the frames before)
    tt = tcon if np.isfinite(tcon) else th_c
    if np.isfinite(tt) and len(ks) >= 2:
        o["d_low"] = np.polyval(np.polyfit(K[ks], low[ks, 0], 1), tt)
        o["d_nose_c"] = np.polyval(np.polyfit(K[ks], nose[ks, 0], 1), tt)
        o["pitch_c"] = np.polyval(np.polyfit(K[ks], th[ks], 1), tt) * TO_DEGREES
    else:
        o["d_low"] = o["d_nose_c"] = o["pitch_c"] = np.nan
    kend = tt if np.isfinite(tt) else tr + 2
    o["pitch_off"] = np.interp(tr, K, th) * TO_DEGREES if np.isfinite(tr) else np.nan
    m = (K >= tr - 2.6) & (K <= min(tr + 1.6, kend + 0.3))
    o["rate_off"] = np.polyfit(K[m], th[m], 1)[0] * 120 if m.sum() >= 3 else np.nan
    m = (K >= tr - 1.6) & (K <= kend + 0.2)
    o["v_flight"] = np.polyfit(K[m], d[m], 1)[0] if m.sum() >= 3 else np.nan
    m = (K >= 0) & (K <= t0 + 45)
    j = np.argmax(np.where(m, th, -9))
    o["pitch_max"] = th[j] * TO_DEGREES
    o["t_pmax"] = K[j] - t0
    # tail down: rear wheel bottom reaches road level
    rb = ra[:, 1] - WHEEL_RADIUS - np.array([road_height(t, max(x, ll)) for x in ra[:, 0]])
    tt2 = np.nan
    for a in range(len(K) - 1):
        if K[a] > kend and rb[a] > 0.6 >= rb[a + 1]:
            tt2 = K[a] + (rb[a] - 0.6) / (rb[a] - rb[a + 1])
            break
    j = [a for a in range(len(K)) if K[a] > kend and K[a] < kend + 14]
    o["t_tail"] = tt2 - t0
    o["d_ra_tail"] = np.interp(tt2, K, ra[:, 0]) if np.isfinite(tt2) else np.nan
    j = [a for a in range(len(K)) if K[a] > kend + 2 and th[a] * TO_DEGREES < 9]
    o["t_level"] = K[j[0]] - t0 if j else np.nan
    o["d_ra_level"] = ra[j[0], 0] if j else np.nan
    if np.isfinite(tt):
        o["v_mid"] = mean_speed(K, d, tt + 0.5, tt + 5.5)
        vis = P[:, 7] > 110
        o["v_after"] = mean_speed(K[vis], d[vis], tt + 9.5, tt + 25, 4)
        o["v_after_n"] = int(((K >= tt + 9.5) & (K <= tt + 25) & vis).sum())
        o["v_after_early"] = mean_speed(K[vis], d[vis], tt + 7.5, tt + 13, 4)
    else:
        o["v_mid"] = o["v_after"] = o["v_after_early"] = np.nan
        o["v_after_n"] = 0
    m = K >= K[-1] - 8
    o["v_end"] = np.polyfit(K[m], d[m], 1)[0]
    o["k_end"] = int(K[-1])
    o["d_end"] = np.median(d[m])
    o["nose_end"] = np.median(nose[m, 0])
    o["tail_end"] = np.median(tail[m, 0])
    o["ra_end"] = np.median(ra[m, 0])
    o["h_end"] = np.median(h[m])
    o["pitch_end"] = np.median(th[m]) * TO_DEGREES
    o["d_max"] = d.max()
    return o


if __name__ == "__main__":
    O = [numbers_of_launch(k) for k in KEYS]
    pickle.dump(O, open(FOLDER + "scal.pkl", "wb"))
    f = lambda x: "  . " if x is None or not np.isfinite(x) else "%5.1f" % x
    print(
        "key        sc  v_ramp   t0 | t_ro pit  rate vfl | t_c(wall,height) amp dlow pit | pmax@ | t_tail d_ra lev "
        "d_ra | vmid v_early v_after(n) | end k d nose tail v"
    )
    for g in (("A", "C2"), ("B", "C2"), ("B", "C1"), ("A", "C1")):
        for o in O:
            if (o["track"], o["car"]) != g:
                continue
            print(
                f"{o['clip']}_{o['i']:02d} {o['sc']} {o['v_ramp']:5.2f}+-{o['v_se']:.2f} {o['t0']:5.2f} |",
                f(o["t_rear_off"]),
                f(o["pitch_off"]),
                f(o["rate_off"]),
                f(o["v_flight"]),
                "|",
                f(o["t_contact"]),
                f(o["t_wall"]),
                f(o["t_height"]),
                "%.2f" % o["wall_amp"],
                f(o["d_low"]),
                f(o["pitch_c"]),
                "|",
                f(o["pitch_max"]),
                f(o["t_pmax"]),
                "|",
                f(o["t_tail"]),
                f(o["d_ra_tail"]),
                f(o["t_level"]),
                f(o["d_ra_level"]),
                "|",
                f(o["v_mid"]),
                f(o["v_after_early"]),
                f(o["v_after"]),
                o["v_after_n"],
                "|",
                o["k_end"],
                f(o["d_end"]),
                f(o["nose_end"]),
                f(o["tail_end"]),
                "%.2f" % o["v_end"],
            )
