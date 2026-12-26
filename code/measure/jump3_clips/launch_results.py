# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Joins all tracks of a launch and writes its results: speeds, angles, landing, end, and the motion picture by picture.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips/launch_results.py

Input   work/jump3_clips/scal.pkl, trk6/, trk7/, trk8/, rest.pkl, lorest.pkl
Output  work/jump3_clips/launches.json, final.pkl, and one line per launch
Time    2 to 20 seconds

The 29 misses were sorted by eye into dive, bounce and slide back (table MISS_TYPE: 11, 10 and 8).
"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_clips.far_rear_wheel import far_wheel_touch
from jump3_clips.landing import read_roll_track
from jump3_clips.launch_reader import FOLDER
from jump3_clips.painted_car import rotation
from jump3_clips.ramp_tools import pose_on_ramp
from jump3_clips.road_contact import CAR_LENGTH, FRONT_AXLE, HEIGHT_FIX, LANDING_EDGE, REAR_AXLE, WHEEL_RADIUS
from jump3_clips.speed_limits import RAMP_OFFSET, take_off_speed
from jump3_clips.split_limit import LAUNCH_NUMBERS
from jump3_clips.take_off_speed import MASS_BEHIND_NOSE, MASS_HEIGHT
from jump3_clips.track_roll import wheel_places

MISS_TYPE = (
    {("A-D-1", i): "dive" for i in (0, 1, 2, 4, 5, 6, 7, 8, 18)}
    | {("A-E-2", i): "dive" for i in (6, 7)}
    | {("A-D-1", i): "bounce" for i in (3, 9, 20)}
    | {("A-E-2", i): "bounce" for i in (1, 2, 3, 8, 9)}
    | {("B-D-3", i): "bounce" for i in (3, 9)}
    | {("A-D-1", i): "slides_back" for i in (10, 16)}
    | {("A-E-2", i): "slides_back" for i in (0, 4, 5)}
    | {("B-D-3", i): "slides_back" for i in (0, 4, 10)}
)
STANDING = pickle.load(open(FOLDER + "rest.pkl", "rb"))
FINAL_PLACES = pickle.load(open(FOLDER + "lorest.pkl", "rb"))
TO_METRES_PER_SECOND = 0.12  # mm/frame -> m/s


def joined_track(o):
    """k, pose (d,h,pitch,yaw,side,roll), source, se_d; without gaps"""
    key = o["key"]
    K = o["K"]
    P = o["P"]
    A = {}
    D6 = {int(k): p[:5].copy() for k, p in zip(K, P)}
    for k, p in zip(K, P):
        q = np.r_[p[:5], np.nan]
        s = int(p[5])
        if s == 0:
            q[0] += RAMP_OFFSET[key[0]]
            q[1], q[2] = pose_on_ramp(o["track"], q[0])  # the ramp part joined to the track
        A[int(k)] = (q, s, max(p[6], 0.4) if s != 2 or p[7] > 150 else max(p[6], 5.0), p[7])
    # frames filled by a straight line: again between the neighbours after the shift
    ks = sorted(A)
    m = [k for k in ks if A[k][1] != 1]
    for k in ks:
        if A[k][1] == 1:
            for j in (0, 1, 2):
                A[k][0][j] = (
                    np.interp(k, m, [A[a][0][j] for a in m])
                    if m[0] < k < m[-1]
                    else A[k][0][j] + (RAMP_OFFSET[key[0]] if j == 0 else 0)
                )
    f = FOLDER + f"trk8/{key[0]}_{key[1]:02d}.npz"
    z = read_roll_track(key, "trk8") if os.path.exists(f) else read_roll_track(key, "trk7")
    if z is not None:
        for k, p, se in zip(z["k"], z["P"], z["se"]):
            a = A[int(k)][3] if int(k) in A else 0
            A[int(k)] = (p.copy(), 3, max(0.4, float(se[0])), a)
        e = int(z["k"][-1])
        # after the last frame with roll: keep the difference between the two fits; standing cars go over to the
        # still-picture fit
        if e in D6:
            df = np.median(
                [z["P"][list(z["k"].astype(int)).index(k)][:5] - D6[k][:5] for k in z["k"].astype(int)[-4:] if k in D6],
                0,
            )
            late = [k for k in ks if k > e]
            rs = STANDING.get(key)
            de = df
            if rs is not None and late:
                de = rs["p"][:5] - np.median([D6[k][:5] for k in late[-8:]], 0)
            for j, k in enumerate(late):
                u = (j + 1) / max(1, len(late) - 8) if rs is not None else 0.0
                u = min(u, 1.0)
                A[k][0][:5] += (1 - u) * df + u * de
                if rs is not None and u == 1.0:
                    A[k][0][5] = rs["p"][5]
    ks = np.array(sorted(A))
    return ks, np.array([A[k][0] for k in ks]), np.array([A[k][1] for k in ks]), np.array([A[k][2] for k in ks]), z


CAR_POINTS = dict(
    nose=(0.0, 6.0),
    mid=(CAR_LENGTH / 2, 9.0),
    tail=(CAR_LENGTH, 8.0),
    com=(MASS_BEHIND_NOSE, MASS_HEIGHT),
    front_axle=(FRONT_AXLE, WHEEL_RADIUS),
    rear_axle=(REAR_AXLE, WHEEL_RADIUS),
)


def places_of_point(P, s, z):
    """(d,h,n) of a point on the car's centre line with yaw and roll"""
    v = np.array([CAR_LENGTH / 2 - s, 0.0, z - 9.0])
    return np.array(
        [np.array([p[0], p[4], p[1]]) + rotation(np.r_[p[:5], 0.0 if not np.isfinite(p[5]) else p[5]]) @ v for p in P]
    )[:, [0, 2, 1]]


def speed_between(K, y, a, b, n=4):
    m = (K >= a) & (K <= b) & np.isfinite(y)
    return (np.polyfit(K[m], y[m], 1)[0], int(m.sum())) if m.sum() >= n else (np.nan, int(m.sum()))


def rounded(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def results_of_launch(o):
    key = o["key"]
    t = o["track"]
    lip = LANDING_EDGE[t][0]
    K, P, src, se, z = joined_track(o)
    t0 = o["t0"]
    T = K - t0
    X = {n: places_of_point(P, *v) for n, v in CAR_POINTS.items()}
    off = HEIGHT_FIX[t]
    v, vse = take_off_speed(o)
    tc = o["t_contact"] if np.isfinite(o["t_contact"]) else o["t_height"]
    sc = o["sc"]
    rl = np.degrees(P[:, 5])
    R = dict(id=f"{key[0]}_{key[1]:02d}", clip=key[0], i=key[1], track=t, car=o["car"], battery=o["bat"], score=sc)
    out = "missed" if sc == "M" else ("stalled" if sc == "B" else "through")
    c = X["com"][:, 0]
    vis = src >= 2
    kl = K[vis].max()
    ve, _ = speed_between(K, c, kl - 8, kl)
    d_end = np.median(X["mid"][K > kl - 8, 0])
    ra_end = np.median(X["rear_axle"][K > kl - 8, 0])
    if out == "missed":
        how = MISS_TYPE[key]
    elif out == "through":
        how = dict(R="returned", X="fell_off_at_exit", Y="stopped_at_rollers").get(sc, "motor_off")
    else:
        how = (
            "hangs_in_gap"
            if ra_end < lip - 3
            else ("crawls_out_of_view" if kl < 62 or d_end > 150 else ("stops" if abs(ve) < 0.45 else "crawls"))
        )
    R.update(
        outcome=out,
        how=how,
        flags=[f for f, b in (("view_blocked", key == ("A-D-1", 11)), ("car_ran_backwards", key == ("B-D-3", 5))) if b],
        use=key not in (("A-D-1", 11), ("B-D-3", 5)),
    )
    R.update(
        on_frame_at_t0=rounded(o["n0"] + t0),
        v_takeoff_mm_per_frame=rounded(v, 3),
        v_takeoff_m_s=rounded(v * TO_METRES_PER_SECOND, 3),
        v_takeoff_se_m_s=rounded(max(vse, 0.04) * TO_METRES_PER_SECOND, 3),
        v_ramp_rear_axle_m_s=rounded(o["v_ramp"] * TO_METRES_PER_SECOND, 3),
        t_front_axle_off=rounded(o["t_front_off"]),
        t_rear_axle_off=rounded(o["t_rear_off"]),
        pitch_at_rear_off_deg=rounded(o["pitch_off"], 1),
        pitch_rate_rad_s=rounded(o["rate_off"], 1),
        v_flight_m_s=rounded(o["v_flight"] * TO_METRES_PER_SECOND, 3),
    )
    at = lambda y, x: np.interp(x, T, y) if np.isfinite(x) and T[0] <= x <= T[-1] else np.nan
    R.update(
        t_contact=rounded(tc),
        contact_seen_on="wall and height"
        if np.isfinite(o["t_contact"]) and np.isfinite(o["t_height"])
        else ("wall" if np.isfinite(o["t_contact"]) else ("height" if np.isfinite(o["t_height"]) else None)),
        d_contact=rounded(o["d_low"], 1),
        d_contact_minus_lip=rounded(o["d_low"] - lip, 1),
        pitch_at_contact_deg=rounded(o["pitch_c"], 1),
        yaw_at_contact_deg=rounded(at(np.degrees(P[:, 3]), tc), 1),
        wall_kick_px=rounded(o["wall_amp"]),
    )
    q = (T > 0) & (T <= 45)
    j = np.argmax(np.where(q, P[:, 2], -9))
    R.update(pitch_max_deg=rounded(np.degrees(P[j, 2]), 1), t_pitch_max=rounded(T[j]))
    q = np.isfinite(rl) & (T > tc + 1) & (T < tc + 9)
    if q.any() and out != "missed":
        j = np.where(q)[0][np.argmax(rl[q])]
        R.update(roll_max_deg=rounded(rl[j], 1), t_roll_max=rounded(T[j]))
    z7 = read_roll_track(key, "trk7")
    fr = far_wheel_touch(o, z7) if z7 is not None and out != "missed" else None
    if fr:
        R.update(
            t_far_rear_wheel_down=rounded(fr["t"] + tc),
            d_far_rear_wheel_minus_lip=rounded(fr["d"], 1),
            roll_then_deg=rounded(fr["roll"], 1),
            pitch_then_deg=rounded(fr["pitch"], 1),
        )
    k = tc + t0
    a, n1 = speed_between(K, c, k + 0.5, k + 4.6)
    b, n2 = speed_between(K, c, k + 7.5, k + 13)
    e, n3 = speed_between(K[vis], c[vis], k + 10, k + 25)
    R.update(
        v_before_rear_lands_m_s=rounded(a * TO_METRES_PER_SECOND, 3),
        v_landed_m_s=rounded(b * TO_METRES_PER_SECOND, 3),
        v_settled_m_s=rounded(e * TO_METRES_PER_SECOND, 3),
        v_settled_frames=n3,
        v_last_seen_m_s=rounded(ve * TO_METRES_PER_SECOND, 3),
        t_last_seen=rounded(kl - t0, 1),
    )
    if out == "stalled":
        rs = STANDING.get(key)
        w = wheel_places(rs["p"] if rs else P[len(K) - 1 - np.argmax(np.isfinite(rl[::-1]))])[0]
        q = K > kl - 3
        p = rs["p"] if rs else np.r_[np.median(P[q, :5], 0), 0.0]
        X1 = {n: places_of_point([p], *v)[0] for n, v in CAR_POINTS.items()}
        if rs:
            how = "hangs_in_gap" if w[3, 0] < lip - 2.0 or w[2, 0] < lip - 2.0 else "stops"
        R["how"] = how
        R["rest" if rs else "last_seen"] = dict(
            nose_minus_lip=rounded(X1["nose"][0] - lip, 1),
            tail_minus_lip=rounded(X1["tail"][0] - lip, 1),
            rear_axle_minus_lip=rounded(X1["rear_axle"][0] - lip, 1),
            pitch_deg=rounded(np.degrees(p[2]), 1),
            yaw_deg=rounded(np.degrees(p[3]), 1),
            roll_deg=rounded(np.degrees(p[5]), 1) if rs else None,
            sd_d_mm=4.0 if rs else 6.0,
            far_rear_wheel_minus_lip=rounded(w[3, 0] - lip, 1) if rs else None,
            near_rear_wheel_minus_lip=rounded(w[2, 0] - lip, 1) if rs else None,
            rear_seen_past_the_wall_end=key in (("A-D-1", 13), ("A-D-1", 15), ("A-D-1", 17), ("B-D-3", 6)),
        )
        if not rs and key in FINAL_PLACES and FINAL_PLACES[key][0] > 20:
            R["final_tail_minus_lip_long_strip"] = rounded(FINAL_PLACES[key][0], 0)
    j = [a for a in range(len(K)) if -5.6 <= T[a] <= 46]
    j = [a for a in j if key != ("A-D-1", 11) or (src[a] == 2 and T[a] < 14.6)]
    j = [a for a in j if key != ("B-D-3", 5) or (src[a] == 2 and T[a] < 9.0)]
    S_ = dict(t=[rounded(x) for x in T[j]], on_frame=[int(o["n0"] + x) for x in K[j]], source=[int(x) for x in src[j]])
    for n in CAR_POINTS:
        S_["d_" + n] = [rounded(x, 1) for x in X[n][j, 0]]
        S_["h_" + n] = [rounded(x - off, 1) for x in X[n][j, 1]]
    S_.update(
        pitch_deg=[rounded(x, 1) for x in np.degrees(P[j, 2])],
        yaw_deg=[rounded(x, 1) for x in np.degrees(P[j, 3])],
        roll_deg=[rounded(x, 1) for x in rl[j]],
        side_n=[rounded(x, 1) for x in P[j, 4]],
        sd_d=[rounded(x, 1) for x in se[j]],
    )
    R["series"] = S_
    R["_"] = (T, P, src, X)
    if key in (("A-D-1", 11), ("B-D-3", 5)):
        for n in (
            "t_pitch_max",
            "pitch_max_deg",
            "v_before_rear_lands_m_s",
            "v_landed_m_s",
            "v_settled_m_s",
            "v_last_seen_m_s",
            "t_last_seen",
            "rest",
            "last_seen",
            "roll_max_deg",
            "t_roll_max",
            "v_ramp_rear_axle_m_s",
        ):
            R[n] = None
        R["how"] = "not_seen" if key[1] == 11 else "crawls_out_of_view"
        if key[1] == 5:
            R.update(
                v_takeoff_m_s=None,
                v_takeoff_mm_per_frame=None,
                v_takeoff_se_m_s=None,
                t_front_axle_off=None,
                t_rear_axle_off=None,
            )
    return R


if __name__ == "__main__":
    D = [results_of_launch(o) for o in LAUNCH_NUMBERS]
    pickle.dump(D, open(FOLDER + "final.pkl", "wb"))
    out = [{k: v for k, v in r.items() if k != "_"} for r in D]
    json.dump(
        dict(
            about="jump 3, one entry per launch. d = mm along the take-off direction from the green edge, h = mm in "
            "the frame of track A as in jump3_photos (tracked heights minus 1.0 on A, 0.7 on B), t = frames of "
            "1/120 s after the nose front passed d=0, on_frame = frame on the clock of clips/on_*.npz. "
            "mm/frame x 0.12 = m/s. Angles in degrees: pitch nose-down +, yaw nose away from the camera (to "
            "the far wall) +, roll far side down +. source: 0 place of the nose picture on the ramp (both "
            "axles on the road assumed), 1 filled, 2 outline fit without roll, 3 painted-car fit with roll. "
            "sd_d is the fit error only (set to 5 mm where the car is almost out of sight). Entries with "
            "use=false: A-D-1_11 (the view is blocked after frame 14) and B-D-3_05 (this car ran tail first; "
            "the model has the wrong orientation, only roughly right). v_takeoff = speed of the centre of mass "
            "along d, straight line from the ramp to the first contact. far_rear_wheel = rear wheel on the far "
            "side, the one that comes down first.",
            lip=dict(A=LANDING_EDGE["A"][0], B=LANDING_EDGE["B"][0]),
            common_errors=dict(
                speed_scale_pct=4, speed_A_against_B_pct=2, d_mm_after_contact=2.5, h_mm=1, pitch_deg=1.5, roll_deg=4
            ),
            launches=out,
        ),
        open(FOLDER + "launches.json", "w"),
        separators=(",", ":"),
    )
    print(len(out), os.path.getsize(FOLDER + "launches.json") // 1000, "kB")
    f = lambda x, n=1: " .  " if x is None else f"%.{n}f" % x
    for r in out:
        print(
            r["id"],
            r["car"],
            r["score"],
            r["outcome"],
            r["how"],
            "| v",
            f(r["v_takeoff_m_s"], 3),
            "| off",
            f(r["t_rear_axle_off"]),
            f(r["pitch_at_rear_off_deg"]),
            f(r["pitch_rate_rad_s"]),
            "| contact",
            f(r["t_contact"]),
            f(r["d_contact_minus_lip"]),
            f(r["pitch_at_contact_deg"]),
            "| max",
            f(r["pitch_max_deg"], 0),
            "roll",
            f(r.get("roll_max_deg"), 0),
            "| far wheel",
            f(r.get("t_far_rear_wheel_down")),
            f(r.get("d_far_rear_wheel_minus_lip")),
            "| v",
            f(r["v_before_rear_lands_m_s"], 2),
            f(r["v_landed_m_s"], 2),
            f(r["v_settled_m_s"], 2),
            f(r["v_last_seen_m_s"], 2),
            "t",
            f(r["t_last_seen"], 0),
            "|",
            (
                lambda e: (
                    ""
                    if not e
                    else ("rest " if r.get("rest") else "last seen ")
                    + f(e["nose_minus_lip"], 0)
                    + " "
                    + f(e["tail_minus_lip"], 0)
                    + " ra "
                    + f(e["rear_axle_minus_lip"], 0)
                    + " p "
                    + f(e["pitch_deg"], 0)
                    + " y "
                    + f(e["yaw_deg"], 0)
                    + " r "
                    + f(e["roll_deg"], 0)
                    + " far wheel "
                    + f(e["far_rear_wheel_minus_lip"], 0)
                )
            )(r.get("rest") or r.get("last_seen")),
            r.get("final_tail_minus_lip_long_strip", ""),
        )
