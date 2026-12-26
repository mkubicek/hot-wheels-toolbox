# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Fits the rolling model to every launch and reads the place of the tail after the landing.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_clips_second/track_launches.py <first> <last>

Run it for all launches in pieces, for example 0 30, 30 60 and 60 89.

Input   the four launch clips (private), work/jump3_clips_second/theirrep.npz (repeated_pictures.py),
        work/jump3_clips/launches.json (only for the start values), work/jump3_photos/geometry.json,
        work/car/result.json
Output  work/jump3_clips_second/all_<first>.json: speed, touch, pitch, misfit, places of the tail
Time    about 3 minutes for all launches
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import jump3_clips_second.rolling_model as phys
import jump3_clips_second.tail_places as TL
from jump3_clips_second.camera_and_places import FOLDER, LAUNCH_SECONDS, Camera, read_clip
from jump3_clips_second.landing_road import room_under_front
from jump3_clips_second.outline_tracker import Clip, car_points, hidden_part
from jump3_clips_second.ramp_edge import HEIGHT_FIX, edge_place
from jump3_clips_second.rolling_model import PICTURE_TIME, SIDE_START, fit_motion, motion, pose

REP = np.load(FOLDER + "theirrep.npz")

FIRST_RESULTS = {x["id"]: x for x in json.load(open("jump3_clips/launches.json"))["launches"]}
BOX = dict(A=(620, 470, 300, 190), B=(510, 476, 300, 190))


class LaunchClip(Clip):
    def __init__(s, f):
        clip, i = f.split("_")
        i = int(i)
        box = BOX[clip[0]]
        t0 = LAUNCH_SECONDS[clip][i]
        v = read_clip(clip, t0 - 0.6, 8.4, box)
        w = v[~REP[f]]
        k0 = int(round(FIRST_RESULTS[f]["on_frame_at_t0"]))
        a0, a1 = k0 - 13, k0 + 48
        s.f = f
        s.clip = clip
        s.box = np.array(box)
        s.v = w[a0:a1].astype(np.float32)
        s.k = np.arange(a0, a0 + len(s.v))
        s.bg = np.median(w[: int(2.4 * 24)], 0).astype(np.uint8).astype(np.float32)
        s.cam = Camera(clip)
        s.hid = hidden_part(clip, s.bg.shape[:2], s.box)
        s.far = cv2.distanceTransform((~s.hid).astype(np.uint8), cv2.DIST_L2, 5)


def track_one_launch(f):
    cv2.setNumThreads(1)
    c = LaunchClip(f)
    # fit_motion() and tail_series() ask for the pictures by name. Here they get the ones already in memory.
    phys.Clip = lambda g: c
    TL.Clip = lambda g: c
    M = car_points()
    t = f[0]
    o = {}
    for nm, free, m in (("fix", [0, 1, 5], -0.04), ("free", [0, 1, 2, 5], -0.04)):
        best = None
        for v0, dt in ((850, 1.9), (780, 2.1), (930, 1.7)):
            x0 = [FIRST_RESULTS[f]["on_frame_at_t0"] + dt, v0, m, SIDE_START[t][0], 1.0, HEIGHT_FIX[t]]
            try:
                r = fit_motion(f, free, x0, M, ta=-2, tb=9.2)
            except Exception:
                continue
            if best is None or r[2] < best[2]:
                best = r
        if best is None:
            return f, None
        x, se, rms, med, off, mn = best
        L = edge_place(t, x[3])
        tr, off, _ = motion(t, x[1], x[3], x[2], x[4], tmax=0.13)
        ts = np.arange(4, 14, 0.02)
        P = pose(tr, ts * PICTURE_TIME, x[3], x[2], L, x[5], np.arctan(x[2]))
        r = [room_under_front(t, p, x[5]) for p in P[::5]]
        i = next((i for i in range(len(r)) if r[i][0] <= 0), len(r) - 1)
        tc = ts[::5][i]
        tt = np.arange(-3, 1, 0.01)
        Q = pose(tr, tt * PICTURE_TIME, x[3], x[2], L, x[5], np.arctan(x[2]))
        no = Q[:, 0] + 56.1 * np.cos(Q[:, 2]) + 5.5 * np.sin(Q[:, 2])
        o[nm] = dict(
            x=[float(q) for q in x],
            rms=float(rms),
            med=med,
            off=[float(q) for q in off],
            tc=float(tc),
            tn=float(np.interp(0, no, tt)),
            place=r[i][1],
            pitch=float(np.degrees(P[::5][i][2])),
            mn=float(mn),
        )
    try:
        a, ZZ, _ = TL.tail_series(f, o["fix"], M)
        o["tail"] = [
            [float(u), float(np.nanmedian(ZZ[:, q])) if np.isfinite(ZZ[:, q]).any() else None] for q, u in enumerate(a)
        ]
    except Exception as e:
        o["tail"] = str(e)
    return f, o


if __name__ == "__main__":
    F = [f for f in FIRST_RESULTS]
    a, b = int(sys.argv[1]), int(sys.argv[2])
    R = {}
    with ProcessPoolExecutor(4) as ex:
        for f, o in ex.map(track_one_launch, F[a:b]):
            R[f] = o
            j = FIRST_RESULTS[f]
            if o:
                print(
                    f,
                    j["car"],
                    j["outcome"][:7],
                    j["v_takeoff_m_s"],
                    "fix %.3f rms %.2f | free %.3f m %.3f"
                    % (o["fix"]["x"][1] / 1000, o["fix"]["rms"], o["free"]["x"][1] / 1000, o["free"]["x"][2]),
                    flush=True,
                )
    json.dump(R, open(FOLDER + f"all_{a}.json", "w"))
