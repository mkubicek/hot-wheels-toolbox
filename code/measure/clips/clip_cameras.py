# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Final cameras of the four launch clips, all fitted together with one common lens (docs/METHODS.md, chapter 3).

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/clip_cameras.py

Input   work/clips/cam_<clip>.json, still_<clip>.png (camera_start.py), work/photos/pf<track>/, pm_<track>.npz
Output  work/clips/cam2_<clip>.json: rotation, position, focal length, lens bend. Every measurement in the clips uses
        them. Prints the number of matches and their typical error in pixels.
Time    about 3 seconds

How: with the first estimate the program knows where each 3D point must appear. It looks for the point only there, fits
all four cameras, and repeats this four times with a smaller and smaller search radius (14, 9, 6, 5 pixels).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


CLIPS = ["A-D-1", "A-E-2", "B-D-3", "B-E-4"]
clip = {}


def to_picture(p, f, k, P):
    Y = P @ Ro.from_rotvec(p[:3]).as_matrix().T + p[3:6]
    a = Y[:, :2] / Y[:, 2:]
    r2 = (a**2).sum(1)
    return a * (1 + k * r2)[:, None] * f + [960, 540]


s = cv2.SIFT_create(20000, contrastThreshold=0.008)
for l in CLIPS:
    t = l[0]
    g = cv2.imread(f"clips/still_{l}.png", 0)
    kp, d = s.detectAndCompute(g, None)
    d = d.astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    z = np.load(f"photos/pm_{t}.npz", allow_pickle=True)
    X, img, pid, kpi, C = z["X"], z["img"], z["pid"], z["kp"], z["C"]
    D = np.zeros((len(img), 128), np.float32)
    for k, i in enumerate(z["ids"]):
        q = np.load(f"photos/pf{t}/{i}.npz")
        m = img == k
        D[m] = q["des"][kpi[m]]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    x = json.load(open(f"clips/cam_{l}.json"))["x"]
    cam = -Ro.from_rotvec(x[:3]).as_matrix().T @ np.array(x[3:6])
    v = C[img] - X[pid]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    u = cam - X[pid]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    ok = (
        ((v * u).sum(1) > 0.8)
        & (np.linalg.norm(z["sig"], axis=1)[pid] < 2)
        & (X[pid][:, 1] > 23)
        & (np.abs(X[pid][:, 0]) < 480)
        & (np.abs(X[pid][:, 2]) < 470)
    )
    clip[l] = dict(xy=np.array([k.pt for k in kp]), d=d, X=X, D=D[ok], pid=pid[ok], p=np.array(x[:6]))
f, bend = 1765.0, 0.0
for rnd, rad in enumerate((14, 9, 6, 5)):
    matches = {}
    for l in CLIPS:
        q = clip[l]
        e = to_picture(q["p"], f, bend, q["X"][q["pid"]])
        tr = cKDTree(q["xy"])
        nb = tr.query_ball_point(e, rad)
        best = {}
        for o, (n, p) in enumerate(zip(nb, q["pid"])):
            if n:
                sc = q["d"][n] @ q["D"][o]
                j = int(sc.argmax())
                (sc[j] > best.get(p, (0, 0))[0]) and best.__setitem__(p, (float(sc[j]), n[j]))
        a = [(p, j) for p, (sc, j) in best.items() if sc > 0.80]
        matches[l] = (q["X"][[p for p, _ in a]], q["xy"][[j for _, j in a]])

    def F(v):
        return np.concatenate(
            [
                (to_picture(v[2 + 6 * i : 8 + 6 * i], v[0] * 1000, v[1], matches[l][0]) - matches[l][1]).ravel()
                * min(1, (150 / len(matches[l][0])) ** 0.5)
                for i, l in enumerate(CLIPS)
            ]
            + [[v[1] * 60]]
        )

    x0 = np.r_[f / 1000, bend, np.concatenate([clip[l]["p"] for l in CLIPS])]
    sol = least_squares(F, x0, loss="cauchy", f_scale=1.2, x_scale=np.r_[0.03, 0.02, np.tile([0.01] * 3 + [10] * 3, 4)])
    f, bend = sol.x[0] * 1000, sol.x[1]
    for i, l in enumerate(CLIPS):
        clip[l]["p"] = sol.x[2 + 6 * i : 8 + 6 * i]
for l in CLIPS:
    e = np.linalg.norm(to_picture(clip[l]["p"], f, bend, matches[l][0]) - matches[l][1], axis=1)
    R = Ro.from_rotvec(clip[l]["p"][:3]).as_matrix()
    print(
        f"{l}: {len(e)} guided matches, {np.mean(e < 2) * 100:.0f}% within 2 px, median {np.median(e):.2f} px, phone "
        f"at {(-R.T @ clip[l]['p'][3:]).round(0)}"
    )
    json.dump(dict(p=clip[l]["p"].tolist(), f=f, k=bend), open(f"clips/cam2_{l}.json", "w"))
print("focus %.0f px, bend %+.3f" % (f, bend))
