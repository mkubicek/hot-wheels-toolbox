# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""First estimate of where the phone stood in a launch clip and which way it looked.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/camera_start.py <clip> <track> <video file> <second>

For example: camera_start.py A-D-1 A <folder>/clip1.mov 20. The second must show the empty track, nothing moving.

Input   one picture of the clip (private; ffmpeg reads it), work/photos/pf<track>/, pm_<track>.npz: points on the toy
        whose place in mm is known from the photos
Output  work/clips/cam_<clip>.json, still_<clip>.png
Time    about 5 seconds per clip

How: SIFT points of the picture are matched with the known 3D points. The camera is found from them for 14 focal
lengths (RANSAC), the one with most matches wins and is refined: direction, position, focal length, lens bend.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


clip, t, video, sec = sys.argv[1:5]
r = subprocess.run(
    ["ffmpeg", "-v", "error", "-ss", sec, "-i", video, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
    capture_output=True,
).stdout
g = np.frombuffer(r, np.uint8).reshape(1080, 1920)
cv2.imwrite(f"clips/still_{clip}.png", g)
s = cv2.SIFT_create(12000, contrastThreshold=0.015)
kp, d = s.detectAndCompute(g, None)
xy = np.array([k.pt for k in kp])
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
keep = np.linalg.norm(z["sig"], axis=1)[pid] < 2.5
# only points on the toy, not on the table or in the room
keep &= (X[pid][:, 1] > 23) & (np.abs(X[pid][:, 0]) < 480) & (np.abs(X[pid][:, 2]) < 470)
D, P3 = D[keep], pid[keep]
I = []
J = []
S = []
for a in range(0, len(d), 2000):
    q = d[a : a + 2000] @ D.T
    o = np.argpartition(-q, 12, axis=1)[:, :12]
    for i in range(len(q)):
        c = o[i][np.argsort(-q[i, o[i]])]
        b = c[0]
        oth = [k for k in c[1:] if np.linalg.norm(X[P3[k]] - X[P3[b]]) > 4]
        s2 = q[i, oth[0]] if oth else q[i, c[-1]]
        if q[i, b] > 0.80 and (1 - q[i, b]) < 0.75 * (1 - s2):
            I.append(a + i)
            J.append(P3[b])
            S.append(q[i, b])
I, J = np.array(I), np.array(J)
p2, p3 = xy[I], X[J]
best_start = None
for focal in np.arange(1300, 2700, 100):
    K = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1.0]])
    ok, rv, tv, inl = cv2.solvePnPRansac(
        p3, p2, K, None, iterationsCount=4000, reprojectionError=6, flags=cv2.SOLVEPNP_AP3P
    )
    if ok and inl is not None and (best_start is None or len(inl) > best_start[0]):
        best_start = (len(inl), focal, rv.ravel(), tv.ravel(), inl.ravel())
n, focal, rv, tv, inl = best_start


def to_picture(x, P):
    Y = P @ Ro.from_rotvec(x[:3]).as_matrix().T + x[3:6]
    a = Y[:, :2] / Y[:, 2:]
    r2 = (a**2).sum(1)
    return a * (1 + x[7] * r2)[:, None] * x[6] + [960, 540]


x = np.r_[rv, tv, focal, 0.0]
for lim in (10, 6, 4, 4):
    e = np.linalg.norm(to_picture(x, p3) - p2, axis=1)
    k = e < lim
    x = least_squares(
        lambda v: np.r_[(to_picture(v, p3[k]) - p2[k]).ravel(), v[7] * 30],
        x,
        loss="soft_l1",
        f_scale=1.0,
        x_scale=[0.01] * 3 + [10] * 3 + [50, 0.01],
    ).x
e = np.linalg.norm(to_picture(x, p3) - p2, axis=1)
R = Ro.from_rotvec(x[:3]).as_matrix()
print(
    f"{clip}: {len(I)} matches, {k.sum()} fit, typical error {np.median(e[k]):.2f} px, focus {x[6]:.0f} px, bend "
    f"{x[7]:+.3f}, phone at {(-R.T @ x[3:6]).round(0)} mm"
)
json.dump(dict(x=x.tolist(), n=int(k.sum()), err=float(np.median(e[k]))), open(f"clips/cam_{clip}.json", "w"))
