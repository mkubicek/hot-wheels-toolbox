# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Can the different camera view of A and B fake a speed difference? Makes "0.1%" in docs/RESULTS.md, chapter 1.8.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/clips/camera_view_check.py

Input   work/clips/cam2_<clip>.json, work/photos/path.npz, T_B_to_A.npy, p6_green_end_Ax.json, p6_loop_end_Ax.json
Output  the effect of the camera on the passing time on the green ramp and in the upper bend, in percent; position and
        direction of the phone in the frame of A (docs/PROTOCOL.md, "Filming")
Time    about 1 second

How: a box as big as the car is moved along the road by calculation. The length it covers in each camera while it hides
one spot is compared. If both cameras saw the same, A and B would give the same length.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from clips.bend_strips import driving_lines
from clips.clip_reader import camera_of, in_own_frame

(u1, P1), (s2, P2), (u3, P3) = driving_lines()
z = np.load("photos/path.npz")
th = z["th"]


def box_corners(P, t, n, L=74.0, W=30.0, H=24.0):
    b = np.cross(t, n)
    return np.array(
        [
            P + a * L / 2 * t + w * W / 2 * b + (h * H - 8) * n
            for a in np.linspace(-1, 1, 9)
            for w in (-1, 0, 1)
            for h in (0, 0.5, 1)
        ]
    )


def length_while_hiding(l, PP, ss, places, hs):
    """distance the car travels while it covers a spot: from the box outline in the picture"""
    import cv2

    c = camera_of(l)
    out = []
    T = np.gradient(PP, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    n = np.array([0, 1.0, 0])
    hull = []
    for i in range(len(PP)):
        hull.append(cv2.convexHull(c(in_own_frame(l, box_corners(PP[i], T[i], n))).astype(np.float32)))
    for j in places:
        v = []
        for h in hs:
            p = c(in_own_frame(l, PP[j][None] + [0, h, 0]))[0]
            ins = np.array([cv2.pointPolygonTest(H, (float(p[0]), float(p[1])), False) >= 0 for H in hull])
            v.append(ss[ins].max() - ss[ins].min() if ins.any() else np.nan)
        out.append(np.nanmean(v))
    return np.array(out)


i0 = np.argmin(np.abs(u3 + 45))
uu = np.arange(-140, 130, 1.0)
O = P3[0]
t = P3[5] - P3[0]
t /= np.linalg.norm(t)
green_ramp = O + (uu + 45)[:, None] * t  # straight green ramp, extended
spots = [int(np.argmin(np.abs(uu - a))) for a in (-28, -20, -12, -4)]
seen_length = {
    l: length_while_hiding(l, green_ramp, uu, spots, (-3, 3, 9, 15)) for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4")
}
print("\ngreen ramp: car length as seen, mm:", {l: v.round(1).tolist() for l, v in seen_length.items()})
a = np.mean([seen_length["A-D-1"], seen_length["A-E-2"]], 0)
b = np.mean([seen_length["B-D-3"], seen_length["B-E-4"]], 0)
print("  camera effect A/B on passing time: %.1f %%" % (100 * (np.nanmean(a) / np.nanmean(b) - 1)))
bend_spots = [int(np.argmin(np.abs(th - a))) for a in (242, 250, 258, 266, 274, 320, 344, 356, 360)]
seen_length = {
    l: length_while_hiding(l, P2, s2, bend_spots, (0, 3, 6, 9)) for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4")
}
a = np.mean([seen_length["A-D-1"], seen_length["A-E-2"]], 0)
b = np.mean([seen_length["B-D-3"], seen_length["B-E-4"]], 0)
print("upper bend 242..360 deg: camera effect A/B on passing time, %:", (100 * (a / b - 1)).round(1).tolist())
for l in ("A-D-1", "A-E-2", "B-D-3", "B-E-4"):
    c = json.load(open(f"clips/cam2_{l}.json"))
    from scipy.spatial.transform import Rotation as Ro

    p = np.array(c["p"])
    C = -Ro.from_rotvec(p[:3]).as_matrix().T @ p[3:]
    T = np.load("photos/T_B_to_A.npy")
    C = C if l[0] == "A" else T[:3, :3] @ C + T[:3, 3]
    print(
        l,
        "phone at",
        C.round(0),
        "direction to the toy %.1f deg, height %.1f deg"
        % (np.degrees(np.arctan2(C[2], C[0])), np.degrees(np.arcsin((C[1] - 300) / np.linalg.norm(C - [0, 300, 0])))),
    )
