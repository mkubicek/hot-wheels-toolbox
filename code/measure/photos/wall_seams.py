# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Finds the dark line of a wall joint in every flattened photo and saves the brightness across it at four heights.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/wall_seams.py <joint> <A or B> [<half>]

Joints: 1st_blue, 2nd_blue, 3rd_blue, to_green.

Input   work/photos/wall_<joint>_<track><half>.npz (wall_views.py)
Output  work/photos/ws_<joint>_<track><half>.npz, for wall_steps.py
Time    some seconds per joint
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


key, tag = sys.argv[1:3]
sfx = sys.argv[3] if len(sys.argv) > 3 else ""
z = np.load(f"photos/wall_{key}_{tag}{sfx}.npz")
im, C, w, a, b, lo, hi = z["im"], z["C"], z["w"].astype(float), z["a"], z["b"], float(z["lo"]), float(z["hi"])
K = 10.0
A0, B0 = a[0] - 0.05, b[0] - 0.05
n = len(im)
if n == 0:
    print(tag, key, "no photos")
    sys.exit()
h0, h1 = lo + 1.5, hi - 3.5
q = np.arange(h0, h1, 0.25)
xx = np.arange(-5, 5, 0.05)
out = []
tau = C[:, 0] / C[:, 2]
for i in range(n):
    g = im[i]
    hp = g - cv2.GaussianBlur(g, (0, 0), 12)
    L = gaussian_filter(hp, 1.2)
    # the darkest straight line: place c and slant m
    best = None
    for c in np.arange(-5, 5.01, 0.15):
        for m in np.arange(-0.42, 0.43, 0.03):
            v = map_coordinates(L, [((c + m * (q - q.mean())) - A0) * K - 0.5, (q - B0) * K - 0.5], order=1).mean()
            best = (v, c, m) if best is None or v < best[0] else best
    _, c, m = best
    for _ in range(2):
        cc = [
            (
                map_coordinates(
                    L, [((c + dc + (m + dm) * (q - q.mean())) - A0) * K - 0.5, (q - B0) * K - 0.5], order=1
                ).mean(),
                c + dc,
                m + dm,
            )
            for dc in np.arange(-0.12, 0.121, 0.03)
            for dm in np.arange(-0.03, 0.031, 0.01)
        ]
        _, c, m = min(cc)
    pr = []
    for e0, e1 in zip(np.linspace(h0, h1, 5)[:-1], np.linspace(h0, h1, 5)[1:]):
        r = np.arange(e0, e1, 0.1)
        pr.append(
            map_coordinates(
                g,
                [
                    ((xx[:, None] + c + m * (r - q.mean())) - A0) * K - 0.5,
                    np.broadcast_to((r - B0) * K - 0.5, (len(xx), len(r))),
                ],
                order=1,
            ).mean(1)
        )
    out.append(dict(c=c, m=m, depth=-best[0], pr=np.array(pr)))
D = np.array([o["depth"] for o in out])
P = np.array([o["pr"] for o in out])
np.savez(
    f"photos/ws_{key}_{tag}{sfx}.npz",
    P=P,
    tau=tau,
    D=D,
    c=[o["c"] for o in out],
    m=[o["m"] for o in out],
    w=w,
    xx=xx,
    res=z["res"],
    C=C,
    ids=z["ids"],
    h=np.linspace(h0, h1, 5),
)
