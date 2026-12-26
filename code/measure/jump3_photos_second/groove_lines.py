# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "embreex>=2.17",
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10",
#     "pillow>=10.4",
#     "scipy>=1.14",
#     "trimesh>=4.4",
# ]
# ///
"""The same for the arrows pressed into the floor of the ramp: thin dark lines.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/groove_lines.py A A.npz g_A.pkl
    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/groove_lines.py B B.npz g_B.pkl

Input   the photos (private), work/jump3_photos_second/A.npz or B.npz, work/photos/A_guide.npz (what hides what)
Output  work/jump3_photos_second/g_A.pkl or g_B.pkl.
Time    about 10 seconds
"""

import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos_second.cameras import FOLDER, read_photo
from jump3_photos_second.edge_lines import nothing_in_front
from jump3_photos_second.moved_cameras import own_cameras


def groove_list(tag):
    if tag == "A":
        L = dict(
            c1a=((-49.2, 7.6), (-42.0, -0.6)),
            c1b=((-42.3, 7.2), (-35.0, -0.6)),
            c1c=((-49.7, -8.4), (-42.0, -1.2)),
            c1d=((-42.8, -8.6), (-35.2, -1.4)),
            c2a=((-27.9, 6.3), (-21.3, -1.0)),
            c2b=((-20.8, 6.0), (-14.4, -1.1)),
            c2c=((-28.0, -8.9), (-21.3, -2.0)),
        )
    else:
        L = dict(
            c1a=((-50.4, 9.6), (-43.1, 1.6)),
            c1b=((-43.4, 9.4), (-36.0, 1.4)),
            c2a=((-29.2, 8.6), (-22.2, 1.0)),
            c2b=((-22.0, 8.4), (-15.1, 1.0)),
        )
    h = (
        (
            lambda d, n: float(
                265.35 + 0.0655 * n + (-2.5 - d) * (0.043 + 0.0002 * (-2.5 - d)) - (-2.5 - d) * n * 0.00118
            )
        )
        if tag == "A"
        else (
            lambda d, n: float(
                264.25 + 0.036 * n + (-3.7 - d) * (0.046 + 0.00005 * (-3.7 - d)) - (-3.7 - d) * n * 0.0009
            )
        )
    )
    return {k: (((a[0], h(*a), a[1]), (b[0], h(*b), b[1])), "groove", (0, 1)) for k, (a, b) in L.items()}


if __name__ == "__main__":
    tag, ba, out, mo = sys.argv[1], FOLDER + sys.argv[2], FOLDER + sys.argv[3], 25
    t0 = time.time()
    CC = own_cameras(ba, tag, mo)
    F = groove_list(tag)
    o = np.arange(-2.6, 2.6 + 1e-9, 0.05)
    rec = []
    for i, c in CC.items():
        im = None
        for nm, ((a, b), kind, ax) in F.items():
            a = np.array(a, float)
            b = np.array(b, float)
            m = (a + b) / 2
            v = c.C - m
            el = np.degrees(np.arcsin(v[1] / np.linalg.norm(v)))
            if el < 14:
                continue
            L = np.linalg.norm(b - a)
            ns = 5
            fr = (np.arange(ns) + 0.5) / ns
            nsub = 15
            sub = (np.arange(nsub) - (nsub - 1) / 2) / nsub / ns
            T = (fr[:, None] + sub).ravel()
            P = a + T[:, None] * (b - a)
            z = c.z(P)
            if z.min() < 60:
                continue
            u = c.px(P)
            r = c.f / z
            if u.min() < 14 or u[:, 0].max() > 3009 or u[:, 1].max() > 4017 or r.mean() < 3.3:
                continue
            fre = nothing_in_front(tag, c.C, P[nsub // 2 :: nsub] + np.array([0, 0.8, 0]), 6.0 if tag == "A" else 8.0)
            if fre.sum() < 3:
                continue
            du = (b - a) / L
            t = c.px(P + 0.5 * du) - c.px(P - 0.5 * du)
            ln = np.linalg.norm(t, axis=1)
            if (ln / r).mean() < 0.4:
                continue
            t /= ln[:, None]
            nv = np.c_[-t[:, 1], t[:, 0]]
            J = np.stack([((c.px(P + 0.5 * e) - c.px(P - 0.5 * e)) * nv).sum(1) for e in np.eye(3)], 1) / r[:, None]
            if im is None:
                im = read_photo(c)
            q = u[:, None] + nv[:, None] * (o[None, :, None] * r[:, None, None])
            pf = (
                cv2.remap(im, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_CUBIC)
                .astype(np.float32)
                .reshape(ns, nsub, len(o), 3)
                .mean(1)
            )
            J = J.reshape(ns, nsub, 3).mean(1)
            rm = float(r.mean())
            sg = max(0.9 / rm, 0.18) / 0.05
            l = pf @ np.array([0.35, 0.6, 0.05], np.float32)
            l = gaussian_filter1d(l, 0.7, axis=0)
            G = np.maximum(gaussian_filter1d(l, sg, axis=1, order=2) * sg**2 * 4, 0)
            rec.append(
                dict(
                    id=i,
                    f=nm,
                    fr=fr,
                    P=P[nsub // 2 :: nsub],
                    J=J,
                    g=G,
                    pf=pf[:, ::4].astype(np.uint8),
                    free=fre,
                    r=rm,
                    phi=np.degrees(np.arctan2(v[1], v[0])),
                    n=c.nobs,
                )
            )
    pickle.dump(dict(rec=rec, o=o, F=F), open(out, "wb"))
    print(tag, ba, len(CC), "photos", dict(Counter(q["f"] for q in rec)), f"{time.time() - t0:.0f}s")
