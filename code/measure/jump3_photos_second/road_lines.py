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
"""The same for more lines: slot 3, and the creases and wall tops along the ramp and the road.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/road_lines.py A A.npz k_A.pkl
    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/road_lines.py B B.npz k_B.pkl

Input   the photos (private), work/jump3_photos_second/A.npz or B.npz, work/photos/A_guide.npz (what hides what)
Output  work/jump3_photos_second/k_A.pkl or k_B.pkl.
Time    about 1 minute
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


def line_list(tag):
    a = tag == "A"
    F = {}
    s = 0 if a else -1.6
    for nm, d1, d2, n1, n2, h1, h2 in (
        ("S3a", 154.2, 151.9, -11.4, 0.7, 233.3, 232.2),
        ("S3b", 160.7, 158.6, -11.4, 0.7, 233.3, 232.2),
    ):
        F[nm] = (((d1, h1 + s, n1), (d2, h2 + s, n2)), "top", (0, 1))
    # lines along the road, in pieces between places d; the rough places were read by eye in the photos or are rounded
    # numbers of the first measurement
    rr = (
        ((60, 234.7, 26.7), (78, 234.0, 24.4), (96, 233.3, 22.1), (114, 232.5, 20.1))
        if a
        else ((60, 234.0, 28.4), (78, 232.8, 25.9), (96, 231.5, 23.4), (114, 230.6, 21.0))
    )
    rl = (
        ((60, 234.8, -34.2), (78, 234.9, -33.8), (96, 234.9, -32.6), (114, 234.7, -31.1))
        if a
        else ((60, 235.5, -33.3), (78, 234.7, -32.9), (96, 234.0, -31.7), (114, 233.6, -30.1))
    )
    wr = (
        ((62, 248.1, 34.4), (78, 246.7, 32.6), (96, 245.1, 30.6), (114, 243.7, 28.2))
        if a
        else ((62, 247.2, 36.3), (78, 245.5, 34.2), (96, 243.6, 31.7), (114, 242.2, 29.2))
    )
    wl = (
        ((62, 254.6, -32.9), (78, 254.9, -31.2), (96, 255.2, -29.0), (114, 255.3, -26.4))
        if a
        else ((62, 254.3, -31.1), (78, 254.7, -29.2), (96, 254.9, -26.9), (114, 254.7, -24.5))
    )
    gr = (
        ((-80, 268.8, 19.6), (-55, 267.7, 16.9), (-30, 266.8, 15.3), (-5, 266.2, 14.1))
        if a
        else ((-80, 268.1, 21.6), (-55, 266.5, 19.0), (-30, 265.3, 17.4), (-6, 264.7, 16.3))
    )
    gl = (
        ((-80, 269.6, -16.0), (-55, 267.7, -17.4), (-30, 265.9, -18.7), (-6, 264.4, -19.2))
        if a
        else ((-80, 268.1, -13.8), (-55, 266.2, -15.3), (-30, 264.7, -16.5), (-7, 263.7, -17.0))
    )
    for nm, L in (("Cr", rr), ("Cl", rl), ("Wr", wr), ("Wl", wl), ("gr", gr), ("gl", gl)):
        for k in range(3):
            F[f"{nm}{k}"] = ((L[k], L[k + 1]), nm, (2, 1))
    return F


def can_be_seen(kind, c, m):
    v = c.C - m
    el = np.degrees(np.arcsin(v[1] / np.linalg.norm(v)))
    if kind == "top":
        return np.degrees(np.arctan2(v[1], v[0])) > 12
    if kind in ("Cr", "gr"):
        return el > 8 and np.degrees(np.arctan2(v[1], v[2])) > 25  # not hidden by the right wall
    if kind in ("Cl", "gl"):
        return el > 8 and np.degrees(np.arctan2(v[1], -v[2])) > 32
    return el > -5


if __name__ == "__main__":
    tag, ba, out, mo = sys.argv[1], FOLDER + sys.argv[2], FOLDER + sys.argv[3], 25
    t0 = time.time()
    CC = own_cameras(ba, tag, mo)
    F = line_list(tag)
    o = np.arange(-2.6, 2.6 + 1e-9, 0.05)
    rec = []
    for i, c in CC.items():
        im = None
        for nm, ((a, b), kind, ax) in F.items():
            a = np.array(a, float)
            b = np.array(b, float)
            m = (a + b) / 2
            if not can_be_seen(kind, c, m):
                continue
            v = c.C - m
            L = np.linalg.norm(b - a)
            ns = int(max(5, round(L / 2.0)))
            fr = (np.arange(ns) + 0.5) / ns
            nsub = 7
            sub = (np.arange(nsub) - (nsub - 1) / 2) / nsub / ns
            T = (fr[:, None] + sub).ravel()
            P = a + T[:, None] * (b - a)
            z = c.z(P)
            if z.min() < 60:
                continue
            u = c.px(P)
            r = c.f / z
            if u.min() < 14 or u[:, 0].max() > 3009 or u[:, 1].max() > 4017 or r.mean() < 2.9:
                continue
            fre = nothing_in_front(tag, c.C, P[nsub // 2 :: nsub] + np.array([0, 0.8, 0]), 6.0 if tag == "A" else 8.0)
            if fre.sum() < 3:
                continue
            du = (b - a) / L
            t = c.px(P + 0.5 * du) - c.px(P - 0.5 * du)
            ln = np.linalg.norm(t, axis=1)
            if (ln / r).mean() < 0.3:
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
            sg = max(1.0 / rm, 0.12) / 0.05
            g = gaussian_filter1d(pf, sg, axis=1, order=1) * sg
            G = np.sqrt((g**2).sum(2))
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
                    psi=np.degrees(np.arctan2(v[1], v[2])),
                    n=c.nobs,
                )
            )
    pickle.dump(dict(rec=rec, o=o, F=F), open(out, "wb"))
    print(tag, ba, len(CC), "photos", dict(Counter(q["f"] for q in rec)), f"{time.time() - t0:.0f}s")
