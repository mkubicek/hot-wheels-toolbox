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
"""Measures one road joint in all photos: how the slot edges move with the viewing direction.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/joint_heights.py "<joint>" <A or B>

Joints: "1st blue", "2nd blue", "3rd blue", "to green". Run A before B: A makes the reference picture.
Set CAL_A=photos/cal_A.json and CAL_B=photos/cal_B.json to use the calibrated cameras. For the check with half of the
photos: CAL_A=photos/cal_A1.json and SFX=1.

Input   work/photos/joints.json, gray/, the photo list and the cameras
Output  work/photos/gap_<joint>_<track>.npz: flattened, aligned pictures and viewing directions, for joint_steps.py
Time    10 seconds to 2 minutes per joint

How: each photo is flattened onto a plane. If the plane has the wrong height, a detail shifts between photos in
proportion to the slant of the view. The plane is moved until this shift is gone.
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from trimesh.ray.ray_pyembree import RayMeshIntersector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

import photos.joint_views as stack
from photos.joint_views import flat, frame, photos
from photos.photo_tools import mesh

name, tag = sys.argv[1:3]
key = name.replace(" ", "_")
K = 10.0
A0, A1 = -25.0, 16.0
B0 = 20.0
J = json.load(open("photos/joints.json"))[name]
R = RayMeshIntersector(mesh(tag))
stack.K = K
without_shading = lambda g, m=6.0: g - cv2.GaussianBlur(g, (0, 0), m * K)


def plane(tagf):
    o, t, s, cf = frame(J, tagf)
    return o, t, s, cf[0]


o, t, s, c = plane(tag)


def basis(c):
    n = np.array([0, 1.0, 0]) - c[1] * t - c[2] * s
    n /= np.linalg.norm(n)
    tt = t + np.array([0, c[1], 0])
    tt /= np.linalg.norm(tt)
    return n, tt, np.cross(n, tt)


def flat_pictures(photos_used, O, n, tt, ss):
    a = (np.arange(int((A1 - A0) * K)) + 0.5) / K + A0
    b = (np.arange(int(2 * B0 * K)) + 0.5) / K - B0
    AA, BB = np.meshgrid(a, b, indexing="ij")
    X = O + AA[..., None] * tt + BB[..., None] * ss
    im = np.array([flat(p, X) for p in photos_used])
    d = np.array([p["C"] - O for p in photos_used])
    return a, b, im, (d @ tt) / (d @ n), (d @ ss) / (d @ n)


def shift_to(ref, g, search):
    """how far picture g lies off the reference (mm along, mm across), only from the piece before the joint"""
    k = slice(0, int((-A0 + 1.0) * K))
    u, v = ref[k], g[k]
    weight = np.outer(np.hanning(u.shape[0]) ** 0.3, np.hanning(u.shape[1]) ** 0.5)
    f = np.fft.rfft2(u * weight, (1024, 1024))
    h = np.fft.rfft2(v * weight, (1024, 1024))
    x = np.fft.irfft2(f.conj() * h / (np.abs(f * h) ** 0.5 + 1e-3))
    m = int(search * K)
    x = np.roll(x, (m, m), (0, 1))[: 2 * m + 1, : 2 * m + 1]
    i, j = np.unravel_index(x.argmax(), x.shape)
    sub = lambda y, q: (
        0.0 if q <= 0 or q >= 2 * m else 0.5 * (y[q - 1] - y[q + 1]) / (y[q - 1] - 2 * y[q] + y[q + 1] + 1e-9)
    )
    return (i - m + sub(x[:, j], i)) / K, (j - m + sub(x[i], j)) / K, x.max() / x.std()


n, tt, ss = basis(c)
O = o + np.array([0, c[0], 0])
photos_used = photos(tag, O, R, tt, ss, minres=2.4)
weight = np.array([min(p["res"], 8) * min(1, p["sharp"] / 0.15) for p in photos_used])
SF = os.environ.get("SFX", "")
ref = np.load(f"photos/ref_{key}.npy") if (tag != "A" or SF) and os.path.exists(f"photos/ref_{key}.npy") else None
search = 5.0 if tag != "A" else 2.0
for it in range(8):
    a, b, im, tau, tas = flat_pictures(photos_used, O, n, tt, ss)
    sharp = np.array([without_shading(cv2.GaussianBlur(g, (0, 0), 1.0)) for g in im])
    sharp /= np.maximum(sharp.std((1, 2), keepdims=True), 1e-6)
    r = ref if ref is not None else np.median(sharp, 0)
    shifts = np.array([shift_to(r, h, search) for h in sharp])
    ok = shifts[:, 2] > np.percentile(shifts[:, 2], 10)
    X = np.c_[np.ones(len(photos_used)), tau]
    Z = np.c_[np.ones(len(photos_used)), tas]
    W = weight * ok
    for _ in range(20):  # shift = offset - height error * viewing direction (along and across together)
        M = np.r_[np.c_[np.ones(len(photos_used)), 0 * tau, -tau], np.c_[0 * tau, np.ones(len(photos_used)), -tas]]
        y = np.r_[shifts[:, 0], shifts[:, 1]]
        q = np.r_[W, W]
        x = np.linalg.lstsq(M * q[:, None], y * q, rcond=None)[0]
        e = y - M @ x
        e = np.hypot(e[: len(photos_used)], e[len(photos_used) :])
        sg = max(np.median(e), 0.03)
        W = weight * ok / (1 + (e / (2 * sg)) ** 2)
    print(
        f"{tag} {name} round {it}: {len(photos_used)} photos, plane moved by {x[2]:+.2f} mm up, {x[0]:+.2f} along, "
        f"{x[1]:+.2f} across; photos scatter {sg:.2f} mm"
    )
    O = O + x[2] * n + x[0] * tt + x[1] * ss
    search = max(search * 0.7, 1.5)
    if abs(x[2]) < 0.012 and abs(x[0]) < 0.03 and it > 1:
        break
a, b, im, tau, tas = flat_pictures(photos_used, O, n, tt, ss)
sharp = np.array([without_shading(cv2.GaussianBlur(g, (0, 0), 1.0)) for g in im])
sharp /= np.maximum(sharp.std((1, 2), keepdims=True), 1e-6)
r = ref if ref is not None else np.median(sharp, 0)
shifts = np.array([shift_to(r, h, 1.5) for h in sharp])
al = []
for g, q in zip(im, shifts):
    al.append(
        cv2.warpAffine(
            g,
            np.float32([[1, 0, q[1] * K], [0, 1, q[0] * K]]),
            g.shape[::-1],
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        )
    )
al = np.array(al)
if tag == "A" and not SF:
    np.save(
        f"photos/ref_{key}.npy",
        np.median(np.array([without_shading(cv2.GaussianBlur(g, (0, 0), 1.0)) / max(g.std(), 1) for g in al]), 0),
    )
sfx = os.environ.get("SFX", "")
np.savez(
    f"photos/gap_{key}_{tag}{sfx}.npz",
    C=np.array([[(p["C"] - O) @ tt, (p["C"] - O) @ ss, (p["C"] - O) @ n] for p in photos_used]),
    im=im,
    al=al.astype(np.float32),
    S=shifts,
    tau=tau,
    tas=tas,
    w=weight,
    ids=np.array([p["id"] for p in photos_used]),
    res=np.array([p["res"] for p in photos_used]),
    a=a,
    b=b,
    O=O,
    t=tt,
    s=ss,
    n=n,
)
