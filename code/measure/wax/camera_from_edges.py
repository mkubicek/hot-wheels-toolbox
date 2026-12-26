# /// script
# requires-python = ">=3.12"
# dependencies = ["embreex>=2.17", "numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Place, direction and focal length of the camera of the wax clip, from the coloured edges of the 3D model.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/camera_from_edges.py

Input   work/wax/still_before.png and still_after.png, models/jfd12_track_and_car.glb
Output  work/wax/cam_before.json and cam_after.json. Half of the 2400 edge points fit within 1.3 pixels. About 1 minute.

The model is drawn as the camera would see it. At every edge of the drawing the picture is searched along the normal for
the same change of colour. Then the camera is moved so that these places fit, six rounds with a smaller and smaller
search range.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
from trimesh.ray.ray_pyembree import RayMeshIntersector as RI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.model_and_route import track_triangles

# colours of the plastic in the clip (red, green, blue), read from the picture
COLOURS = dict(
    orange=(245, 130, 45),
    lightblue=(140, 190, 235),
    blue=(140, 190, 235),
    green=(190, 230, 50),
    navy=(42, 60, 165),
    dark=(30, 32, 70),
)
BACKGROUND = (88, 60, 45)
CORNERS, names = track_triangles()
TRIANGLE_COLOURS = np.array([COLOURS.get(n, (120, 120, 120)) for n in names], np.float32)
RAYS = RI(trimesh.Trimesh(CORNERS, np.arange(len(CORNERS)).reshape(-1, 3), process=False))
# First guess of the camera, from 7 points and 26 places of the road that were read from the picture by eye:
# rotation vector, shift in mm, focal length in pixels, lens curvature.
START = dict(p=[-2.0197853, -0.5769709, 1.5162396, -7.1200672, 69.5307910, 1221.1247470], f=1765.0, k=0.0)


def to_pixels(p, f, k, P):
    Y = P @ Ro.from_rotvec(p[:3]).as_matrix().T + p[3:6]
    a = Y[:, :2] / Y[:, 2:]
    r2 = (a**2).sum(1)
    return a * (1 + k * r2)[:, None] * f + [540, 960]


def draw_model(p, f, k, h=2):
    W, H = 1080 // h, 1920 // h
    xs, ys = np.meshgrid((np.arange(W) + 0.5) * h, (np.arange(H) + 0.5) * h)
    a = np.stack([(xs - 540) / f, (ys - 960) / f], -1).reshape(-1, 2)
    r = (a**2).sum(1)
    # take the curvature of the lens out
    for _ in range(3):
        b = a / (1 + k * ((a / (1 + k * r)[:, None]) ** 2).sum(1))[:, None]
        r = (b**2).sum(1)
    R = Ro.from_rotvec(p[:3]).as_matrix()
    C = -R.T @ p[3:6]
    d = np.c_[b, np.ones(len(b))] @ R
    d /= np.linalg.norm(d, axis=1)[:, None]
    tri = RAYS.intersects_first(np.tile(C, (len(d), 1)), d)
    hit = tri >= 0
    T = CORNERS.reshape(-1, 3, 3)[tri[hit]]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    t = ((T[:, 0] - C) * N).sum(1) / ((d[hit] * N).sum(1) + 1e-12)
    Z = np.full(len(d), 9999.0)
    Z[hit] = t
    I = np.tile(np.float32(BACKGROUND), (len(d), 1))
    n = N / np.linalg.norm(N, axis=1)[:, None]
    I[hit] = TRIANGLE_COLOURS[tri[hit]] * (0.72 + 0.28 * np.abs(n[:, 1:2]))
    return I.reshape(H, W, 3), Z.reshape(H, W), C, d.reshape(H, W, 3)


def fit_camera(img, p, f, k, rounds=((22, 9), (14, 6), (9, 4), (6, 3), (5, 2.5), (5, 2.5)), mask=None, log=True):
    G = cv2.GaussianBlur(img[:, :, ::-1].astype(np.float32), (0, 0), 1.2)
    for rnd, (rad, sg) in enumerate(rounds):
        h = 2
        I, Z, C, d = draw_model(p, f, k, h)
        B = cv2.GaussianBlur(I, (0, 0), 1.0)
        gx = cv2.Sobel(B, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(B, cv2.CV_32F, 0, 1, ksize=3)
        m = gx**2 + gy**2
        c = m.argmax(2)
        yy, xx = np.indices(c.shape)
        mg = np.sqrt(m[yy, xx, c])
        E = (mg > 110) & (mg >= cv2.dilate(mg, np.ones((3, 3), np.uint8)) * 0.999)
        E[:4] = E[-4:] = 0
        E[:, :4] = E[:, -4:] = 0
        y, x = np.where(E)
        nx, ny = gx[y, x, c[y, x]], gy[y, x, c[y, x]]
        L = np.hypot(nx, ny)
        nx, ny = nx / L, ny / L
        # 3D point: the nearer of the two sides
        z = np.stack(
            [
                Z[
                    np.clip(np.round(y + s * ny).astype(int), 0, Z.shape[0] - 1),
                    np.clip(np.round(x + s * nx).astype(int), 0, Z.shape[1] - 1),
                ]
                for s in (-1.5, -0.7, 0, 0.7, 1.5)
            ]
        )
        zi = z.min(0)
        ok = zi < 5000
        y, x, nx, ny, zi = [q[ok] for q in (y, x, nx, ny, zi)]
        P = C + d[y, x] * zi[:, None]
        px, py = (x + 0.5) * h, (y + 0.5) * h
        dS = np.stack(
            [
                map_coordinates(B[:, :, q], [y + 2 * ny, x + 2 * nx], order=1, mode="nearest")
                - map_coordinates(B[:, :, q], [y - 2 * ny, x - 2 * nx], order=1, mode="nearest")
                for q in range(3)
            ],
            1,
        )
        dS /= np.linalg.norm(dS, axis=1)[:, None] + 1e-6
        t = np.arange(-rad, rad + 0.01, 0.5)
        a = np.zeros((len(px), len(t)), np.float32)
        for q in range(3):
            a += dS[:, q : q + 1] * (
                map_coordinates(
                    G[:, :, q],
                    [py[:, None] + ny[:, None] * (t + 1.5) - 0.5, px[:, None] + nx[:, None] * (t + 1.5) - 0.5],
                    order=1,
                    mode="nearest",
                )
                - map_coordinates(
                    G[:, :, q],
                    [py[:, None] + ny[:, None] * (t - 1.5) - 0.5, px[:, None] + nx[:, None] * (t - 1.5) - 0.5],
                    order=1,
                    mode="nearest",
                )
            )
        w = a * np.exp(-((t / (rad * 0.8)) ** 2) / 2)
        j = w.argmax(1)
        j = np.clip(j, 1, len(t) - 2)
        r = np.arange(len(j))
        pk = a[r, j]
        den = a[r, j - 1] - 2 * a[r, j] + a[r, j + 1]
        off = t[j] + np.where(
            np.abs(den) > 1e-3, 0.25 * (a[r, j - 1] - a[r, j + 1]) / np.where(np.abs(den) > 1e-3, den, 1), 0
        )
        ok = (pk > 28) & (np.abs(off) < rad - 0.6)
        if mask is not None:
            ok &= mask(P)
        P, off, nn, uv0 = P[ok], off[ok], np.c_[nx, ny][ok], np.c_[px, py][ok]
        base = to_pixels(p, f, k, P)
        tgt = (base * nn).sum(1) + off + ((uv0 - base) * nn).sum(1)
        fr = rnd >= 1
        F = lambda v: np.r_[
            (to_pixels(v[:6], v[6] * 1000 if fr else f, v[7] if fr else k, P) * nn).sum(1) - tgt,
            20 * (v[7] if fr else 0),
        ]
        s = least_squares(
            F, np.r_[p, f / 1000, k], loss="cauchy", f_scale=sg / 3, x_scale=[0.01] * 3 + [10] * 3 + [0.03, 0.02]
        )
        p = s.x[:6]
        f, k = (s.x[6] * 1000, s.x[7]) if fr else (f, k)
        e = np.abs(F(np.r_[p, f / 1000, k])[:-1])
        if log:
            print(
                rnd,
                "edge points",
                len(P),
                "median misfit %.2f px, within 1 px %.0f %%, within 2 px %.0f %%"
                % (np.median(e), 100 * (e < 1).mean(), 100 * (e < 2).mean()),
                "f %.0f k %.3f phone %s" % (f, k, (-Ro.from_rotvec(p[:3]).as_matrix().T @ p[3:6]).round(1).tolist()),
                flush=True,
            )
    return p, f, k, P, e


if __name__ == "__main__":
    c = START
    for w in ("before", "after"):
        print(w, "the wax")
        p, f, k, P, e = fit_camera(cv2.imread(f"wax/still_{w}.png"), np.array(c["p"]), c["f"], c["k"])
        c = dict(p=p.tolist(), f=f, k=k)
        json.dump(c, open(f"wax/cam_{w}.json", "w"))
