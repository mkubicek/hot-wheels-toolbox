# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "scipy>=1.14"]
# ///
"""Angles of wheels and axles of both cars in every calibrated picture from below.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/car/wheel_angles_by_frame.py

Input   underside_crops.py with its files
Output  work/car/toe.pkl and a table
Time    about 30 seconds

A plus angle of a wheel means that its front end points to the left of the car.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from car.underside_crops import FOLDER, PICTURE, crops


def to_lab(im):
    return cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


# place of the axle, outer and inner face, height and radius of each wheel, in plate units
WHEELS = dict(
    FL=(46.35, -15.9, -10.3, 3.37, 6.6),
    FR=(46.35, 15.9, 10.3, 3.37, 6.6),
    RL=(0.0, -16.25, -10.6, 2.26, 6.6),
    RR=(0.0, 16.25, 10.6, 2.26, 6.6),
)


def fit_line(u, v, it=8, thr=0.25):
    w = np.isfinite(v)
    for _ in range(it):
        if w.sum() < 8:
            return np.nan, np.nan, 0, np.nan
        b = np.polyfit(u[w], v[w], 1)
        r = v - np.polyval(b, u)
        w2 = np.isfinite(v) & (np.abs(r) < max(thr, 2.5 * 1.4826 * np.nanmedian(np.abs(r[w]))))
        if (w2 == w).all():
            break
        w = w2
    return b[0], b[1], w.sum() / len(u), np.std(r[w])


def strongest_step(P, axis_vals, lo, hi):  # P [n, m, 3]: per line the place of the strongest colour step inside lo..hi
    g = np.linalg.norm(np.gradient(gaussian_filter(P, (1.5, 2.0, 0)), axis=1), axis=2)
    m = (axis_vals >= lo) & (axis_vals <= hi)
    q = g[:, m]
    k = q.argmax(1)
    a = axis_vals[m]
    out = a[k].astype(float)
    med = np.median(q.max(1))
    out[q.max(1) < 0.35 * med] = np.nan
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    ANGLES = {}
    for q in (0, 1):
        for w, (xc, zo, zi, y0, R0) in WHEELS.items():
            x, zz, o = crops(q, (xc - 9, xc + 9), (min(zo, zi) - 3, max(zo, zi) + 3), y0)
            r = []
            for j, im in o.items():
                L = to_lab(im)
                s = np.sign(zo)
                mid = np.abs(x - xc) < 4.2
                face = strongest_step(L[mid], zz, zo - 1.3, zo + 1.3)
                a = fit_line(x[mid], face)  # outer side face: z as a function of x
                zi_ = (np.abs(zz) > 11.6) & (np.abs(zz) < 14.6)
                Lt = L[:, zi_].transpose(1, 0, 2)
                fe = strongest_step(Lt, x, xc + R0 - 1.3, xc + R0 + 1.0)
                be = strongest_step(Lt, x, xc - R0 - 1.0, xc - R0 + 1.3)
                f = fit_line(zz[zi_], fe)
                b = fit_line(zz[zi_], be)  # front and rear end of the tread: x as a function of z
                r.append(
                    (
                        PICTURE[j],
                        np.degrees(np.arctan(a[0])),
                        a[2],
                        np.degrees(np.arctan(f[0])),
                        f[2],
                        np.degrees(np.arctan(b[0])),
                        b[2],
                        a[1] + a[0] * xc,
                        f[1] + f[0] * 13 * s,
                        b[1] + b[0] * 13 * s,
                    )
                )
            ANGLES[q, w] = np.array(r, float)
    import pickle

    pickle.dump(ANGLES, open(FOLDER + "toe.pkl", "wb"))

    def median_and_scatter(v, ok):
        v = v[ok & np.isfinite(v)]
        m = np.median(v) if len(v) else np.nan
        s = 1.4826 * np.median(np.abs(v - m)) if len(v) else np.nan
        return m, s, len(v)

    for w in WHEELS:
        for q in (0, 1):
            r = ANGLES[q, w]
            f = median_and_scatter(r[:, 1], r[:, 2] > 0.5)
            a = median_and_scatter(r[:, 3], r[:, 4] > 0.5)
            b = median_and_scatter(r[:, 5], r[:, 6] > 0.5)
            print(
                "%s C%d  side face dz/dx %.2f deg (scatter %.2f, n %d) | front tread edge dx/dz %.2f (%.2f, n %d) | "
                "rear tread edge dx/dz %.2f (%.2f, n %d) | outer face z %.2f, tread ends x %.2f %.2f -> centre %.2f, "
                "apparent radius %.2f"
                % (
                    w,
                    q + 1,
                    *f,
                    *a,
                    *b,
                    np.nanmedian(r[:, 7]),
                    np.nanmedian(r[:, 8]),
                    np.nanmedian(r[:, 9]),
                    (np.nanmedian(r[:, 8]) + np.nanmedian(r[:, 9])) / 2,
                    (np.nanmedian(r[:, 8]) - np.nanmedian(r[:, 9])) / 2,
                )
            )
