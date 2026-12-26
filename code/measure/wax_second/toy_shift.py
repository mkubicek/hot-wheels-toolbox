# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""How far the toy moved in the picture during the wax test: shift, turn and stretch of its parts for every run.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/toy_shift.py

Input   work/wax_second/timer/still/
Output  work/wax_second/timer/shift.npz: six numbers, centre and rest error for each part and run. About 20 seconds.

After the wax the bend lies up to 2 pixels beside its old place in the picture. line_times.py takes this out.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax_second.run_pictures import FOLDER

X0, Y0 = 300, 40
stills = {r: cv2.imread(FOLDER + f"still/s{r:02d}.png") for r in range(34)}


def gray(x):
    return cv2.GaussianBlur(x.astype(np.float32) @ np.array([0.25, 0.45, 0.30], np.float32), (0, 0), 1.2)


# compared with the middle of runs 1 to 9
ref = np.median(np.stack([stills[r] for r in range(1, 10)]).astype(np.float32), axis=0)
G0 = gray(ref)
gy, gx = np.gradient(G0)
hsv = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_BGR2HSV)
blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 50) & (hsv[..., 2] > 60)
green = (hsv[..., 0] > 28) & (hsv[..., 0] < 45) & (hsv[..., 1] > 110) & (hsv[..., 2] > 100)


def box(m, x0, y0, x1, y1):
    k = np.zeros_like(m)
    k[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = m[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0]
    return k


wider = lambda m, n: cv2.dilate(m.astype(np.uint8), np.ones((n, n), np.uint8)).astype(bool)
# the coloured pixels of three parts of the toy
PART = dict(
    bend=wider(box(blue, 628, 446, 1075, 720) | box(green, 585, 585, 755, 700), 5),
    ramp=wider(box(green, 585, 585, 755, 700), 5),
    jump2=wider(box(green, 400, 560, 575, 690), 5),
)


def fit_shift(mask, Q, aff=True):
    ys, xs = np.nonzero(mask)
    H, W = G0.shape
    k = (xs > 8) & (xs < W - 9) & (ys > 8) & (ys < H - 9)
    xs, ys = xs[k], ys[k]
    cx, cy = xs.mean(), ys.mean()
    u = (xs - cx) / 200.0
    w = (ys - cy) / 200.0
    J = np.c_[gx[ys, xs], gy[ys, xs]]
    A = np.c_[J, J * u[:, None], J * w[:, None]] if aff else J
    p = np.zeros(A.shape[1])
    for it in range(12):
        dx = p[0] + (p[2] * u + p[4] * w if aff else 0)
        dy = p[1] + (p[3] * u + p[5] * w if aff else 0)
        q = (
            cv2.remap(
                Q,
                (xs + dx).astype(np.float32).reshape(1, -1) if len(xs) < 32000 else None,
                (ys + dy).astype(np.float32).reshape(1, -1),
                cv2.INTER_LINEAR,
            )[0]
            if len(xs) < 32000
            else bilinear(Q, xs + dx, ys + dy)
        )
        e = G0[ys, xs] - q
        s = np.median(np.abs(e)) * 1.4826 + 0.5
        wt = 1 / (1 + (e / (2.5 * s)) ** 2)
        d = np.linalg.solve((A * wt[:, None]).T @ A + 1e-2 * np.eye(A.shape[1]), (A * wt[:, None]).T @ e)
        p = p + d
        if np.abs(d).max() < 1e-3:
            break
    return p, cx + X0, cy + Y0, s


def bilinear(Q, x, y):
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    a = x - x0
    b = y - y0
    return (
        Q[y0, x0] * (1 - a) * (1 - b)
        + Q[y0, x0 + 1] * a * (1 - b)
        + Q[y0 + 1, x0] * (1 - a) * b
        + Q[y0 + 1, x0 + 1] * a * b
    )


def shift_at(P, x, y):
    p, cx, cy, s = P
    u = (x - cx) / 200.0
    w = (y - cy) / 200.0
    return np.array([p[0] + p[2] * u + p[4] * w, p[1] + p[3] * u + p[5] * w])


if __name__ == "__main__":
    F = {}
    for r in range(34):
        Q = gray(stills[r])
        for n, m in PART.items():
            F[n, r] = fit_shift(m, Q)
    pts = dict(
        bend=[(686, 509), (804, 485), (904, 485), (988, 514), (1020, 591), (901, 658), (822, 666), (713, 651)],
        ramp=[(713, 651), (666, 636), (607, 622)],
        jump2=[(514, 588)],
    )
    for n, pp in pts.items():
        print(n, "residual", round(float(np.median([F[n, r][3] for r in range(34)])), 1))
        for x, y in pp:
            v = np.array([shift_at(F[n, r], x, y) for r in range(34)])
            print(
                "   (%4d,%4d) before %s sd %s | 11-14 %s | later %s sd %s | last ten %s"
                % (
                    x,
                    y,
                    v[:11].mean(0).round(2),
                    v[:11].std(0).round(2),
                    v[11:15].mean(0).round(2),
                    v[15:33].mean(0).round(2),
                    v[15:33].std(0).round(2),
                    v[23:33].mean(0).round(2),
                )
            )
    np.savez(
        FOLDER + "shift.npz", **{f"{n}|{r}": np.r_[F[n, r][0], F[n, r][1], F[n, r][2]] for n in PART for r in range(34)}
    )
