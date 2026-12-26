# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Place of the car in every real picture of the upper bend. FINAL version: one camera for all runs.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/place_one_camera.py 0 1

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz, masks_before.npz, masks_after.npz,
        Tbend.npz, still_before.png, still_after.png. The two numbers: this worker, number of workers.
Output  work/wax/f4/<run>_0.npz (camera from before the wax), <run>_1.npz (camera from after it). About 1 minute.

The phone moved by up to 2 pixels during the clip. If each part gets its own camera, this small shift changes the
friction by some percent and looks like an effect of the wax. So all runs get the same camera, and the shift of the
picture is measured for every run and taken out.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.clip_reader import RUN_SECONDS, pictures
from wax.place_in_pictures import load_outlines

cv2.setNumThreads(1)

ck = np.load("wax/clock.npz")
real, clk = ck["real"], ck["clk"]
X0, Y0, X1, Y1 = 400, 380, 1080, 820
W, H = X1 - X0, Y1 - Y0
EMPTY = [cv2.imread(n)[Y0:Y1, X0:X1] for n in ("wax/still_before.png", "wax/still_after.png")]
# the part with the upper bend, where the shift is measured
STILL_PART = (210, 40, 680, 340)


def grey(i):
    g = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)[STILL_PART[1] : STILL_PART[3], STILL_PART[0] : STILL_PART[2]].astype(
        np.float32
    )
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def picture_shift(ref, im):
    M = np.eye(2, 3, dtype=np.float32)
    cc, M = cv2.findTransformECC(
        grey(ref), grey(im), M, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    )
    return M[0, 2], M[1, 2], cc


def score(D, K, js):
    r = np.full(len(js), -1e9)
    for q, j in enumerate(js):
        x0, y0, x1, y1 = K["box"][j]
        if K["n"][j] < 40 or x0 < X0 or y0 < Y0 or x1 > X1 or y1 > Y1:
            continue
        m = K["M"][K["off"][j] : K["off"][j + 1]]
        r[q] = (2 * D[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0].ravel()[m] - 1).sum()
    return r


if __name__ == "__main__":
    w, n = int(sys.argv[1]), int(sys.argv[2])
    KK = [load_outlines("before"), load_outlines("after")]
    Tb = np.load("wax/Tbend.npz")
    for j in range(w, 34, n):
        a = int((RUN_SECONDS[j] + 0.7) * 30)
        v = pictures(a, 140, (X0, Y0, X1, Y1))
        bg = np.median(v[::6], 0).astype(np.uint8)
        sb, tb = Tb["g"], Tb["T20"][j]
        ok = np.isfinite(tb)
        sb, tb = sb[ok], tb[ok]
        o = np.argsort(tb)
        sh = [picture_shift(r, bg) for r in EMPTY]
        for c in (0, 1):
            K, g = KK[c], KK[c]["g"]
            A = np.float32([[1, 0, -sh[c][0]], [0, 1, -sh[c][1]]])
            out = []
            for i in range(len(v)):
                k = clk[a + i]
                if not real[a + i] or k < tb.min() - 3 or k > tb.max() + 14:
                    continue
                e = (np.interp(k, tb[o], sb[o]) + max(0, k - tb.max()) * 7 - max(0, tb.min() - k) * 28, 75)
                js = np.where(np.abs(g - e[0]) <= e[1])[0]
                js = js[(g[js] > 1450) & (g[js] < 2660)]
                q = cv2.absdiff(v[i], bg).max(2).astype(np.float32)
                q = cv2.warpAffine(q, A, (W, H), flags=cv2.INTER_LINEAR)
                q = cv2.GaussianBlur(q, (0, 0), 1.0)
                bx = K["box"][js]
                x0, y0, x1, y1 = (
                    max(0, bx[:, 0].min() - X0),
                    max(0, bx[:, 1].min() - Y0),
                    bx[:, 2].max() - X0,
                    bx[:, 3].max() - Y0,
                )
                lv = max(
                    16.0 if e[0] < 2060 or e[0] > 2300 else 7.0, min(60.0, np.percentile(q[y0:y1, x0:x1], 97) * 0.55)
                )
                r = score(np.minimum(q / (2 * lv), 1.0), K, js)
                b = int(r.argmax())
                if b in (0, len(js) - 1) or r[b] < 18 or r[b - 1] < -1e8 or r[b + 1] < -1e8:
                    continue
                den = r[b - 1] - 2 * r[b] + r[b + 1]
                out.append((k, g[js[b]] + (1.5 * (r[b - 1] - r[b + 1]) / den if den < 0 else 0), r[b] / K["n"][js[b]]))
            z = np.array(out)
            np.savez(f"wax/f4/{j:02d}_{c}.npz", k=z[:, 0], s=z[:, 1], q=z[:, 2], sh=np.array(sh[c]))
        print(j, "shift %.2f %.2f match %.4f" % sh[0], len(out), flush=True)
