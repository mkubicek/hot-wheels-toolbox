# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10"]
# ///
"""Place of the car in every real picture: the outline of the 3D car is laid over the change of the picture.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/place_in_pictures.py 0 1

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz, masks_before.npz, masks_after.npz,
        Tbend.npz, Tlap.npz. The two numbers: this worker, number of workers (0 1 = do all runs). More numbers: only
        these runs.
Output  work/wax/f3/<run>.npz: k = number of the real picture, s = place in mm, q = quality. Takes about 1 minute.

First version, with one camera before and another one after the wax. Only speed_in_the_air.py still uses its result.
place_one_camera.py is the better version.
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder, private_file

go_to_work_folder()

from wax.clip_reader import RUN_SECONDS

cv2.setNumThreads(1)

W, H = 1080, 1560
ck = np.load("wax/clock.npz")
real, clk = ck["real"], ck["clk"]


def load_outlines(w):
    z = np.load(f"wax/masks_{w}.npz")
    return dict(g=z["g"], box=z["box"], off=z["off"], M=z["M"], n=z["n"])


def read_pictures(a, N, step=1):
    vf = f"crop={W}:{H}:0:0" if step == 1 else f"select='not(mod(n\\,{step}))',crop={W}:{H}:0:0"
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{(a - 0.5) / 30:.5f}",
            "-i",
            private_file("wax_clip"),
            "-frames:v",
            str(N // step),
            "-fps_mode",
            "passthrough",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        stdout=subprocess.PIPE,
        bufsize=W * H * 3 * 2,
    )
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)


def score(D, K, js):
    r = np.full(len(js), -1e9)
    for q, j in enumerate(js):
        if K["n"][j] < 40:
            continue
        x0, y0, x1, y1 = K["box"][j]
        m = K["M"][K["off"][j] : K["off"][j + 1]]
        r[q] = (2 * D[y0:y1, x0:x1].ravel()[m] - 1).sum()
    return r


if __name__ == "__main__":
    w, n = int(sys.argv[1]), int(sys.argv[2])
    todo = [int(q) for q in sys.argv[3:]] or list(range(w, 34, n))
    KK = {}
    for j in todo:
        nm = "before" if j < 11 else "after"
        K = KK.setdefault(nm, load_outlines(nm))
        g = K["g"]
        a = max(1, int((RUN_SECONDS[j] - 0.5) * 30))
        N = min(int(5.6 * 30), 27080 - a)
        v = np.stack([q[::1] for q in read_pictures(a, N, 11)][:15])
        bg = np.median(v, 0).astype(np.uint8)
        Tb = np.load("wax/Tbend.npz")
        sb, tb = Tb["g"], Tb["T20"][j]
        ok = np.isfinite(tb)
        Tl = np.load("wax/Tlap.npz")
        tl = Tl["T"][j]
        gl = Tl["g"]
        mL = (gl <= 400) & np.isfinite(tl)
        cf = np.polyfit(tl[mL], gl[mL], 1)
        mR = (gl >= 3330) & (gl < 4150) & np.isfinite(tl)
        out = []
        for i, fr in enumerate(read_pictures(a, N)):
            if not real[a + i]:
                continue
            k = clk[a + i]
            guess = None
            e = cf[0] * k + cf[1]
            if -60 < e < 620:
                guess = (np.clip(e, 0, 560), 100)
            elif k < tb[ok][0] + 1 and k > tb[ok][0] - 9:
                guess = (1500 + (k - tb[ok][0]) * 28, 110)
            elif tb[ok][0] <= k <= tb[ok][-1] + 18:
                o = np.argsort(tb[ok])
                guess = (np.interp(k, tb[ok][o], sb[ok][o]) + max(0, k - tb[ok][-1]) * 7, 75)
            elif mR.sum() > 20 and tl[mR].min() - 12 <= k <= tl[mR].max():
                guess = (np.interp(k, tl[mR], gl[mR]), 70)
            if guess is None:
                continue
            js = np.where(np.abs(g - guess[0]) <= guess[1])[0]
            if len(js) < 5:
                continue
            bx = K["box"][js]
            x0, y0, x1, y1 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
            D = np.zeros((H, W), np.float32)
            q = cv2.absdiff(fr[y0:y1, x0:x1], bg[y0:y1, x0:x1]).max(2).astype(np.float32)
            q = cv2.GaussianBlur(q, (0, 0), 1.0)
            # a change this big counts as half car, half background
            lv = max(16.0 if guess[0] < 2060 or guess[0] > 2300 else 7.0, min(60.0, np.percentile(q, 97) * 0.55))
            D[y0:y1, x0:x1] = np.minimum(q / (2 * lv), 1.0)
            r = score(D, K, js)
            b = int(r.argmax())
            if b in (0, len(js) - 1) or r[b] < 18:
                continue
            if not (abs(g[js[b - 1]] - g[js[b + 1]]) < 7 and r[b - 1] > -1e8 and r[b + 1] > -1e8):
                continue
            den = r[b - 1] - 2 * r[b] + r[b + 1]
            # finer than the 3 mm grid: top of a parabola through three values
            x = g[js[b]] + 3 * 0.5 * (r[b - 1] - r[b + 1]) / den if den < 0 else g[js[b]]
            out.append((k, x, r[b] / K["n"][js[b]], lv))
        o = np.array(out)
        np.savez(f"wax/f3/{j:02d}.npz", k=o[:, 0], s=o[:, 1], q=o[:, 2], lv=o[:, 3])
        print(j, len(o), "quality %.2f" % np.median(o[:, 2]), flush=True)
