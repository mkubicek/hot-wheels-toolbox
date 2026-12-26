# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4"]
# ///
"""Finds the same point in pairs of photos.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/jump3_photos_second/match_points.py A 0 1     (the same for B)

Input   work/jump3_photos_second/ft/. The two numbers: this worker, number of workers (0 1 = do all pairs).
Output  work/jump3_photos_second/gm/<track>_<worker>.npz. Stops after 50 seconds. Start it again until it says "left 0".
Time    some minutes with 4 processes

The first cameras only say where a partner may lie: 12 pixels beside the line of sight, at a sane depth.
"""

import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from jump3_photos_second.cameras import FOLDER, first_cameras

tag, part, np_ = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
C = first_cameras(tag)
I = sorted(os.path.basename(f)[1:5] for f in glob.glob(FOLDER + f"ft/{tag}*.npz"))
MIDDLE = np.array([27, 250, 0.0])
VIEW = {i: (C[i].C - MIDDLE) / np.linalg.norm(C[i].C - MIDDLE) for i in I}
DISTANCE = {i: np.linalg.norm(C[i].C - MIDDLE) for i in I}
pairs = set()
for a, i in enumerate(I):
    s = []
    for j in I:
        if i == j:
            continue
        an = np.degrees(np.arccos(np.clip(VIEW[i] @ VIEW[j], -1, 1)))
        s.append((an + 20 * abs(np.log(DISTANCE[i] / DISTANCE[j])), an, j))
    s.sort()
    near = [x[2] for x in s[:7]]
    mid = [x[2] for x in s if 15 < x[1] < 40][:7]
    for j in near + mid:
        pairs.add(tuple(sorted((i, j))))
pairs = sorted(pairs)
mine = pairs[part::np_]
os.makedirs(FOLDER + "gm", exist_ok=True)
out = FOLDER + f"gm/{tag}_{part}.npz"
done = dict(np.load(out)) if os.path.exists(out) else {}
t0 = time.time()
cache = {}


def load_points(i):
    if i not in cache:
        if len(cache) > 16:
            cache.pop(next(iter(cache)))
        z = np.load(FOLDER + f"ft/{tag}{i}.npz")
        p = z["p"]
        k = np.arange(len(p))
        r = C[i].ray(p)
        c = C[i].C
        # keep features whose ray passes the box around the toy part
        t = ((np.array([40, 190, 0.0]) - c) * r).sum(1)
        q = c + r * t[:, None]
        k = k[np.linalg.norm(q - np.array([40, 190, 0.0]), axis=1) < 230]
        if len(k) > 5500:
            k = k[np.linspace(0, len(k) - 1, 5500).astype(int)]
        d = z["d"][k].astype(np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cache[i] = (k, p[k], d, r[k])
    return cache[i]


for i, j in mine:
    key = f"{i}_{j}"
    if key in done:
        continue
    if time.time() - t0 > 50:
        break
    ki, p, d, r = load_points(i)
    kj, q, e, _ = load_points(j)
    ci, cj = C[i], C[j]
    if len(p) < 30 or len(q) < 30:
        done[key] = np.zeros((0, 2), np.int32)
        continue
    # segment of each ray inside the working distance, seen in photo j (straight line up to lens bending)
    tm = ((MIDDLE - ci.C) * r).sum(1)
    A = cj.px(ci.C + r * np.maximum(tm - 190, 40)[:, None])
    B = cj.px(ci.C + r * (tm + 260)[:, None])
    u = B - A
    Ls = np.linalg.norm(u, axis=1)
    u /= np.maximum(Ls, 1e-6)[:, None]
    nn = np.c_[-u[:, 1], u[:, 0]]
    qf = q.astype(np.float32)
    dist = np.abs((nn.astype(np.float32) @ qf.T) - (nn * A).sum(1).astype(np.float32)[:, None])
    al = (u.astype(np.float32) @ qf.T) - (u * A).sum(1).astype(np.float32)[:, None]
    s = d @ e.T
    s[(dist > 12) | (al < -15) | (al > Ls[:, None].astype(np.float32) + 15)] = -1
    b = s.argmax(1)
    n = np.arange(len(d))
    m1 = s[n, b].copy()
    cm = s.max(0)
    s[n, b] = -1
    # second best must be another place (more than 4 px away): cheap version, look at the next two
    b2 = s.argmax(1)
    m2 = s[n, b2].copy()
    same = np.linalg.norm(q[b2] - q[b], axis=1) < 4
    s[n, b2] = -1
    m3 = s.max(1)
    m2 = np.where(same, m3, m2)
    ok = (
        (m1 >= cm[b] - 1e-6)
        & (m1 > 0.75)
        & (np.sqrt(np.maximum(2 - 2 * m1, 0)) < 0.85 * np.sqrt(np.maximum(2 - 2 * np.maximum(m2, 0.3), 0)))
    )
    a = np.where(ok)[0]
    b = b[ok]
    done[key] = np.c_[ki[a], kj[b]].astype(np.int32)
np.savez(out, **done)
left = sum(f"{i}_{j}" not in done for i, j in mine)
n = [len(v) for v in done.values()]
print(tag, part, len(mine), "pairs, left", left, "matches", sum(n), "median", np.median(n))
