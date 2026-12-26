# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Finds the repeated pictures of the wax clip and gives every picture the number of the real picture it shows.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax/picture_clock.py

Input   work/wax/picture_changes_0.npy, _1.npy, _2.npy
Output  work/wax/clock.npz: real = is this a new picture, clk = number of the real picture. Takes some seconds.
        The camera made 119.98 real pictures per second (not 120).

One picture in five is a repeat, now and then one in four. The best sequence of repeats is searched over the whole clip
(dynamic programming), so a single unclear picture cannot shift the clock.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


f = np.concatenate([np.load(f"wax/picture_changes_{k}.npy") for k in range(3)]).astype(float)
# Length of one part. The parts do not join exactly: the picture numbers at the two seams were checked and set right
# here.
m = 9027
change = np.r_[f[:m], f[m + 1 : 2 * m], np.median(f[2 * m - 40 : 2 * m]), f[2 * m + 1 :]]
n = len(change)
# F[i] = change from shown picture i to i+1 ; normalise by the local level

level = np.log(change + 0.004)
level = level - median_filter(level, 25)
cost = np.clip(level, -3, 1.5)
INF = 1e9
best_cost = np.full(n, INF)
prev = np.full(n, -1)
# distance between two repeats, and what it costs if it is not 5
GAP_COST = {5: 0.0, 4: 4.0, 6: 4.0, 3: 9.0, 7: 9.0}
best_cost[:7] = cost[:7]
for i in range(n):
    for g, p in GAP_COST.items():
        if i - g >= 0 and best_cost[i - g] + p + cost[i] < best_cost[i]:
            best_cost[i] = best_cost[i - g] + p + cost[i]
            prev[i] = i - g
e = n - 7 + int(best_cost[n - 7 :].argmin())
r = []
while e >= 0:
    r.append(e)
    e = prev[e]
r = np.array(r[::-1])
g = np.diff(r)
print("repeats", len(r), "gaps", {int(k): int((g == k).sum()) for k in np.unique(g)}, "at", r[1:][g != 5].tolist()[:40])
real = np.ones(n + 1, bool)
real[r + 1] = False
clk = np.cumsum(real) - 1
print(
    "real pictures",
    clk[-1] + 1,
    "of",
    n + 1,
    "-> %.3f pictures per real second if the clip is slowed 5 times" % ((clk[-1]) / (n / 30 / 5)),
)
m = np.median(np.exp(level[r]))
q = np.setdiff1d(np.arange(n), r)
print(
    "change at repeats / neighbours: %.2f; repeats above 0.7 of the local level: %.1f %%; others below 0.4: %.1f %%"
    % (m, 100 * (np.exp(level[r]) > 0.7).mean(), 100 * (np.exp(level[q]) < 0.4).mean())
)
np.savez("wax/clock.npz", real=real, clk=clk)
