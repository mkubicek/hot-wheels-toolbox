# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Times of the landings of the car in the sound of every run.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/landing_sounds.py

Input   work/wax_second/sound/sound.npy, launches.npy
Output  work/wax_second/sound/landings.npz: S0 launch, S1 landing in the loop, S3 landing in the upper bend, S4 landing
        behind jump 3, S5 landing behind jump 4, S7 end of the return road; real seconds. Takes some seconds.

The rough times were picked by eye among the steps of landing_candidates.py. Here every time is refined: the moment when
the level is half way up, in four frequency bands, then the median. The bands agree within about 0.5 ms.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax_second.landing_candidates import steps

launches = np.load("wax_second/sound/launches.npy")
sr = 48000
x = np.load("wax_second/sound/sound.npy").astype(np.float64)
BANDS = ((2500, 5000), (5000, 8000), (8000, 12000), (12000, 16500))
h = 24  # 0.5 ms
LEVELS = []
for a, b in BANDS:
    y = sosfiltfilt(butter(6, [a, b], "band", fs=sr, output="sos"), x) ** 2
    n = len(y) // h
    e = y[: n * h].reshape(n, h).mean(1)
    LEVELS.append(10 * np.log10(np.convolve(e, np.ones(5) / 5, "same") + 1e-14))
LEVELS = np.array(LEVELS)
n = LEVELS.shape[1]
dt = h / sr
# real seconds after the launch sound, picked by eye; None = not to be heard
PICKED = {
    "S0": [0.0] * 34,
    "S1": [None] * 34,
    "S3": [
        0.428, 0.437, 0.430, 0.434, 0.437, 0.437, 0.436, 0.449, 0.444, 0.443, 0.439, 0.426,
        0.425, 0.443, 0.464, 0.437, 0.443, 0.443, 0.439, 0.444, 0.450, 0.438, 0.445, 0.440,
        0.456, 0.443, 0.440, 0.435, 0.444, 0.423, 0.450, 0.441, 0.442, 0.436,
    ],
    "S4": [
        0.874, 0.899, 0.894, 0.882, 0.884, 0.906, 0.877, 0.931, 0.912, 0.907, 0.917, 0.927,
        0.905, 0.931, 0.977, 0.884, 0.908, 0.909, 0.888, 0.910, 0.892, 0.894, 0.903, 0.903,
        0.924, 0.884, 0.885, 0.884, 0.894, 0.868, 0.886, 0.883, 0.902, 0.877,
    ],
    "S5": [
        1.912, 1.938, 1.964, 1.937, 1.936, 1.950, 1.924, 2.041, 2.006, 1.982, 1.985, None,
        2.072, 2.165, None, 2.050, 1.980, 2.083, 1.984, 1.988, 2.040, 2.049, 2.001, 1.987,
        2.007, 1.931, 1.906, 1.929, 1.941, 1.883, 1.909, 1.910, 1.919, 2.035,
    ],
    "S7": [
        2.282, 2.308, 2.343, 2.321, 2.317, 2.315, 2.283, 2.425, 2.410, 2.354, 2.348, None,
        2.475, 2.592, None, 2.441, 2.366, 2.481, 2.368, 2.374, 2.430, 2.440, 2.395, 2.360,
        2.384, 2.309, 2.274, 2.319, 2.322, 2.262, 2.260, 2.300, 2.291, 2.436,
    ],
}  # fmt: skip

for r in range(34):
    p = steps(r, 0.09, 0.135)
    PICKED["S1"][r] = p[0][0] if p else None


def refine(r, t):
    """half-rise crossing in each band near the coarse time"""
    TIMES = launches[r] + t
    k = int(round(TIMES / dt))
    o = []
    w = []
    for v in LEVELS:
        lo = np.median(v[k - 28 : k - 8])
        hi = v[k : k + 16].max()
        if hi - lo < 4:
            continue
        mid = (lo + hi) / 2
        s = v[k - 14 : k + 16]
        j = np.flatnonzero((s[:-1] < mid) & (s[1:] >= mid))
        if len(j) == 0:
            continue
        q = j[np.abs(j - 14).argmin()]
        o.append((k - 14 + q + (mid - s[q]) / (s[q + 1] - s[q])) * dt)
        w.append(hi - lo)
    if not o:
        return None
    o = np.array(o)
    w = np.array(w)
    m = np.median(o)
    return m, (o.std(ddof=1) if len(o) > 1 else np.nan), len(o), w.mean()


res = {}
for k, v in PICKED.items():
    res[k] = [refine(r, t) if t is not None else None for r, t in enumerate(v)]
TIMES = {k: np.array([q[0] if q else np.nan for q in v]) for k, v in res.items()}
SPREAD = {k: np.array([q[1] if q else np.nan for q in v]) for k, v in res.items()}
print("typical spread between bands (ms):", {k: round(1000 * float(np.nanmedian(v)), 1) for k, v in SPREAD.items()})
np.savez("wax_second/sound/landings.npz", **TIMES, **{k + "_sd": v for k, v in SPREAD.items()})
print("run  shot(clip s)  +S1   +S3   +S4   +S5   +S7   next | S3-S4  S4-S5  S5-S7  S7-next")
nx = np.r_[TIMES["S0"][1:], np.nan]
for r in range(34):
    a = TIMES["S0"][r]
    f = lambda q: "  -  " if np.isnan(q) else "%.3f" % q
    print(
        "%2d   %8.3f    " % (r, a * 5),
        f(TIMES["S1"][r] - a),
        f(TIMES["S3"][r] - a),
        f(TIMES["S4"][r] - a),
        f(TIMES["S5"][r] - a),
        f(TIMES["S7"][r] - a),
        f(nx[r] - a),
        "|",
        f(TIMES["S4"][r] - TIMES["S3"][r]),
        f(TIMES["S5"][r] - TIMES["S4"][r]),
        f(TIMES["S7"][r] - TIMES["S5"][r]),
        f(nx[r] - TIMES["S7"][r]),
    )
