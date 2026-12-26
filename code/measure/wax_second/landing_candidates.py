"""Steps in the sound level that can be a landing of the car. Imported by landing_sounds.py.

Input   work/wax_second/sound/sound.npy, launches.npy
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

launches = np.load("wax_second/sound/launches.npy")
sr = 48000
x = np.load("wax_second/sound/sound.npy").astype(np.float64)


def level(lo, hi):
    y = sosfiltfilt(butter(6, [lo, hi], "band", fs=sr, output="sos"), x) ** 2
    h = 48
    n = len(y) // h
    e = y[: n * h].reshape(n, h).mean(1)
    return np.convolve(e, np.ones(4) / 4, "same")


LEVELS = np.array([10 * np.log10(level(a, b) + 1e-14) for a, b in ((2500, 6000), (6000, 10000), (10000, 16500))])
MEAN_LEVEL = LEVELS.mean(0)
n = len(MEAN_LEVEL)
c = np.cumsum(np.r_[0, MEAN_LEVEL])
i = np.arange(n)


# 6 ms after against 11 ms before
def step(a, b, g=1):
    hi = np.clip(i + a, 0, n)
    lo = np.clip(i - b - g, 0, n)
    l1 = np.clip(i - g, 0, n)
    return (c[hi] - c[i]) / np.maximum(hi - i, 1) - (c[l1] - c[lo]) / np.maximum(l1 - lo, 1)


STEP = step(6, 11)
# noise of the step detector: the quiet time 1.15 to 1.75 s after the launch
q = np.concatenate([STEP[int((launches[r] + 1.15) * 1000) : int((launches[r] + 1.75) * 1000)] for r in range(34)])
NOISE = 1.4826 * np.median(np.abs(q - np.median(q)))


def steps(r, a, b, thr=4.0):
    k0 = int(round((launches[r] + a) * 1000))
    s = STEP[k0 : int(round((launches[r] + b) * 1000))]
    p = [
        (j, s[j])
        for j in range(1, len(s) - 1)
        if s[j] >= s[j - 1] and s[j] > s[j + 1] and s[j] > thr * NOISE and s[j] == s[max(0, j - 8) : j + 9].max()
    ]
    return [((k0 + j) / 1000 - launches[r], v / NOISE) for j, v in p]
