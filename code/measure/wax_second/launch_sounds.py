# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""Time of the launch sound of every run: the steepest rise of the level near the time read by eye.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/launch_sounds.py

Input   work/wax_second/sound/sound.npy
Output  work/wax_second/sound/launches.npy: 34 times in real seconds. Takes some seconds.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()

from wax.clip_reader import RUN_SECONDS

sr = 48000
x = np.load("wax_second/sound/sound.npy").astype(np.float64)


def energy(lo, hi, ms=1.0, sm=3):
    s = butter(6, [lo, hi], "band", fs=sr, output="sos")
    y = sosfiltfilt(s, x) ** 2
    h = int(sr * ms / 1000)
    n = len(y) // h
    e = y[: n * h].reshape(n, h).mean(1)
    k = np.ones(sm) / sm
    return np.convolve(e, k, "same")


bands = ((1500, 4000), (4000, 8000), (8000, 12000), (12000, 16800))
E = np.array([10 * np.log10(energy(a, b) + 1e-14) for a, b in bands])


# rise: mean of next 6 ms minus mean of previous 12 ms (with 1 ms gap), averaged over the bands
def rise(E, a=6, b=14):
    c = np.cumsum(np.c_[np.zeros(len(E)), E], 1)
    n = E.shape[1]
    i = np.arange(n)
    hi = np.clip(i + a, 0, n)
    lo = np.clip(i - b, 0, n)
    return (c[:, hi] - c[:, i]) / np.maximum(hi - i, 1) - (c[:, i] - c[:, lo]) / np.maximum(i - lo, 1)


R = rise(E)
r = R.mean(0)
launches = []
for q, t in enumerate(RUN_SECONDS):
    i0 = int(t / 5 * 1000)
    w = np.arange(i0 - 120, i0 + 120)
    j = w[r[w].argmax()]
    launches.append(j / 1000)
    print(
        "run %2d given %.3f  onset %.3f (diff %+.3f s real = %+.2f clip s)  rise %.1f dB, bands %s"
        % (q, t / 5, j / 1000, j / 1000 - t / 5, 5 * (j / 1000 - t / 5), r[j], np.round(R[:, j], 0))
    )
np.save("wax_second/sound/launches.npy", np.array(launches))
