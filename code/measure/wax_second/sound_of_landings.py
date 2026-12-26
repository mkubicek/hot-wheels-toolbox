# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14"]
# ///
"""RESULT 1.7, "sound of the landings": time from the landing in the upper bend to the landing behind jump 3.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/wax_second/sound_of_landings.py

Input   work/wax_second/sound/sound.npy, landings.npz
Output  prints the change against the 11 runs before the wax: +7.7% in runs 1 to 4 after the wax, -0.6% in runs 5 to 14,
        -3.3 +- 1.0% after that (nine runs, the last one is the run that was not counted). Takes some seconds.
        Here +- is one standard error of the change.

"onset" uses the times of landing_sounds.py. "shape" is a second way to read them: the rise of the level of each run is
lined up with the mean rise of all runs. Both agree within 1 ms.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


sr = 48000
x = np.load("wax_second/sound/sound.npy").astype(float)
landings = np.load("wax_second/sound/landings.npz")
h = 24
dt = h / sr
LEVELS = []
for a, b in ((2500, 5000), (5000, 8000), (8000, 12000), (12000, 16500)):
    y = sosfiltfilt(butter(6, [a, b], "band", fs=sr, output="sos"), x) ** 2
    n = len(y) // h
    LEVELS.append(10 * np.log10(np.convolve(y[: n * h].reshape(n, h).mean(1), np.ones(5) / 5, "same") + 1e-14))
MEAN_LEVEL = np.mean(LEVELS, 0)
tg = np.arange(-0.020, 0.0085, dt)
out = {}
for k in ("S3", "S4"):
    T = landings[k].copy()
    sh = np.zeros(34)
    cut = lambda r, s: np.interp(T[r] + s + tg, np.arange(len(MEAN_LEVEL)) * dt, MEAN_LEVEL)
    for it in range(8):
        G = np.array([cut(r, sh[r]) for r in range(34)])
        G = G - G[:, :20].mean(1)[:, None]
        G = G / np.linalg.norm(G, axis=1)[:, None]
        tpl = np.median(G, 0)
        tpl -= tpl.mean()
        for r in range(34):
            ss = np.arange(-0.008, 0.00801, 0.0005)
            c = [np.corrcoef(cut(r, s), tpl)[0, 1] for s in ss]
            sh[r] = ss[int(np.argmax(c))]
        sh -= np.median(sh)
    out[k] = T + sh
    print(
        k,
        "shift of the second estimate against the first (ms):",
        np.round(sh * 1000, 1),
        "robust sd %.1f" % (1481 * np.median(np.abs(sh))),
    )
i1 = landings["S4"] - landings["S3"]
i2 = out["S4"] - out["S3"]
print("interval 1:", np.round(i1, 4))
print("interval 2:", np.round(i2, 4))
print("difference sd %.4f s, robust %.4f" % ((i2 - i1).std(), 1.4826 * np.median(np.abs(i2 - i1 - np.median(i2 - i1)))))
for nm, v in (("onset", i1), ("shape", i2)):
    b = v[:11]
    print(
        nm,
        "before %.4f +- %.4f" % (b.mean(), b.std(ddof=1) / 11**0.5),
        "trend before %+.5f +- %.5f s per run (p %.3f)"
        % ((q := stats.linregress(np.arange(11), b)).slope, q.stderr, q.pvalue),
    )
    for lo, hi in ((11, 14), (15, 33), (15, 24), (25, 33), (11, 33)):
        a = v[lo : hi + 1]
        print(
            "   runs %d-%d: %.4f +- %.4f, minus before %+.4f +- %.4f s = %+.1f %% (Welch p %.3f, rank p %.3f)"
            % (
                lo,
                hi,
                a.mean(),
                a.std(ddof=1) / len(a) ** 0.5,
                a.mean() - b.mean(),
                np.hypot(a.std(ddof=1) / len(a) ** 0.5, b.std(ddof=1) / 11**0.5),
                100 * (a.mean() / b.mean() - 1),
                stats.ttest_ind(a, b, equal_var=False).pvalue,
                stats.mannwhitneyu(a, b).pvalue,
            )
        )
    q = stats.linregress(np.arange(15, 34), v[15:])
    print(
        "   trend runs 15-33 %+.5f +- %.5f s per run (p %.3f); last 7 before (4-10) %.4f"
        % (q.slope, q.stderr, q.pvalue, v[4:11].mean())
    )
j = landings["S5"] - landings["S4"]
print(
    "lower bend + jump 4: before %.4f; 12-13 %.4f; 15-24 %.4f; 25-32 %.4f"
    % (j[:11].mean(), j[12:14].mean(), j[15:25].mean(), j[25:33].mean())
)
m = ~np.isnan(j)
print("corr of S3-S4 with S4-S5 over all runs r %.2f p %.2g" % stats.pearsonr(i1[m], j[m]))
