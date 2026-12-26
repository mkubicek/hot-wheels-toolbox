"""Shape of jump 3 on both tracks from the measured lines. Imported by zone_surface.py and geometry_file.py.

Input   work/jump3_photos/lips_all.txt, ba_<run>.npz of the last runs

RAMP[track](d, n) and ROAD[track](d, n) give the height in mm. The corners and wall tops were found with find_line.py
and typed here.
"""

import os

import jump3_photos.edges as S2
from jump3_photos.smooth_surfaces import FOLDER, lips, ramp, road

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

LAST_RUNS = dict(A=["I1", "F1"], B=["H1", "E1", "D1", "D2"])
LIPS = lips()
N5 = np.array([-12.0, -6.0, 0.0, 6.0, 12.0])


def mean_surf(fn, t):
    fs = [fn(r, LIPS[r])[0] for r in LAST_RUNS[t]]
    return lambda d, n: np.mean([f(d, n) for f in fs], 0)


RAMP = {t: mean_surf(ramp, t) for t in "AB"}
ROAD = {t: mean_surf(road, t) for t in "AB"}
LIP = {t: np.mean([LIPS[r] for r in LAST_RUNS[t]], 0) for t in "AB"}  # n, d_green, h_green, d_blue, h_blue


def lip_place(t, n, which):
    c = 1 if which == "g" else 3
    a = np.polyfit(LIP[t][:, 0], LIP[t][:, c], 1)
    return np.polyval(a, n)


def edges_of_run(run):
    z = np.load(FOLDER + f"ba_{run}.npz")
    return {n: z["E"][k] for k, n in enumerate(S2.NAMES)}, {n: int(z["npht"][k]) for k, n in enumerate(S2.NAMES)}


EDGES = {t: edges_of_run(r)[0] for t, r in (("A", "I1"), ("B", "H1"))}
# side walls: the right corners and all wall tops are measured on both tracks
GREEN_SHIFT = np.array([-1.4, -0.8, 2.25])
CORNER_RIGHT = {
    "A": [
        [57.3, 26.9],
        [61.9, 26.54],
        [81.9, 23.94],
        [103.9, 21.27],
        [126.8, 18.82],
        [130, 18.36],
        [150, 17.6],
        [166, 16.97],
        [169.9, 16.99],
    ],
    "B": [
        [57.4, 28.7],
        [61.75, 28.2],
        [81.75, 25.45],
        [103.7, 22.53],
        [126.6, 19.66],
        [130, 19.3],
        [150, 18.3],
        [166, 17.7],
        [169.4, 17.73],
    ],
}
WALL_TOP_LEFT = {
    "A": [
        [60, 254.6, -35.0],
        [68, 254.7, -34.1],
        [83, 255.0, -32.48],
        [98, 255.18, -30.55],
        [113, 255.25, -28.35],
        [128, 255.33, -26.22],
        [143, 255.55, -24.0],
        [158, 256.14, -21.6],
        [172, 256.7, -19.2],
    ],
    "B": [
        [60, 254.2, -33.1],
        [67, 254.44, -32.34],
        [82, 254.81, -30.51],
        [97, 254.95, -28.55],
        [112, 254.70, -26.62],
        [127, 254.5, -24.65],
        [142, 254.5, -22.68],
        [157, 254.87, -20.42],
        [172, 255.3, -18.0],
    ],
}
WALL_TOP_RIGHT = {
    "A": [
        [60, 248.3, 36.4],
        [70.5, 247.41, 35.23],
        [85.5, 245.98, 33.46],
        [100, 244.7, 32.0],
        [115.5, 243.5, 29.82],
        [130.5, 242.46, 28.22],
        [145.5, 241.72, 27.15],
        [159, 241.12, 26.83],
        [171, 240.5, 26.9],
    ],
    "B": [
        [60, 247.4, 38.4],
        [70.1, 246.28, 37.03],
        [85.1, 244.8, 34.99],
        [100.1, 243.2, 33.0],
        [115, 242.16, 30.88],
        [130.1, 241.15, 29.12],
        [145.1, 240.29, 27.86],
        [158.6, 239.67, 27.56],
        [171, 239.0, 27.6],
    ],
}
RAMP_CORNER_RIGHT = {"A": [[-80, 19.54], [-57, 16.99], [-33, 15.4], [-10, 14.26], [-2, 13.9]]}
RAMP_CORNER_RIGHT["B"] = [[d + GREEN_SHIFT[0], n + GREEN_SHIFT[2]] for d, n in RAMP_CORNER_RIGHT["A"]]
