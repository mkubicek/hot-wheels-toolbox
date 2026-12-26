"""Numbers of all launches, and the limit that sorts passes and stops with the fewest mistakes.

Imported by take_off_speed.py. Input: work/jump3_clips/scal.pkl (launch_numbers.py).
"""

import pickle

import numpy as np

from jump3_clips.launch_reader import FOLDER

LAUNCH_NUMBERS = pickle.load(open(FOLDER + "scal.pkl", "rb"))


def best_split(v, y):
    q = np.isfinite(v)
    v, y = v[q], y[q]
    c = np.sort(v)
    mid = (c[1:] + c[:-1]) / 2
    e = [(np.sum((v > m) != y), m) for m in mid]
    n = min(e)[0]
    w = [m for a, m in e if a == n]
    return n, min(w), max(w), q.sum()
