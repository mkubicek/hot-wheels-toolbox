"""Pictures of one run of the wax clip, counted in real pictures. Imported by the scripts for the lines in the picture.

Input   the clip of the wax test (private; ffmpeg reads it), work/wax/clock.npz from wax/picture_clock.py
"""

import numpy as np

from wax.clip_reader import RUN_SECONDS, pictures

FOLDER = "wax_second/timer/"  # everything these scripts write, below work/
z = np.load("wax/clock.npz")
clock = z["clk"]  # number of the real picture that a picture of the video shows
new_pictures = np.flatnonzero(z["real"])  # the pictures that are not repeats


def run_pictures(run, first, last, crop):
    """real pictures first to last - 1, counted from the start of the run; and the number of the start picture"""
    start = clock[int(round(RUN_SECONDS[run] * 30))]
    a = new_pictures[start + first]
    b = new_pictures[start + last - 1]
    v = pictures(a, b - a + 1, crop=crop)
    return v[new_pictures[start + first : start + last] - a], start
