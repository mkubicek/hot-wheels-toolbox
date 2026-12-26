"""Colour tables of the cars without gaps, and the mix between the steep and the level table. Imported by track_roll.py.

Input   work/jump3_clips/atlas.npz (car_colours.py)
"""

import cv2
import numpy as np

from jump3_clips.launch_reader import FOLDER
from jump3_clips.painted_car import DEGREE

_colours = np.load(FOLDER + "atlas.npz")


def fill_gaps(S, W):
    T = S / np.maximum(W, 1e-6)[..., None]
    ok = W > 0.5
    T[~ok] = 0
    Wf = ok.astype(np.float32)
    T = np.concatenate([T[:, -24:], T, T[:, :24]], 1).astype(np.float32)
    Wf = np.concatenate([Wf[:, -24:], Wf, Wf[:, :24]], 1)
    out = T.copy()
    done = Wf > 0
    for s in (1.0, 2.0, 4.0, 8.0, 16.0):
        a = cv2.GaussianBlur(T * Wf[..., None], (0, 0), s)
        b = cv2.GaussianBlur(Wf, (0, 0), s)
        m = ~done & (b > 0.02)
        out[m] = (a / np.maximum(b, 1e-6)[..., None])[m]
        done |= m
    return out[:, 24:-24]


def colours_of_car(g):
    st = fill_gaps(_colours[g + "_steep_S"], _colours[g + "_steep_W"])
    g2 = dict(AC2="AC2", AC1="AC2", BC2="BC1", BC1="BC1")[g]
    Sl, Wl = _colours[g2 + "_level_S"], _colours[g2 + "_level_W"]
    lv = fill_gaps(Sl, Wl)
    w = np.clip(Wl / 3.0, 0, 1)
    w = cv2.GaussianBlur(np.concatenate([w[:, -9:], w, w[:, :9]], 1).astype(np.float32), (0, 0), 1.2)[:, 9:-9]
    return st, lv * w[..., None] + st * (1 - w[..., None])


def mix_colours(A2, pitch):
    u = np.clip((pitch / DEGREE - 5.0) / 14.0, 0, 1)
    return (u * A2[0] + (1 - u) * A2[1]).astype(np.float32)
