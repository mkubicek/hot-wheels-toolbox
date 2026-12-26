"""Orange of the car in a picture, and the pose of the car while both axles stand on the green ramp.

Imported by nose_on_ramp.py and nose_places.py.
"""

import cv2
import numpy as np

from jump3_clips.road_contact import CAR_LENGTH, FRONT_AXLE, REAR_AXLE, ramp_height


# The car lights up the green side wall. Red minus green is not disturbed by that.
def orange_share(f):
    a = f.astype(np.float32)
    o = cv2.GaussianBlur(a[..., 2] - a[..., 1], (0, 0), 0.6)
    return np.clip((o + 10.0) / 120.0, 0, 1)


def pose_on_ramp(t, d):
    """height and pitch of the middle point when both axles stand on the ramp"""
    a, b = CAR_LENGTH / 2 - FRONT_AXLE, REAR_AXLE - CAR_LENGTH / 2
    ff, fr = float(ramp_height(t, d + a)), float(ramp_height(t, d - b))
    th = np.arctan2(fr - ff, a + b)
    return fr - (fr - ff) * b / (a + b) + 9.0 * np.cos(th), th
