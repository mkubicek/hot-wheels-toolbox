"""The way of a car through the upper bend of track A to the edge of jump 3, and how its speed changes on this way.

Not a script, what_if.py uses it. Units: mm, s.

    speed² changes per mm by  - 2 (friction speed²/radius + rolling g + g height_gain - g tan(lean) forward_gain)

friction: rubbing on the outer wall, which pushes the car around the bend; rolling: 0.04; lean: the whole toy leans
forward along jump 3.

The first version of this file had read its line from a file that is lost. The line below was rebuilt from the measured
points in bend_shape.json. One number had to be set by hand, JOINT: with it the way is again 708.7 mm long, as in the
old output. The mean speeds then agree with the old output within 1 mm/s for car C2 and within 16 mm/s for C1, whose
launches had very different friction values (see what_if.py).
"""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

SHAPE = json.loads((Path(__file__).resolve().parent / "bend_shape.json").read_text())
GRAVITY = 9810.0
ROLLING = 0.04  # rolling loss, share of the weight. Larger than in the jump model, as in the friction fit
STEP = 2.0  # mm between two points of the way
LANDING = 25.0  # mm; the car has landed after jump 2 and the calculation starts here
SLOWEST = 50.0  # mm/s; the calculation does not go below this
JOINT = 17.651  # mm between the end of the bend piece and the ramp, see above
WALL_TO_CENTRE = 20.0  # mm from the wall to the middle of a car that leans on it


def smooth(values, width):
    return gaussian_filter1d(values, width, mode="nearest")


def bend_line():
    """middle of the car on the road, one point per degree. The road is banked, up to 27 degrees"""
    angle = np.arange(124, 425, 1.0)

    def curve(part, name):
        return smooth(PchipInterpolator(SHAPE[part]["angle"], SHAPE[part][name])(angle), 3)

    wall_r, wall_h = curve("wall_top_edge", "radius"), curve("wall_top_edge", "height")
    rim_r, rim_h = curve("inner_rim_of_the_road", "radius"), curve("inner_rim_of_the_road", "height")
    joints = {name: np.array(values) for name, values in SHAPE["joints"].items()}
    # bank = angle of the line from the rim to the wall top, minus an offset that is known at the joints
    tilt = np.degrees(np.arctan2(wall_h - rim_h, wall_r - rim_r))
    offset = np.interp(joints["angle"], angle, tilt) - joints["bank_degrees"]
    bank = np.radians(np.maximum(tilt - np.interp(angle, joints["angle"], offset), 0))
    # height of the wall above the road, also known at the joints
    b = np.radians(joints["bank_degrees"])
    out = np.interp(joints["angle"], angle, wall_r) - joints["radius"]
    up = np.interp(joints["angle"], angle, wall_h) - joints["height"]
    wall = np.interp(angle, joints["angle"], -out * np.sin(b) + up * np.cos(b))
    # from the wall top down to the road and inwards by half the width of the car; less at both ends, where the road is
    # narrower
    w = WALL_TO_CENTRE
    inwards = np.interp(angle, [124, 150, 165, 385, 405, 425], [17.0, 17.5, w, w, 17.5, 16.5])
    radius = wall_r + wall * np.sin(bank) - inwards * np.cos(bank)
    height = wall_h - wall * np.cos(bank) - inwards * np.sin(bank)
    cx, cz = SHAPE["centre_x_z"]
    a = np.radians(angle)
    line = np.c_[cx + radius * np.cos(a), height, cz + radius * np.sin(a)]
    return line[angle <= 421]


def length_along(line):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, [0, 2]], axis=0).T))]


class Way:
    """the way from the landing of jump 2 to the edge of jump 3 as rows of numbers, one every STEP mm"""

    def __init__(self):
        bend = bend_line()
        ramp = SHAPE["ramp_to_jump_3"]
        forward = np.array(ramp["direction_x_y_z"])
        direction = forward / np.linalg.norm(forward)
        # the ramp starts JOINT mm behind the bend and is 76 mm long. The car runs 3 mm beside its middle
        beside = 3 * np.array([-direction[2], 0, direction[0]])
        edge = (bend[-1] + (JOINT + 76) * direction - beside) * [1, 0, 1]
        distance = np.arange(-76, 121, 1.0)  # goes on behind the edge, so that smoothing does no harm at the edge
        straight = edge + distance[:, None] * direction + beside
        straight[:, 1] = np.interp(distance, [*ramp["distance_to_edge"], 200], [*ramp["height"], 265.5])
        line = np.r_[bend, straight]
        s = length_along(line)
        even = np.arange(0, s[-1], 1.0)
        line = np.c_[tuple(smooth(np.interp(even, s, line[:, k]), 5) for k in range(3))]

        s = length_along(line)
        to_edge = (line - edge) @ direction
        near = np.flatnonzero((s >= 500) & (to_edge > -80))[0] - 1
        self.length = float(np.interp(0, to_edge[near:], s[near:]))
        x = np.arange(0, self.length + 1, STEP)
        points = np.c_[tuple(np.interp(x, s, line[:, k]) for k in range(3))]
        self.rises = np.gradient(gaussian_filter1d(points[:, 1], 12), STEP)  # height gained per mm
        self.forward = np.gradient(points @ forward, STEP)  # way along jump 3 per mm
        flat = np.c_[smooth(points[:, 0], 9), smooth(points[:, 2], 9)]
        d1 = np.gradient(flat, STEP, axis=0)
        d2 = np.gradient(d1, STEP, axis=0)
        bent = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
        self.curvature = smooth(bent, 15)  # 1/radius
        start = int(np.searchsorted(x, LANDING))
        self.rises, self.forward, self.curvature = (q[start:] for q in (self.rises, self.forward, self.curvature))

    def speed_after_landing(self, speed_at_edge, friction):
        """from the speed at the edge of jump 3 back to the speed just after the landing of jump 2"""
        e = speed_at_edge**2
        for rise, curvature in zip(self.rises[-2::-1], self.curvature[-2::-1]):
            e = (e + 2 * STEP * GRAVITY * (ROLLING + rise)) / (1 - 2 * STEP * friction * curvature)
        return np.sqrt(e)

    def speed_at_edge(self, speed_after_landing, friction, lean=0.0):
        """lean in degrees, > 0 = forward along jump 3"""
        e = speed_after_landing**2
        lost = GRAVITY * (ROLLING + self.rises - np.tan(np.radians(lean)) * self.forward)
        for loss, curvature in zip(lost[:-1], self.curvature[:-1]):
            e = max(e - 2 * STEP * (friction * curvature * e + loss), SLOWEST**2)
        return np.sqrt(e)
