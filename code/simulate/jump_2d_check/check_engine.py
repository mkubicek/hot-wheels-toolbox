# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Tests of the second 2D engine against formulas and against a separate calculation.

    uv run code/simulate/jump_2d_check/check_engine.py

Input    nothing
Output   one line per test, "ALL OK" at the end. The exit code is 1 if a test fails
Time     about 2 s
"""

import math
import sys

import numpy as np
from jump import for_engine, jump, run, settings

GRAVITY = 9810.0
TIME, X, Y, PITCH, VX, VY, TURNING, ENERGY = range(8)
failed = []


def check(name, value, expected, tolerance):
    good = abs(value - expected) <= tolerance
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.5g}, expected {expected:.5g} +- {tolerance:g}")
    if not good:
        failed.append(name)


def on_a_plate(start, longest, slope=0.0, height=0.0, wheels=2, every=1, **changes):
    """one run over a long flat plate at y = height; start: x, y, pitch, vx, vy, turning"""
    p = settings(road=[(-3000, height + 3000 * slope), (6000, height - 6000 * slope)], longest=longest, **changes)
    e = for_engine(p, 0.0)
    # only the plate, not the upper ramp
    for i in range(e.corners[1]):
        e.x[0][i], e.y[0][i] = e.x[1][i], e.y[1][i]
    e.pieces, e.corners[0], e.is_lower[0] = 1, e.corners[1], 1
    e.start_x, e.start_y, e.start_pitch, e.start_vx, e.start_vy, e.start_turning = start
    e.wheels, e.keep_running, e.end_of_road, e.lowest = wheels, 1, 1e9, -1e9
    return run(e, every)[1]


def free_flight():
    log = on_a_plate((0, 0, 0.3, 800, 200, -7), 0.1, height=-5000)
    t = log[-1, TIME]
    check("free flight, x (mm)", log[-1, X], 800 * t, 1e-6)
    check("free flight, y (mm)", log[-1, Y], 200 * t - GRAVITY * t * t / 2, 1e-6)
    check("free flight, pitch (rad)", log[-1, PITCH], 0.3 - 7 * t, 1e-9)


def rolling():
    for slope, resistance in ((0.0, 0.03), (0.02, 0.03), (0.05, 0.03), (0.02, 0.0)):
        a = math.atan(slope)
        c, s = math.cos(-a), math.sin(-a)
        start = (-8.4 * s, 8.4 * c, -a, 500 * c, 500 * s, 0)
        log = on_a_plate(start, 0.5, slope=slope, every=100, rolling_resistance=resistance)
        speed = np.hypot(log[:, VX], log[:, VY])
        acceleration = (speed[-1] - speed[0]) / (log[-1, TIME] - log[0, TIME])
        expected = GRAVITY * (math.sin(a) - resistance * math.cos(a))
        check(f"rolling, slope {slope}, resistance {resistance} (mm/s²)", acceleration, expected, 0.01)
    log = on_a_plate((0, 8.4, 0, 100, 0, 0), 1.0, every=100)
    check("rolls to a stop from 100 mm/s after (mm)", log[-1, X], 100**2 / 2 / (0.03 * GRAVITY), 0.01)


def bouncing():
    def rebound(log):
        i = np.argmax(log[:, VY] > 0)
        return log[i, VY] / abs(log[i - 1, VY])

    belly = on_a_plate((0, 8.4 - 3.2 + 5, 0, 0, -700, 0), 0.03, wheels=0)
    check("drop on the flat belly, speed after / before", rebound(belly), 0.4, 1e-3)
    wheels = on_a_plate((0, 8.4 + 5, 0, 0, -700, 0), 0.03)
    check("drop on both wheels, speed after / before", rebound(wheels), 0.4, 1e-3)


def nose_first():
    """one corner of the body hits the plate: compared with the formula for a single impact"""
    nose_x, nose_y = 59 - 22, 5.7 - 8.4  # from the centre of mass
    for friction in (0.0, 0.35, 5.0):
        pitch = math.radians(-33)
        height = -(math.sin(pitch) * nose_x + math.cos(pitch) * nose_y)
        log = on_a_plate((0, height + 0.5, pitch, 1000, -550, -10.7), 0.01, body_friction=friction)
        i = np.argmax(np.abs(np.diff(log[:, TURNING])) > 0.01)
        before, after = log[i], log[i + 1]
        m, inertia = 35.0, 35 * 19.6**2
        c, s = math.cos(before[PITCH]), math.sin(before[PITCH])
        rx, ry = c * nose_x - s * nose_y, s * nose_x + c * nose_y
        vn, vt = before[VY] + before[TURNING] * rx, before[VX] - before[TURNING] * ry
        knn, ktt, knt = 1 / m + rx * rx / inertia, 1 / m + ry * ry / inertia, -rx * ry / inertia
        jn, jt = np.linalg.solve([[knn, knt], [knt, ktt]], [-1.4 * vn, -vt])  # the corner sticks
        if abs(jt) > friction * jn:  # it slides
            jn = -1.4 * vn / (knn - friction * knt)
            jt = -friction * jn
        expected = before[VX] + jt / m, before[VY] + jn / m, before[TURNING] + (rx * jn - ry * jt) / inertia
        for name, column, value, tolerance in zip(
            ("vx (mm/s)", "vy (mm/s)", "turning (rad/s)"), (VX, VY, TURNING), expected, (0.1, 0.1, 0.01)
        ):
            check(f"nose first, friction {friction}: {name}", after[column], value, tolerance)


def tipping_over_the_edge(speed):
    """Front axle past the edge, rear wheels still on the ramp: a body on a hinge that slides along the ramp, solved
    with a Runge-Kutta method. Returns time, pitch and turning rate when the rear axle reaches the edge"""
    wheelbase, b, h, k, edge, resistance, r = 43.5, 22.0, 3.0, 19.6, -1.5, 0.03, 5.4
    slope = math.atan(0.02)
    along, across = GRAVITY * math.sin(slope), -GRAVITY * math.cos(slope)

    def change(q):
        _, pitch, v, w = q
        c, s = math.cos(pitch), math.sin(pitch)
        x, y = b * c - h * s, b * s + h * c  # centre of mass from the axle
        # unknown: acceleration of the axle along the ramp, turning acceleration, force on the wheel per mass
        a = [[1, -y, resistance], [0, x, -1], [0, k * k, x + (y + r) * resistance]]
        dv, dw, _ = np.linalg.solve(a, [along + w * w * x, across + w * w * y, 0.0])
        return np.array([v, w, dv, dw])

    slows = GRAVITY * (math.sin(slope) - resistance * math.cos(slope))
    way = (edge + r * math.sin(slope) + 12) / math.cos(slope)  # of the front axle on the ramp, from x = -12
    t = (-speed + math.sqrt(speed**2 + 2 * slows * way)) / slows
    q, dt = np.array([-wheelbase, 0.0, speed + slows * t, 0.0]), 1e-5
    while True:
        k1 = change(q)
        k2 = change(q + dt / 2 * k1)
        k3 = change(q + dt / 2 * k2)
        k4 = change(q + dt * k3)
        new = q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if new[0] >= 0:
            part = -q[0] / (new[0] - q[0])
            q = q + part * (new - q)
            return t + part * dt, q[1] - slope, q[3]
        q, t = new, t + dt


def tipping():
    for speed in (800.0, 1000.0, 1200.0):
        time, pitch, turning = tipping_over_the_edge(speed)
        r = jump(settings(), speed)
        check(f"tipping at {speed:.0f} mm/s, rear wheels leave after (s)", r.leave_time, time, 3e-5)
        check(
            f"tipping at {speed:.0f} mm/s, pitch then (degrees)", math.degrees(r.leave_pitch), math.degrees(pitch), 0.02
        )
        check(f"tipping at {speed:.0f} mm/s, turning then (rad/s)", r.leave_turning, turning, 0.01)


def energy():
    for name, change in (
        ("baseline", {}),
        ("strip 12", dict(strip=12)),
        ("bounce 0.6, friction 0.5", dict(bounce=0.6, body_friction=0.5)),
    ):
        gain = 0
        for speed in range(600, 1201, 50):
            r = jump(settings(**change), float(speed), record_every=1)
            gain = max(gain, np.diff(r.log[:, ENERGY]).max() / (0.5 * 35 * speed**2))
        check(f"{name}: largest gain of energy, share of the driving energy", gain, 0, 1e-4)


if __name__ == "__main__":
    free_flight()
    rolling()
    bouncing()
    nose_first()
    tipping()
    energy()
    print("ALL OK" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(bool(failed))
