# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""Tests of the 3D engine on a flat plate against formulas.

    uv run code/simulate/jump_3d/check_engine.py

Input    nothing
Output   one line per test, "ALL OK" at the end. The exit code is 1 if a test fails
Time     about 2 s
"""

import sys

import mujoco
import numpy as np
import stepper
import track_and_car as scene

TIME_STEP = 1e-5
GRAVITY = scene.GRAVITY
failed = []


def check(name, value, expected, tolerance):
    good = abs(value - expected) <= tolerance
    print(f"{'ok  ' if good else 'FAIL'} {name}: {value:.5g}, expected {expected:.5g} +- {tolerance:g}")
    if not good:
        failed.append(name)


def on_a_plate(height, speed=0.0, sideways=0.0, spin=True, **changes):
    """the car above a large flat plate, centre of mass at this height, level; returns model, data, settings"""
    model, settings = scene.build(plate=True, time_step=TIME_STEP, **changes)
    data = mujoco.MjData(model)
    slope = settings["plate_slope"]
    c, s = np.cos(-np.arctan(slope) / 2), np.sin(-np.arctan(slope) / 2)
    data.qpos[:7] = [height * slope, height, 0, c, 0, 0, s]
    data.qvel[:3] = [speed, -speed * slope, sideways]
    if spin:
        for name in ("jrR", "jrL", "jfR", "jfL"):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qvel[model.jnt_dofadr[joint]] = -speed * np.hypot(1, slope) / scene.WHEEL_RADIUS
    mujoco.mj_forward(model, data)
    return model, data, settings


def free_fall():
    model, data, settings = on_a_plate(500.0)
    stepper.steps(model, data, settings, 10000)
    check("free fall for 0.1 s (mm)", 500 - data.qpos[1], GRAVITY * 0.1**2 / 2, 0.01)


def rolling():
    for slope in (0.0, 0.02, 0.05):
        # the plate falls by slope mm per mm in driving direction; the wheels store a little energy in their spin
        height = scene.COM_Y * np.hypot(1, slope)
        model, data, settings = on_a_plate(height, 900.0, plate_slope=slope)
        stepper.steps(model, data, settings, 2000)
        before = data.qvel[0]
        stepper.steps(model, data, settings, 10000)
        a = np.arctan(slope)
        mass, spinning = scene.MASS, 4 * 0.5 * scene.WHEEL_MASS
        expected = mass * GRAVITY * (np.sin(a) - settings["rolling_resistance"] * np.cos(a)) / (mass + spinning)
        check(f"rolling on a slope of {slope} (mm/s²)", (data.qvel[0] - before) / 0.1, expected * np.cos(a), 2)


def rebound(impact, sideways=0.0, **solver):
    """drop on the four wheels: speed after the impact / speed before"""
    fall = 0.3  # mm, short way before the impact
    model, data, settings = on_a_plate(scene.COM_Y + fall, sideways=sideways)
    data.qvel[1] = -np.sqrt(impact**2 - 2 * GRAVITY * fall)
    fastest = 0.0
    for _ in range(400):
        stepper.steps(model, data, settings, 5, **solver)
        fastest = max(fastest, data.qvel[1])
    return fastest / impact


def bouncing():
    for impact in (300, 600, 1000):
        check(f"drop on the wheels at {impact} mm/s, speed after / before", rebound(impact), 0.40, 0.015)
    sliding = rebound(600, sideways=1000.0)
    check("the same at 600 mm/s while the car slides sideways at 1000 mm/s", sliding, rebound(600), 0.01)


def sliding():
    model, data, settings = on_a_plate(scene.COM_Y, sideways=800.0)
    stepper.steps(model, data, settings, 1000)
    before = data.qvel[2]
    stepper.steps(model, data, settings, 5000)
    expected = -settings["wheel_friction"] * GRAVITY
    check("wheels slide sideways, loss of speed (mm/s²)", (data.qvel[2] - before) / 0.05, expected, 40)


if __name__ == "__main__":
    free_fall()
    rolling()
    bouncing()
    sliding()
    print("ALL OK" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(bool(failed))
