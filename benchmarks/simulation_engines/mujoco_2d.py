"""Jump 3 in the plane with MuJoCo: another program for the same task as code/simulate/jump_2d_check. Not a script.

MuJoCo finds the contacts and moves the car. Contacts are stiff damped springs, about 0.2 ms long, without friction. The
damping is chosen so that the nose of the car bounces back with the wanted share of its speed. MuJoCo's own friction
makes fast sliding contacts jump (friction_rebound.py shows it), so Coulomb friction is added by hand: at most friction
times the normal force of the step before.

Input    settings of code/simulate/jump_2d_check/jump.py
Output   letter(settings, speed): + got past, s stuck, . fell
Time     about 0.5 s of computing time per jump, because the friction is calculated in Python
"""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "simulate" / "jump_2d_check"))
from jump import for_engine, road_surface, track_pieces  # noqa: E402

TIME_STEP = 4e-6  # s
CONTACT_RATE = 2e4  # 1/s, natural frequency of a contact
HALF_WIDTH = 10.0  # mm; the parts need some width, it has no influence


def mesh(name, corners):
    points = " ".join(f"{x:.9g} {side * HALF_WIDTH:.9g} {y:.9g}" for side in (-1, 1) for x, y in corners)
    return f'<mesh name="{name}" vertex="{points}" inertia="convex"/>'


def build(p, damping):
    meshes, track, car = [], [], []
    for k, (corners, _) in enumerate(track_pieces(p)):
        meshes.append(mesh(f"track{k}", corners))
        track.append(f'<geom name="track{k}" type="mesh" mesh="track{k}" contype="1" conaffinity="2"/>')
    # MuJoCo wants convex parts: cut the body at the corner between bonnet and windscreen
    outline = p["outline"]
    for k, part in enumerate((outline[:6] + outline[8:], outline[5:9])):
        meshes.append(mesh(f"body{k}", [(x - p["com_x"], y - p["com_y"]) for x, y in part]))
        car.append(f'<geom name="body{k}" type="mesh" mesh="body{k}" contype="2" conaffinity="1"/>')
    r = p["wheel_radius"]
    for i, x in enumerate((0.0, p["wheelbase"])):
        place = f"{x - p['com_x']} 0 {r - p['com_y']}"
        car.append(f'<geom name="wheel{i}" type="sphere" size="{r}" pos="{place}" contype="2" conaffinity="1"/>')
    inertia = p["mass"] * p["gyration_radius"] ** 2
    text = f"""<mujoco><compiler autolimits="true" balanceinertia="false"/>
<option timestep="{TIME_STEP}" gravity="0 0 -9810" integrator="Euler" solver="Newton" iterations="100"
 tolerance="1e-14" cone="elliptic"/>
<default><geom condim="1" solref="{-CONTACT_RATE * CONTACT_RATE} {-2 * damping * CONTACT_RATE}"
 solimp="0.9999 0.9999 0.001 0.5 2" margin="0" gap="0.06"/></default>
<asset>{"".join(meshes)}</asset><worldbody>{"".join(track)}
<body name="car"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/><joint type="hinge" axis="0 -1 0"/>
<inertial pos="0 0 0" mass="{p["mass"]}" diaginertia="{inertia} {inertia} {inertia}"/>{"".join(car)}</body>
</worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(text)


def damping_for(p):
    """damping ratio with which the nose corner bounces back with p["bounce"] times its speed"""
    impact, pitch = 700.0, math.radians(-33)
    c, s = math.cos(pitch), math.sin(pitch)
    ux, uy = 59 - p["com_x"], 5.7 - p["com_y"]  # nose corner, seen from the centre of mass
    rx, ry = c * ux - s * uy, s * ux + c * uy
    x = 150.0
    road = p["road_height"] + p["road_higher"] - 0.01 * (x + rx - p["gap"])

    def bounce(damping):
        model = build(p, damping)
        model.opt.gravity[:] = 0
        data = mujoco.MjData(model)
        data.qpos[:] = [x, road - ry + 0.02, pitch]
        data.qvel[:] = [0, -impact, 0]
        for _ in range(int(0.002 / TIME_STEP)):
            mujoco.mj_step(model, data)
        return (data.qvel[1] + data.qvel[2] * rx) / impact

    low, high = 0.0, 1.5
    for _ in range(18):
        middle = (low + high) / 2
        if bounce(middle) > p["bounce"]:
            low = middle
        else:
            high = middle
    return (low + high) / 2


_models = {}


def model_for(p):
    key = json.dumps(p, sort_keys=True)
    if key not in _models:
        _models[key] = build(p, damping_for(p))
    return _models[key]


def letter(p, speed, longest=1.0):
    """one jump, with the same rules for past, stuck and fell as in engine.c"""
    model, start = model_for(p), for_engine(p, speed)
    data = mujoco.MjData(model)
    data.qpos[:] = [start.start_x, start.start_y, start.start_pitch]
    data.qvel[:] = [start.start_vx, start.start_vy, 0]
    dt, im, ii = TIME_STEP, 1 / start.mass, 1 / start.inertia
    names = [model.geom(i).name for i in range(model.ngeom)]
    is_track = [name.startswith("track") for name in names]
    is_lower = [name.startswith("track") and name != "track0" for name in names]
    wheel = [int(name[-1]) if name.startswith("wheel") else None for name in names]
    end_of_road = road_surface(p)[-1][0] - 15
    last_not_calm = last_moved = 0.0
    calm = slow = False
    friction = np.zeros(3)  # force x, force y, torque

    for _ in range(int(longest / dt)):
        data.qfrc_applied[:] = friction
        mujoco.mj_step(model, data)
        friction[:] = 0
        t, q, u = data.time, data.qpos, data.qvel
        wheel_on_road, body_touches = [False, False], False
        if data.ncon:
            contacts = data.contact
            geoms, distance, address = contacts.geom, contacts.dist, contacts.efc_address
            for i in range(data.ncon):
                a, b = int(geoms[i, 0]), int(geoms[i, 1])
                part, track = (b, a) if is_track[a] else (a, b)
                if wheel[part] is not None:
                    if is_lower[track] and distance[i] < 0.05:
                        wheel_on_road[wheel[part]] = True
                elif distance[i] <= 0:
                    body_touches = True
                if address[i] < 0:
                    continue
                normal_force = data.efc_force[address[i]]
                if normal_force <= 0:
                    continue
                nx, ny = contacts.frame[i, 0], contacts.frame[i, 2]
                if not is_track[a]:
                    nx, ny = -nx, -ny  # towards the car
                rx, ry = contacts.pos[i, 0] - q[0], contacts.pos[i, 2] - q[1]
                tx, ty = ny, -nx
                arm = rx * ty - ry * tx
                sliding = u[0] * tx + u[1] * ty + u[2] * arm
                most = (p["body_friction"] if wheel[part] is None else p["rolling_resistance"]) * normal_force * dt
                impulse = max(-most, min(most, -sliding / (im + arm * arm * ii))) / dt
                friction += (impulse * tx, impulse * ty, impulse * arm)
        if not (wheel_on_road[0] and wheel_on_road[1]) or body_touches:
            last_not_calm = t
        if u[0] ** 2 + u[1] ** 2 + start.inertia * im * u[2] ** 2 > 9:  # faster than 3 mm/s
            last_moved = t
        if q[1] < p["lowest"]:
            return "."
        if not calm and t - last_not_calm >= p["calm_time"]:
            calm = True
            if u[0] > p["fast_enough"]:
                return "+"
            slow = True
        if q[0] > end_of_road:
            return "+" if not slow and u[0] > p["fast_enough"] and math.cos(q[2]) > 0.7 else "s"
        if t - last_moved > 0.1:
            break
    return "s" if math.cos(data.qpos[2]) > 0 else "."
