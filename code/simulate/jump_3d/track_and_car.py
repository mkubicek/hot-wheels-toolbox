"""Jump 3 and the toy car as a MuJoCo model, in 3D with rigid bodies. Not a script, the others import it.

Units: mm, g, s. x = driving direction, 0 at the edge of the upper ramp. y = up. z = sideways: the tall side wall of the
lower road (20 mm) stands on the side of +z, the low one (9 mm) on the side of -z. The toy is the mirror image of this.

The sizes are those of our written test case (../test_case.md): gap 60 mm, drop 31.7 mm. The drop measured later on
track A is 30.3 mm. Mass, centre of mass and inertia of the car were never measured. They are estimates.
use_car(number) takes one of the 14 cars that the 2D study chose because they match the films, with its own gap and drop,
and the measured side walls: the lower road of the toy begins as a funnel. The test case has straight channels.

Input    changes of SETTINGS as keywords, for example build(strip=12)
Output   build(): MuJoCo model and settings; start(): the car on the upper ramp, rolling
"""

import json
import math
from pathlib import Path

import mujoco
import numpy as np

# ---- the car: sizes in mm, x from the rear axle, y from the ground
MASS, WHEELBASE = 35.0, 43.5
COM_X, COM_Y = 22.0, 8.4  # centre of mass
GYRATION_PITCH, GYRATION_ROLL, GYRATION_YAW = 19.6, 9.0, 20.0  # radii of gyration
WHEEL_RADIUS, WHEEL_WIDTH, WHEEL_MASS = 5.4, 5.0, 1.0
WIDTH_OVER_WHEELS, BODY_WIDTH = 32.0, 27.0
WHEEL_Z = WIDTH_OVER_WHEELS / 2 - WHEEL_WIDTH / 2
# side view of the body, cut into two convex parts at the corner between bonnet and windscreen
BODY_LOWER = [(-13, 6), (-7, 3.2), (50, 3.2), (59, 5.7), (59, 9.7), (44.5, 13.7), (-13, 14)]
BODY_UPPER = [(-13, 14), (44.5, 13.7), (28.7, 20), (4.4, 20)]

# ---- jump 3: sizes in mm
RAMP_HEIGHT = 265.0  # road surface of the upper ramp just before its edge
GAP, DROP = 60.0, 31.7
EDGE = [(-1.5, 265.03), (-0.6, 264.77), (0, 264.18)]  # the slightly rounded edge of the ramp

# half the width of the road at the height of the wheels, in rows: x, towards the tall wall, towards the low wall.
# The toy, read off the clean 3D model of track A. x counts from the edge of each road. Behind the funnel the real
# road bends to the side of the low wall, here it goes on straight
TOY_RAMP = [(-160, 18.3, 18.3), (-60, 18.3, 18.3), (0, 16.8, 16.8)]
TOY_LANDING = [(0, 29.5, 33.4), (20, 28.8, 33.2), (40, 26.8, 32.4), (55, 24.8, 31.7), (420, 24.8, 31.7)]

GRAVITY = 9810.0
RAMP_SLOPE = 0.02  # the upper ramp falls by 0.02 mm per mm
START_X = -12.0  # front axle at the start

SETTINGS = dict(
    time_step=1e-5,  # s; simulate_jumps.py uses 2e-5
    # a contact is a stiff damped spring: it lasts about 0.3 ms and gives back 0.40 of the speed
    contact_rate=1.0e4,  # 1/s, natural frequency
    contact_damping=0.35,  # damping ratio
    contact_impedance=0.95,  # MuJoCo's hardness of a contact, 1 = hard
    body_friction=0.35,
    wheel_friction=0.40,  # sideways; forwards the wheel rolls
    rolling_resistance=0.03,  # share of the load on the wheel
    # a thin strip on the lower road that sticks out into the gap; length over the gap in mm, None = no strip
    strip=None,
    strip_width=32.0,
    strip_thickness=0.8,
    strip_offset=0.0,  # mm sideways
    strip_turn=0.0,  # degrees about the vertical
    strip_end=120.0,  # x where the strip ends
    ramp_offset=0.0,  # mm, upper ramp shifted sideways against the lower road
    steer=0.0,  # degrees; positive: the front wheels steer towards +z
    lift=0.0,  # mm; one front wheel sits too high, as on a bent axle
    lift_side=+1,  # which one, +1 = the wheel at +z
    planar=False,  # True: the car moves only in the x-y plane, to compare with the 2D engines
    walls=True,  # side walls of both roads
    toy_walls=False,  # True: as wide as on the toy, see TOY_RAMP and TOY_LANDING; False: the channels of the test case
    plate=False,  # True: a test scene with one large plate at y = 0 instead of the track
    plate_slope=0.0,
)


def use_car(number):
    """From now on car and jump of set `number` (1 to 14) of the 2D study instead of those of the test case.

    Call it before the first jump, and in every process. Mass, wheel width and the turning about the other two axes
    are not part of a 2D set and stay as they are. The damping of the set is not used, contact_damping stays the same.
    How wide car and road are does not matter in 2D, so here they get the measured values. Returns the settings that
    belong to the set."""
    global WHEELBASE, COM_X, COM_Y, GYRATION_PITCH, GYRATION_YAW, WHEEL_RADIUS, BODY_LOWER, BODY_UPPER, GAP, DROP, EDGE
    global WIDTH_OVER_WHEELS, BODY_WIDTH, WHEEL_Z
    file = Path(__file__).resolve().parents[1] / "jump_2d" / "results" / "chosen_sets.json"
    car = json.loads(file.read_text())[number - 1]["set"]
    WHEELBASE, WHEEL_RADIUS = car["wheelbase"], car["wheel_radius"]
    COM_X, COM_Y = car["com_share"] * WHEELBASE, car["com_height"]
    GYRATION_PITCH, GYRATION_YAW = car["gyration_radius"], car["gyration_radius"] + 0.4
    # the same side view as makeCar() in ../jump_2d/track_and_car.js, cut into two parts
    nose = WHEELBASE + car["front_overhang"]
    tail, belly, bonnet = nose - car["length"], car["belly_height"], (WHEELBASE + 1, car["nose_height"] + 8)
    BODY_LOWER = [(tail, car["tail_height"]), (tail + 6, belly), (nose - car["nose_length"], belly)]
    BODY_LOWER += [(nose, car["nose_height"]), (nose, car["nose_height"] + 4), bonnet, (tail, 14)]
    BODY_UPPER = [(tail, 14), bonnet, (0.66 * WHEELBASE, car["roof_height"]), (0.1 * WHEELBASE, car["roof_height"])]
    GAP, DROP, r = car["gap"], car["drop"], car["edge_rounding"]
    EDGE = [(-r, ramp_height(-r)), (-0.4 * r, ramp_height(-0.4 * r) - 0.16 * r), (0, RAMP_HEIGHT - 0.55 * r)]
    WIDTH_OVER_WHEELS, BODY_WIDTH = 30.8, 29.4  # measured, see code/measure/car/car_numbers.py
    WHEEL_Z = WIDTH_OVER_WHEELS / 2 - WHEEL_WIDTH / 2
    return dict(body_friction=car["body_friction"], rolling_resistance=car["rolling_resistance"], toy_walls=True)


def ramp_height(x):
    return RAMP_HEIGHT - RAMP_SLOPE * x


def prism(outline, z0, z1, turn=None):
    """corners of a solid: side view (x, y) stretched from z0 to z1; turn = (angle, x, z): turned about the vertical"""
    v = np.array([(x, y, z) for z in (z0, z1) for x, y in outline], float)
    if turn:
        a, xc, zc = turn
        c, s = math.cos(a), math.sin(a)
        x, z = v[:, 0] - xc, v[:, 2] - zc
        v[:, 0], v[:, 2] = xc + c * x - s * z, zc + s * x + c * z  # a > 0 turns the front end towards +z
    return v


def wall(side, table, from_x, bottom, top):
    """The side wall of a road, 2 mm thick, as one block for every piece of the table. side: +1 or -1; from_x: where the
    road begins; bottom and top: functions of x"""
    for (x0, *widths0), (x1, *widths1) in zip(table, table[1:]):
        z0, z1 = widths0[side < 0], widths1[side < 0]
        places = [(from_x + x0, z0), (from_x + x0, z0 + 2), (from_x + x1, z1), (from_x + x1, z1 + 2)]
        yield np.array([(x, y(x), side * z) for x, z in places for y in (bottom, top)], float)


def mesh_text(name, corners):
    numbers = " ".join(f"{c:.12g}" for c in corners.ravel())
    return f'<mesh name="{name}" vertex="{numbers}" inertia="convex"/>'


def track_shapes(p):
    """the convex blocks of the track: name, corners, colour and the direction of its edges across the road"""
    shapes = []

    def add(name, corners, colour, along=(0.0, 0.0, 1.0)):
        shapes.append((name, corners, colour, along))

    if p["plate"]:
        s = p["plate_slope"]
        side = [(-300, 300 * s), (1500, -1500 * s), (1500, -1500 * s - 30), (-300, 300 * s - 30)]
        add("plate", prism(side, -100, 100), ".5 .6 .8 1")
        return shapes

    blue, blue_glass, orange, orange_glass = ".35 .5 .85 1", ".35 .5 .85 .35", ".9 .5 .2 1", ".9 .5 .2 .35"

    # upper ramp with a slightly rounded edge, the side walls are 8 mm high
    dz = p["ramp_offset"]
    side = [(-160, 268.2), *EDGE, (0, 262.0), (-160, 265.2)]
    toy = p["toy_walls"]
    add("ramp", prism(side, dz - 21, dz + 21), blue)
    if p["walls"] and toy:
        for sign, name in ((1, "rwR"), (-1, "rwL")):
            pieces = wall(sign, TOY_RAMP, 0, lambda x: ramp_height(x) - 3, lambda x: ramp_height(x) + 8)
            for i, corners in enumerate(pieces, 1):
                add(f"{name}{i}", corners + [0, 0, dz], blue_glass, along=(0.0, 0.0, 0.0))
    elif p["walls"]:
        for sign, name in ((1, "rwR"), (-1, "rwL")):
            a, b = sorted((dz + sign * 19, dz + sign * 21))
            add(name, prism([(-160, 268.2 + 8), (0, 265 + 8), (0, 262.0), (-160, 265.2)], a, b), blue_glass)

    # lower road, 3 mm thick, square front end behind the gap, steeper behind x = 260
    y = RAMP_HEIGHT - DROP
    bend, end = (260, y - 2), (480, y - 13)
    low, tall = (-36, 32) if toy else (-21, 21)
    add("road1", prism([(GAP, y), bend, (260, y - 5), (GAP, y - 3)], low, tall), orange)
    add("road2", prism([bend, end, (480, y - 16), (260, y - 5)], low, tall), orange)
    if p["walls"] and toy:

        def road(x):
            return float(np.interp(x, [GAP, 260, 480], [y, y - 2, y - 13]))

        table = [row for row in TOY_LANDING if GAP + row[0] < 260]
        table += [(x - GAP, *TOY_LANDING[-1][1:]) for x in (260, 480)]
        for sign, name, h in ((1, "lwR", 20.0), (-1, "lwL", 9.0)):
            for i, corners in enumerate(wall(sign, table, GAP, lambda x: road(x) - 3, lambda x: road(x) + h), 1):
                add(f"{name}{i}", corners, orange_glass, along=(0.0, 0.0, 0.0))
    elif p["walls"]:
        for sign, name, h in ((1, "lwR", 20.0), (-1, "lwL", 9.0)):
            a, b = sorted((sign * 19, sign * 21))
            front = [(GAP, y + h), (260, y - 2 + h), (260, y - 5), (GAP, y - 3)]
            rear = [(260, y - 2 + h), (480, y - 13 + h), (480, y - 16), (260, y - 5)]
            add(name + "1", prism(front, a, b), orange_glass)
            add(name + "2", prism(rear, a, b), orange_glass)

    if p["strip"] is not None:
        t, w, offset, angle = p["strip_thickness"], p["strip_width"], p["strip_offset"], math.radians(p["strip_turn"])
        xa, xb = GAP - p["strip"], p["strip_end"]
        ya, yb = y + t - 0.01 * (xa - GAP), y + t - 0.01 * (xb - GAP)  # top face, parallel to the road
        turn = (angle, (xa + xb) / 2, offset) if angle else None
        corners = prism([(xa, ya), (xb, yb), (xb, yb - t), (xa, ya - t)], offset - w / 2, offset + w / 2, turn)
        add("strip", corners, ".95 .9 .2 1", along=(-math.sin(angle), 0.0, math.cos(angle)))
    return shapes


def track_text(p):
    """meshes and geoms of the track. Every geom carries five numbers for stepper.c: the direction of its edges across
    the road, and from where to where they reach in this direction"""
    meshes, geoms = [], []
    for name, corners, colour, along in track_shapes(p):
        reach = corners @ np.array(along)
        user = f"{along[0]:.12g} {along[1]:.12g} {along[2]:.12g} {reach.min():.12g} {reach.max():.12g}"
        meshes.append(mesh_text(name, corners))
        geoms.append(f'<geom name="{name}" class="track" type="mesh" mesh="{name}" rgba="{colour}" user="{user}"/>')
    return meshes, geoms


def car_text(p):
    """meshes and body of the car. Its origin is the centre of mass of the whole car. MuJoCo wants mass and inertia of
    the body without the wheels, so the share of the four wheels is taken off."""
    m, r = WHEEL_MASS, WHEEL_RADIUS
    rear, front, down = -COM_X, WHEELBASE - COM_X, r - COM_Y  # axles, seen from the centre of mass
    mb = MASS - 4 * m
    bx = (MASS * COM_X - 2 * m * WHEELBASE) / mb - COM_X
    by = (MASS * COM_Y - 4 * m * r) / mb - COM_Y
    disc_across = m * (3 * r**2 + WHEEL_WIDTH**2) / 12.0  # inertia of a wheel about a line across its axis
    disc_spin = 0.5 * m * r**2
    rear2, front2 = 2 * m * (rear**2 + down**2), 2 * m * (front**2 + down**2)
    pitch = MASS * GYRATION_PITCH**2 - mb * (bx * bx + by * by) - rear2 - front2  # wheels spin freely: no disc_spin
    roll = MASS * GYRATION_ROLL**2 - mb * by * by - 4 * m * (down**2 + WHEEL_Z**2) - 4 * disc_across
    rear2, front2 = 2 * m * (rear**2 + WHEEL_Z**2), 2 * m * (front**2 + WHEEL_Z**2)
    yaw = MASS * GYRATION_YAW**2 - mb * bx * bx - rear2 - front2 - 4 * disc_across

    meshes = []
    for name, outline in (("body_lo", BODY_LOWER), ("body_up", BODY_UPPER)):
        side = [(x - COM_X, y - COM_Y) for x, y in outline]
        meshes.append(mesh_text(name, prism(side, -BODY_WIDTH / 2, BODY_WIDTH / 2)))

    wheels = ""
    for axle, x, steer in (("r", rear, 0.0), ("f", front, p["steer"])):
        for sign, side in ((1, "R"), (-1, "L")):
            y = down + (p["lift"] if (axle == "f" and sign == p["lift_side"]) else 0.0)
            a = -math.radians(steer)
            turn = f"{math.cos(a / 2):.15g} 0 {math.sin(a / 2):.15g} 0"
            inertia = f"{disc_across:.12g} {disc_across:.12g} {disc_spin:.12g}"
            wheels += (
                f'<body name="w{axle}{side}" pos="{x:.12g} {y:.12g} {sign * WHEEL_Z:.12g}" quat="{turn}">'
                f'<joint name="j{axle}{side}" type="hinge" axis="0 0 1" damping="0"/>'
                f'<inertial pos="0 0 0" mass="{m}" diaginertia="{inertia}"/>'
                f'<geom name="w{axle}{side}" class="wheel" type="cylinder" size="{r} {WHEEL_WIDTH / 2}"'
                f' rgba=".15 .15 .15 1"/></body>\n'
            )
    if p["planar"]:
        joints = (
            '<joint name="px" type="slide" axis="1 0 0"/><joint name="py" type="slide" axis="0 1 0"/>'
            '<joint name="pz" type="hinge" axis="0 0 1"/>'
        )
    else:
        joints = '<freejoint name="car"/>'
    body = f"""<body name="car" pos="0 0 0">
{joints}
<inertial pos="{bx:.12g} {by:.12g} 0" mass="{mb:.12g}" diaginertia="{roll:.12g} {yaw:.12g} {pitch:.12g}"/>
<geom name="body_lo" class="bodyg" type="mesh" mesh="body_lo" rgba=".85 .15 .15 1"/>
<geom name="body_up" class="bodyg" type="mesh" mesh="body_up" rgba=".95 .45 .45 1"/>
{wheels}</body>"""
    return meshes, body


def model_text(**changes):
    """the whole model as MuJoCo XML, and the complete settings"""
    unknown = set(changes) - set(SETTINGS)
    if unknown:
        raise KeyError(f"unknown settings: {sorted(unknown)}. Known: {sorted(SETTINGS)}")
    p = {**SETTINGS, **changes, "wheel_radius": WHEEL_RADIUS}
    track_meshes, track = track_text(p)
    car_meshes, car = car_text(p)
    meshes, geoms = "\n".join(track_meshes + car_meshes), "\n".join(track)
    # negative numbers: MuJoCo takes stiffness and damping directly
    rate = p["contact_rate"]
    contact = f'solref="{-rate * rate:.10g} {-2 * p["contact_damping"] * rate:.10g}"'
    contact += f' solimp="{p["contact_impedance"]} {p["contact_impedance"]} 0.001 0.5 1"'
    # friction of a wheel: sideways, turning, rolling. With condim 3 only the first counts, stepper.c does the rolling
    wheel_friction = f"{p['wheel_friction']} 0.01 {p['rolling_resistance'] * WHEEL_RADIUS}"
    text = f"""<mujoco model="car3d">
<compiler angle="radian" autolimits="true" boundmass="0" boundinertia="0"/>
<size nuser_geom="5"/>
<option timestep="{p["time_step"]}" gravity="0 {-GRAVITY} 0" integrator="implicitfast" cone="elliptic" impratio="10.0"
 solver="Newton" iterations="20" tolerance="1e-08" ls_iterations="50" ccd_iterations="100" ccd_tolerance="1e-9">
 <flag diagexact="enable" warmstart="enable" island="disable"/></option>
<statistic center="60 245 0" extent="200" meansize="5" meanmass="5"/>
<visual><global offwidth="1600" offheight="1000"/><map znear="0.01" zfar="50"/>\
<headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>
<default>
 <default class="track"><geom contype="1" conaffinity="2" condim="3" friction="0 0 0" priority="0" {contact}/></default>
 <default class="bodyg"><geom contype="2" conaffinity="1" condim="3" friction="{p["body_friction"]} 0 0" priority="1" \
{contact} mass="0"/></default>
 <default class="wheel"><geom contype="2" conaffinity="1" condim="3" friction="{wheel_friction}" priority="1" \
{contact} mass="0"/></default>
</default>
<asset>
{meshes}
</asset>
<worldbody>
{geoms}

{car}
</worldbody>
</mujoco>"""
    return text, p


def build(**changes):
    text, p = model_text(**changes)
    return mujoco.MjModel.from_xml_string(text), p


def turned(a, b):
    """product of two quaternions: first b, then a"""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.array(a, float), np.array(b, float))
    return out


def start(model, p, speed, offset=0.0, heading=0.0, sideways_speed=0.0):
    """The car on the upper ramp, both axles on the road, front axle at START_X, rolling with speed (mm/s).

    offset: mm sideways; heading: degrees, positive = nose towards the tall wall, the car also moves in this direction;
    sideways_speed: mm/s on top of it."""
    data = mujoco.MjData(model)
    k = math.hypot(1, RAMP_SLOPE)
    along, normal = np.array([1, -RAMP_SLOPE, 0]) / k, np.array([RAMP_SLOPE, 1, 0]) / k
    x = START_X - WHEEL_RADIUS * normal[0]
    ground = np.array([x, ramp_height(x), 0])
    centre = ground + COM_Y * normal - (WHEELBASE - COM_X) * along + np.array([0, 0, offset])
    a, b = -math.atan(RAMP_SLOPE), -math.radians(heading)
    attitude = turned([math.cos(a / 2), 0, 0, math.sin(a / 2)], [math.cos(b / 2), 0, math.sin(b / 2), 0])

    def joint(name):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return model.jnt_qposadr[j], model.jnt_dofadr[j]

    if p["planar"]:
        places = [speed * along[0], speed * along[1], 0]
        for name, place, velocity in zip(("px", "py", "pz"), (centre[0], centre[1], a), places):
            q, v = joint(name)
            data.qpos[q], data.qvel[v] = place, velocity
    else:
        q, v = joint("car")
        data.qpos[q : q + 3], data.qpos[q + 3 : q + 7] = centre, attitude
        axes = np.zeros(9)
        mujoco.mju_quat2Mat(axes, attitude)
        data.qvel[v : v + 3] = speed * axes.reshape(3, 3)[:, 0] + np.array([0, 0, sideways_speed])
    for name in ("jrR", "jrL", "jfR", "jfL"):
        data.qvel[joint(name)[1]] = -speed / WHEEL_RADIUS
    mujoco.mj_forward(model, data)
    return data
