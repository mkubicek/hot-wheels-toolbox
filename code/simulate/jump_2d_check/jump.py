"""Jump 3 for the second 2D engine: track and car as in the written test case, one jump, a row of speeds. Not a script.

Units: mm, g, s. x forward, 0 = edge of the upper ramp; y up; pitch > 0 = nose up.

Input    changes of SETTINGS, for example settings(strip=12, body_friction=0.3)
Output   jump(): what happened, with times, places and angles. letters(): one letter per speed (+ past, s stuck, . fell)
Needs    a C compiler; engine.c is compiled by itself, see ../compile_c.py
Time     about 7 ms of computing time per jump
"""

import ctypes
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_double, c_int
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compile_c import compiled  # noqa: E402

SETTINGS = dict(
    # car: x from the rear axle, y from the ground
    mass=35.0,
    com_x=22.0,
    com_y=8.4,
    gyration_radius=19.6,
    wheelbase=43.5,
    wheel_radius=5.4,
    outline=[(-13, 6), (-7, 3.2), (50, 3.2), (59, 5.7), (59, 9.7), (44.5, 13.7), (28.7, 20), (4.4, 20), (-13, 14)],
    # contacts
    rolling_resistance=0.03,
    body_friction=0.35,
    bounce=0.4,  # share of the speed after an impact
    soft_speed=5.0,  # mm/s; slower impacts do not bounce
    # upper ramp and lower road: corner points of the road surface
    ramp=[(-160, 268.2), (-1.5, 265.03), (-0.6, 264.77), (0, 264.18)],
    ramp_longer=0.0,  # mm, with the same shape of the edge
    sharp_edge=False,
    gap=60.0,
    road_height=233.3,
    road_higher=0.0,
    road_slopes=[(260.0, 0.01), (480.0, 0.05)],  # up to this x with this slope
    road=None,  # or a list of points instead of the four lines above
    plate=3.0,  # thickness of the plastic
    strip=0.0,  # stiff strip on the lower road, sticks out into the gap by so many mm
    strip_thickness=0.8,
    strip_end=120.0,
    # start and calculation
    front_axle=-12.0,  # x at the start
    gravity=9810.0,
    time_step=1e-5,
    longest=3.0,
    lowest=150.0,
    fast_enough=250.0,
    calm_time=0.03,
    calm_gap=0.05,
)
SPEEDS = list(range(600, 1201, 10))  # mm/s
# the 21 variants of the written test case; the same names as in ../jump_2d/test_case.js
VARIANTS = {
    "baseline": {},
    "strip 5": dict(strip=5),
    "strip 8": dict(strip=8),
    "strip 10": dict(strip=10),
    "strip 12": dict(strip=12),
    "strip 15": dict(strip=15),
    "strip 20": dict(strip=20),
    "gap 57": dict(gap=57),
    "gap 63": dict(gap=63),
    "road 2.5 higher": dict(road_higher=2.5),
    "road 2.5 lower": dict(road_higher=-2.5),
    "sharp edge": dict(sharp_edge=True),
    "friction 0.15": dict(body_friction=0.15),
    "friction 0.5": dict(body_friction=0.5),
    "bounce 0.2": dict(bounce=0.2),
    "bounce 0.6": dict(bounce=0.6),
    "centre of mass 3 back": dict(com_x=19),
    "centre of mass 3 forward": dict(com_x=25),
    "wheelbase 41": dict(wheelbase=41, com_x=20.5),
    "wheelbase 46": dict(wheelbase=46, com_x=23),
    "upper ramp 5 longer": dict(ramp_longer=5),
}

# ---- the two structures of engine.c, in the same order
PIECES, CORNERS, WHEELS, COLUMNS = 4, 16, 2, 8


def doubles(names):
    return [(name, c_double) for name in names.split()]


def whole(names):
    return [(name, c_int) for name in names.split()]


class EngineSettings(ctypes.Structure):
    _fields_ = [
        *doubles("mass inertia com_x com_y gravity"),
        ("wheel_x", c_double * WHEELS),
        *doubles("wheel_y wheel_radius"),
        ("body_x", c_double * CORNERS),
        ("body_y", c_double * CORNERS),
        *doubles("bounce body_friction rolling_resistance soft_speed"),
        ("x", (c_double * CORNERS) * PIECES),
        ("y", (c_double * CORNERS) * PIECES),
        *doubles("time_step longest start_x start_y start_pitch start_vx start_vy start_turning"),
        *doubles("lowest fast_enough end_of_road calm_time calm_gap"),
        *whole("body_corners pieces"),
        ("corners", c_int * PIECES),
        ("is_lower", c_int * PIECES),
        *whole("wheels record_every record_rows keep_running"),
    ]


class EngineResult(ctypes.Structure):
    _fields_ = [
        *doubles("end_time end_x end_y end_pitch end_vx touch_time touch_x touch_pitch leave_time leave_pitch"),
        *doubles("leave_turning lowest_pitch calm_speed energy_gain"),
        *whole("outcome touch_kind body_on_ramp rows"),
    ]


def load():
    library = ctypes.CDLL(str(compiled(HERE / "engine.c")))
    sizes = (c_int * 2)()
    library.sizes(sizes)
    if list(sizes) != [ctypes.sizeof(EngineSettings), ctypes.sizeof(EngineResult)]:
        raise RuntimeError("engine.c and jump.py do not describe the same structures")
    library.jump2d.argtypes = [ctypes.POINTER(EngineSettings), ctypes.POINTER(EngineResult), ctypes.c_void_p]
    library.jump2d.restype = None
    return library


ENGINE = load()


# ---- track and car
def settings(**changes):
    unknown = set(changes) - set(SETTINGS)
    if unknown:
        raise KeyError(f"unknown settings: {sorted(unknown)}. Known: {sorted(SETTINGS)}")
    return {**SETTINGS, **changes}


def slope(a, b):
    return (b[1] - a[1]) / (b[0] - a[0])


def ramp_surface(p):
    points = [tuple(map(float, q)) for q in p["ramp"]]
    s = slope(points[0], points[1])
    if p["sharp_edge"]:
        end = points[-1][0]
        points = [points[0], (end, points[0][1] + s * (end - points[0][0]))]
    if p["ramp_longer"]:
        e = p["ramp_longer"]
        points = points[:1] + [(x + e, y + s * e) for x, y in points[1:]]
    return points


def road_surface(p):
    if p["road"]:
        return [(float(x), float(y) + p["road_higher"]) for x, y in p["road"]]
    x, y = p["gap"], p["road_height"] + p["road_higher"]
    points = [(x, y)]
    for end, falls in p["road_slopes"]:
        y -= falls * (end - x)
        x = end
        points.append((x, y))
    return points


def track_pieces(p):
    """list of (corners counter-clockwise, belongs to the lower road)"""
    ramp, road, thick = ramp_surface(p), road_surface(p), p["plate"]
    # the lower face of the ramp is straight, also under the rounded edge
    end = ramp[-1][0]
    ramp_below = [(ramp[0][0], ramp[0][1] - thick), (end, ramp[0][1] + slope(*ramp[:2]) * (end - ramp[0][0]) - thick)]
    pieces = [(ramp_below + ramp[::-1], 0), ([(x, y - thick) for x, y in road] + road[::-1], 1)]
    if p["strip"] > 0:
        (x0, y0), s = road[0], slope(road[0], road[1])
        front, back, t = x0 - p["strip"], p["strip_end"], p["strip_thickness"]
        y_front, y_back = y0 + s * (front - x0), y0 + s * (back - x0)
        pieces.append(([(front, y_front), (back, y_back), (back, y_back + t), (front, y_front + t)], 1))
    return pieces


def axle_height(surface, x, r):
    """height of the axle of a wheel (radius r) that rests on a road surface, axle at x"""
    best = -1e9
    for (xa, ya), (xb, yb) in zip(surface[:-1], surface[1:]):
        length = math.hypot(xb - xa, yb - ya)
        ex, ey = (xb - xa) / length, (yb - ya) / length
        t = (x + r * ey - xa) / ex if abs(ex) > 1e-9 else -1
        if 0 <= t <= length:
            best = max(best, ya + t * ey + r * ex)
    for xa, ya in surface:
        if abs(x - xa) < r:
            best = max(best, ya + math.sqrt(r * r - (x - xa) ** 2))
    return best


def start_pose(p):
    """centre of mass and pitch with both wheels on the ramp"""
    ramp, r, wheelbase, front_x = ramp_surface(p), p["wheel_radius"], p["wheelbase"], p["front_axle"]
    front_y = axle_height(ramp, front_x, r)
    pitch = math.atan2(ramp[1][1] - ramp[0][1], ramp[1][0] - ramp[0][0])
    for _ in range(50):
        rear_x = front_x - wheelbase * math.cos(pitch)
        pitch = math.asin((front_y - axle_height(ramp, rear_x, r)) / wheelbase)
    c, s = math.cos(pitch), math.sin(pitch)
    rear_x, rear_y = front_x - wheelbase * c, front_y - wheelbase * s
    u, w = p["com_x"], p["com_y"] - r
    return rear_x + c * u - s * w, rear_y + s * u + c * w, pitch


def for_engine(p, speed):
    """everything engine.c wants, for a start with speed (mm/s) along the ramp"""
    e = EngineSettings()
    for name in "mass com_x com_y gravity wheel_radius bounce body_friction rolling_resistance soft_speed".split():
        setattr(e, name, p[name])
    for name in "time_step longest lowest fast_enough calm_time calm_gap".split():
        setattr(e, name, p[name])
    e.inertia = p["mass"] * p["gyration_radius"] ** 2
    e.wheels, e.wheel_y = WHEELS, p["wheel_radius"]
    e.wheel_x[0], e.wheel_x[1] = 0.0, p["wheelbase"]
    e.body_corners = len(p["outline"])
    for i, (x, y) in enumerate(p["outline"]):
        e.body_x[i], e.body_y[i] = x, y
    pieces = track_pieces(p)
    e.pieces = len(pieces)
    for k, (corners, is_lower) in enumerate(pieces):
        e.corners[k], e.is_lower[k] = len(corners), is_lower
        for i, (x, y) in enumerate(corners):
            e.x[k][i], e.y[k][i] = x, y
    e.start_x, e.start_y, e.start_pitch = start_pose(p)
    e.start_vx, e.start_vy = speed * math.cos(e.start_pitch), speed * math.sin(e.start_pitch)
    e.end_of_road = road_surface(p)[-1][0] - 15
    return e


# ---- jumps
def run(engine_settings, record_every=0):
    """returns the result, and the log if record_every > 0: time, x, y, pitch, vx, vy, turning, energy"""
    e, result = engine_settings, EngineResult()
    rows = int(e.longest / e.time_step / record_every) + 2 if record_every else 0
    log = np.zeros((rows, COLUMNS))
    e.record_every, e.record_rows = record_every, rows
    ENGINE.jump2d(ctypes.byref(e), ctypes.byref(result), log.ctypes.data)
    return result, log[: result.rows]


def nose_passes_edge(e):
    """time at which the foremost point of the body passes x = 0, at the speed of the start"""
    c, s = math.cos(e.start_pitch), math.sin(e.start_pitch)
    corners = zip(e.body_x[: e.body_corners], e.body_y[: e.body_corners])
    nose = max(e.start_x + c * (x - e.com_x) - s * (y - e.com_y) for x, y in corners)
    return -nose / e.start_vx


def jump(p, speed, record_every=0):
    e = for_engine(p, speed)
    result, log = run(e, record_every)
    answer = SimpleNamespace(**{name: getattr(result, name) for name, _ in EngineResult._fields_})
    answer.letter = "+s."[result.outcome]
    answer.nose_passes_edge = nose_passes_edge(e)
    answer.log = log
    return answer


def letters(p, speeds=SPEEDS, threads=2):
    with ThreadPoolExecutor(threads) as pool:
        return "".join(pool.map(lambda v: jump(p, float(v)).letter, speeds))


def limit_speed(text, speeds=SPEEDS):
    """the speed that separates failing from passing with the fewest wrong letters (mean of equally good ones), and
    the number of wrong letters"""
    half = (speeds[1] - speeds[0]) / 2
    places = [speeds[0] - half] + [v + half for v in speeds]
    wrong = [sum((v < place) == (c == "+") for v, c in zip(speeds, text)) for place in places]
    best = [place for place, w in zip(places, wrong) if w == min(wrong)]
    return sum(best) / len(best), min(wrong)
