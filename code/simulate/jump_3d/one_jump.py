"""One jump in 3D: from a speed and small launch errors to "got past", "stuck" or "fell". Not a script.

Input    speed in mm/s, and as keywords
         launch errors     offset (mm), heading (degrees), sideways_speed (mm/s), see track_and_car.start()
         track and car     every entry of track_and_car.SETTINGS, for example steer=0.4 or strip=12
         calculation       every, calm, exact_friction and so on, see stepper.run()
Output   one_jump(): result, how it failed, some numbers of the last moment
         outcome_strings(): one letter per speed: + got past, s stuck, . fell

Computing time with time_step=2e-5: less than 0.1 s for a car that starts exactly in the middle, 0.1 to 0.3 s with
launch errors, because sliding along a wall is more work. Twice as long with the finer default 1e-5.
"""

import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # we run several processes, each with one thread

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import stepper  # noqa: E402
import track_and_car as scene  # noqa: E402
from stepper import QW, QZ, TIME, VX, X, Z  # noqa: E402

LAUNCH = ("offset", "heading", "sideways_speed")
CALCULATION = ("every", "longest", "end_of_road", "lowest", "rest", "calm")
CALCULATION += ("exact_friction", "friction_damping", "max_rounds", "tolerance")
LETTER = {"got past": "+", "stuck": "s", "fell": ".", "error": "?"}

FAST_ENOUGH = 250.0  # mm/s. A slower car behind the gap counts as stuck
SPEEDS = np.arange(600, 1201, 10)  # mm/s, the usual row of speeds for one case

_models = {}


def model_for(changes):
    """models are kept, because building one takes longer than a short jump"""
    key = json.dumps(changes, sort_keys=True)
    if key not in _models:
        if len(_models) > 20:
            _models.clear()
        _models[key] = scene.build(**changes)
    return _models[key]


def judge(log, why):
    """result and way of failing of a finished jump, from its log and the reason why the calculation stopped"""
    time = log[:, TIME]
    x, y, z = log[-1, X : Z + 1]
    qw, qx, qy, qz = log[-1, QW : QZ + 1]
    upright = 1 - 2 * (qx**2 + qz**2)  # 1 = on its wheels, -1 = on its roof
    nose = 1 - 2 * (qy**2 + qz**2), 2 * (qx * qz - qw * qy)  # x and z of the car's long axis
    rear_axle = x - scene.COM_X * nose[0] + (scene.WHEEL_RADIUS - scene.COM_Y) * (2 * (qx * qy - qw * qz))
    rows = max(1, round(0.01 / (time[1] - time[0])))
    speed = float(np.mean(log[-rows:, VX]))  # over the last 10 ms
    if stepper.WHY_STOPPED[why] == "fell":
        result, how = "fell", "fell down"
    elif upright < 0.5:
        result, how = "fell", "on its roof or side"
    elif x < 0:
        result, how = "stuck", "still on the upper ramp"
    elif speed > FAST_ENOUGH and rear_axle > scene.GAP:
        result, how = "got past", ""
    elif rear_axle > scene.GAP + 2:
        result, how = "stuck", "too slow behind the gap"
    else:
        result, how = "stuck", "rear wheels hang in the gap"
    return dict(
        result=result,
        how_it_failed=how,
        stopped=stepper.WHY_STOPPED[why],
        time_s=float(time[-1]),
        position=[round(float(c), 2) for c in (x, y, z)],
        rear_axle=round(float(rear_axle), 1),
        upright=round(float(upright), 3),
        heading=round(math.degrees(math.atan2(nose[1], nose[0])), 2),
        speed=round(speed, 1),
    )


def simulate(speed, **changes):
    """one jump; returns (what judge() says, log)"""
    launch = {k: v for k, v in changes.items() if k in LAUNCH}
    calculation = {k: v for k, v in changes.items() if k in CALCULATION}
    track_and_car = {k: v for k, v in changes.items() if k not in LAUNCH and k not in CALCULATION}
    model, settings = model_for(track_and_car)
    data = scene.start(model, settings, float(speed), **launch)
    log, why = stepper.run(model, data, settings, **calculation)
    return judge(log, why), log


def one_jump(speed, **changes):
    return simulate(speed, **changes)[0]


def _job(job):
    speed, changes = job
    return LETTER[one_jump(speed, **changes)["result"]]


def outcome_strings(cases, speeds=SPEEDS, processes=2):
    """cases: name -> changes. Returns name -> one letter per speed"""
    jobs = [(int(v), changes) for changes in cases.values() for v in speeds]
    with ProcessPoolExecutor(processes) as pool:
        letters = "".join(pool.map(_job, jobs, chunksize=4))
    n = len(speeds)
    return {name: letters[i * n : (i + 1) * n] for i, name in enumerate(cases)}


def limit_speed(letters, speeds=SPEEDS):
    """The speed that separates failing from passing with the fewest wrong letters, and how many are wrong.

    Several places are often equally good. Then it is the mean of them."""
    passed = np.array([c == "+" for c in letters])
    places = np.concatenate([[speeds[0] - 5], np.asarray(speeds) + 5.0])
    wrong = np.array([passed[:i].sum() + (~passed[i:]).sum() for i in range(len(speeds) + 1)])
    return float(np.mean(places[wrong == wrong.min()])), int(wrong.min())


def always_past_from(letters, speeds=SPEEDS):
    """from this speed on every jump got past"""
    failed = [i for i, c in enumerate(letters) if c != "+"]
    return speeds[failed[-1]] + 5 if failed else speeds[0] - 5
