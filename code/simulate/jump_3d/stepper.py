# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""Compiles stepper.c on this computer and calls it.

One command compiles it (a few seconds, needs a C compiler; on a Mac: xcode-select --install):

    uv run code/simulate/jump_3d/stepper.py

The other scripts do it by themselves if the library is missing or older than stepper.c.

The library is not linked against MuJoCo. It takes the functions from the copy of MuJoCo that is already loaded, so it
does not matter where uv keeps its packages.

Input    a MuJoCo model of track_and_car.py
Output   run(): the log of one jump, one row for every recorded step
"""

import ctypes
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
MUJOCO = Path(mujoco.__file__).parent
sys.path.insert(0, str(HERE.parent))
from compile_c import compiled  # noqa: E402

# columns of the log; three more follow: the turning rate in rad/s
TIME, X, Y, Z, QW, QX, QY, QZ, VX, VY, VZ = range(11)
LOG_COLUMNS = 14
WHY_STOPPED = ["not a number", "fell", "end of road", "time is up", "at rest", "rolls calmly", "log full"]


def library_path(force=False):
    return compiled(HERE / "stepper.c", f"mujoco-{mujoco.__version__}", MUJOCO / "include", force)


def load():
    for file in sorted(MUJOCO.glob("libmujoco.*")):
        ctypes.CDLL(str(file), mode=ctypes.RTLD_GLOBAL)  # makes the functions of MuJoCo visible to our library
    library = ctypes.CDLL(str(library_path()))
    numbers = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    pointer, whole = ctypes.c_void_p, ctypes.c_int
    # model, data, settings, every, log, rows, stop rules, why it stopped
    library.jump3d_run.argtypes = [pointer, pointer, numbers, whole, numbers, whole, numbers, ctypes.POINTER(whole)]
    library.jump3d_steps.argtypes = [pointer, pointer, numbers, whole]
    library.jump3d_counters.argtypes = [numbers]
    library.jump3d_two_point_edge.argtypes = [whole]
    library.jump3d_two_point_edge(1)
    return library


LIBRARY = load()


def solver_settings(settings, exact_friction=True, friction_damping=3e4, max_rounds=50, tolerance=1e-4):
    """the six numbers for stepper.c; friction_damping in 1/s"""
    roll_arm = settings["rolling_resistance"] * settings["wheel_radius"]
    spin_smooth = 2.0  # rad/s
    return np.array([roll_arm, spin_smooth, max_rounds, tolerance, exact_friction, friction_damping], float)


def run(model, data, settings, every=20, longest=2.5, end_of_road=440.0, lowest=150.0, rest=0.10, calm=0.030, **solver):
    """One jump until it is decided. Returns (log, number of the reason in WHY_STOPPED).

    every: record every n-th step; longest, rest, calm: seconds; end_of_road, lowest: mm, of the centre of mass.
    It stops when the car has not moved for the time rest, or has rolled calmly on the lower road for the time calm.
    """
    rows = min(200000, int(longest / model.opt.timestep / every) + 10)
    log = np.zeros((rows, LOG_COLUMNS))
    # slower than 3 mm/s = at rest; calm = turns slower than 2 rad/s, less than 20 mm/s across the road surface
    stop = np.array([lowest, end_of_road, longest, rest, 3.0, calm, 2.0, 20.0], float)
    why = ctypes.c_int(0)
    numbers = solver_settings(settings, **solver)
    n = LIBRARY.jump3d_run(model._address, data._address, numbers, every, log, rows, stop, ctypes.byref(why))
    return log[:n].copy(), why.value


def steps(model, data, settings, n, **solver):
    """n time steps without a log, for tests"""
    LIBRARY.jump3d_steps(model._address, data._address, solver_settings(settings, **solver), n)


def counters():
    """solver calls, time steps, steps without convergence, split wheel contacts since the last call"""
    out = np.zeros(4)
    LIBRARY.jump3d_counters(out)
    return dict(zip(("solver_calls", "steps", "not_converged", "split_contacts"), out.astype(int).tolist()))


if __name__ == "__main__":
    print("compiled:", library_path(force=True).relative_to(HERE))
