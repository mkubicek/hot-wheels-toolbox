# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""How much computing time one jump takes in each engine.

    uv run benchmarks/simulation_engines/run_times.py

Every engine calculates a jump until it is decided: got past, stuck or fell. The number is the time of one processor
core, not the time on the clock. The two own 2D engines are timed with all 1,281 jumps of the test case, the slower ones
with 13 speeds from 600 to 1200 mm/s. All cars start exactly in the middle, except in the line "random launch errors".

Input    nothing
Output   out/benchmarks/simulation_engines/run_times.csv: engine, time step, jumps, milliseconds per jump
Needs    a C compiler; Node.js 18 or newer for the engine "springs" (without it this engine is left out)
Time     about 1 minute
"""

import resource
import shutil
import subprocess
import sys
import time

from letters import SPEEDS, write_table
from mujoco_2d import REPO, letter
from jump import VARIANTS, letters, settings  # noqa: I001  (found through mujoco_2d)

sys.path.insert(0, str(REPO / "code" / "simulate" / "jump_3d"))
from one_jump import one_jump  # noqa: E402
from simulate_jumps import launch_errors  # noqa: E402

FEW = SPEEDS[::5]


def timed(work, jobs):
    """milliseconds per job. The first job runs once before the clock starts, because it builds the model"""
    work(jobs[0])
    started = time.process_time()
    for job in jobs:
        work(job)
    return 1000 * (time.process_time() - started) / len(jobs)


def main():
    rows = []

    def add(engine, step_ms, jumps, ms):
        rows.append([engine, step_ms, jumps, f"{ms:.3g}"])
        print(f"{engine:42s} step {step_ms} ms {jumps:5d} jumps {ms:8.1f} ms per jump", flush=True)

    all_jumps = len(VARIANTS) * len(SPEEDS)
    if node := shutil.which("node"):
        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
        subprocess.run([node, REPO / "code" / "simulate" / "jump_2d" / "test_case.js"], capture_output=True, check=True)
        used = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before
        add("2D, own engine with springs (JavaScript)", 0.04, all_jumps, 1000 * used / all_jumps)
    cases = [settings(**change) for change in VARIANTS.values()]
    add("2D, own engine with impulses (C)", 0.01, all_jumps, timed(letters, cases) / len(SPEEDS))
    p = settings()
    add("2D, MuJoCo, friction added in Python", 0.004, len(FEW), timed(lambda v: letter(p, float(v)), FEW))
    add("3D, MuJoCo, our friction in C", 0.02, len(FEW), timed(lambda v: one_jump(v, time_step=2e-5, every=10), FEW))
    add("3D, MuJoCo, our friction in C", 0.01, len(FEW), timed(one_jump, FEW))
    jobs = list(zip(FEW, launch_errors(len(FEW))))
    ms = timed(lambda job: one_jump(job[0], time_step=2e-5, every=10, **job[1]), jobs)
    add("the same with random launch errors", 0.02, len(FEW), ms)
    plain = dict(time_step=2e-5, every=10, exact_friction=False, friction_damping=0.0)
    add("3D, MuJoCo, its own friction", 0.02, len(FEW), timed(lambda v: one_jump(v, **plain), FEW))
    write_table("run_times.csv", ["engine", "time_step_ms", "jumps", "ms_per_jump"], rows)


if __name__ == "__main__":
    main()
