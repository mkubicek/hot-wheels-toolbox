# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""Why the 3D simulation does not use MuJoCo's own friction: a car that slides bounces back too fast.

    uv run benchmarks/simulation_engines/friction_rebound.py

The car drops on its four wheels with 600 mm/s and slides sideways at the same time. On a flat floor friction acts along
the floor. So it must not change how fast the car bounces up. MuJoCo solves friction and contact as one convex problem.
Then a sliding contact is pushed apart, and the faster it slides, the more.

Input    nothing
Output   out/benchmarks/simulation_engines/friction_rebound.csv: speed after / speed before the impact, for both laws
Time     about 5 s
"""

import sys
from pathlib import Path

from letters import write_table

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "simulate" / "jump_3d"))
from check_engine import rebound  # noqa: E402

IMPACT = 600.0  # mm/s
MUJOCO = dict(exact_friction=False, friction_damping=0.0)

if __name__ == "__main__":
    table = []
    print("sliding speed   MuJoCo's friction   our friction")
    for sliding in (0, 100, 300, 600, 1000, 1500):
        row = [sliding, f"{rebound(IMPACT, sliding, **MUJOCO):.3f}", f"{rebound(IMPACT, sliding):.3f}"]
        table.append(row)
        print(f"{row[0]:8d} mm/s {row[1]:>12s} {row[2]:>16s}")
    write_table(
        "friction_rebound.csv", ["sliding_speed_mm_s", "rebound_mujoco_friction", "rebound_our_friction"], table
    )
