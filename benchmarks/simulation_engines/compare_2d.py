# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5"]
# ///
"""The same jumps in three 2D programs: our two own engines and MuJoCo.

    uv run benchmarks/simulation_engines/compare_2d.py                      two variants, 1.5 minutes of computing time
    uv run benchmarks/simulation_engines/compare_2d.py --all --processes 4  all 21 variants, 15 minutes
    uv run benchmarks/simulation_engines/compare_2d.py --variants "gap 57" "strip 8"

    springs    code/simulate/jump_2d, JavaScript. It made the limits of the 14 sets and the maps
    impulses   code/simulate/jump_2d_check, C. Another author, another method, written from the test case only
    MuJoCo     mujoco_2d.py. Another program, only the friction is ours

Input    nothing. The track and the car are those of the written test case, code/simulate/test_case.md
Output   out/benchmarks/simulation_engines/letters_2d.csv and the same on the screen: for each variant and engine a
         letter for every speed from 600 to 1200 mm/s, every 10 mm/s (+ got past, s stuck, . fell)
Needs    a C compiler; Node.js 18 or newer for the engine "springs" (without it this engine is left out)
"""

import argparse
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

from letters import COLUMNS, SPEEDS, describe, differences, write_table
from mujoco_2d import REPO, letter
from jump import VARIANTS, letters, settings  # noqa: I001  (found through mujoco_2d)

QUICK = ["baseline", "strip 12"]


def letters_of_springs():
    """variant -> letters, from the first engine"""
    node = shutil.which("node")
    if not node:
        print("Node.js not found: the engine 'springs' is left out")
        return {}
    script = REPO / "code" / "simulate" / "jump_2d" / "test_case.js"
    text = subprocess.run([node, script], capture_output=True, text=True, check=True).stdout
    return {name.strip(): row for name, row in re.findall(r"^(.{25}) ([+s.]{61}) ", text, re.MULTILINE)}


def letter_of_mujoco(job):
    name, speed = job
    started = time.process_time()
    return letter(settings(**VARIANTS[name]), float(speed)), time.process_time() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=QUICK, metavar="NAME")
    parser.add_argument("--all", action="store_true", help="all 21 variants")
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args()
    names = list(VARIANTS) if options.all else options.variants

    springs = letters_of_springs()
    impulses = {name: letters(settings(**VARIANTS[name])) for name in names}
    jobs = [(name, v) for name in names for v in SPEEDS]
    found, seconds = "", 0.0
    with ProcessPoolExecutor(options.processes) as pool:
        for i, (c, used) in enumerate(pool.map(letter_of_mujoco, jobs, chunksize=4), start=1):
            found += c
            seconds += used
            if i % len(SPEEDS) == 0:
                print(f"MuJoCo: {i} of {len(jobs)} jumps", flush=True)
    n = len(SPEEDS)
    mujoco = {name: found[i * n : (i + 1) * n] for i, name in enumerate(names)}

    rows, total = [], {"springs": [0, 0], "impulses": [0, 0]}
    for name in names:
        print(f"\n{name}")
        for engine, answers in (("springs", springs), ("impulses", impulses), ("MuJoCo", mujoco)):
            if name not in answers:
                continue
            row = describe(answers[name])
            rows.append([name, engine, *row])
            print(f"  {engine:9s} {row[0]} limit {row[1]}, always past from {row[3]}")
            if engine != "MuJoCo":
                for k, d in enumerate(differences(answers[name], mujoco[name])):
                    total[engine][k] += d
    print()
    for engine, (differ, past) in total.items():
        if engine == "impulses" or springs:
            print(f"{engine} against MuJoCo: {differ} of {len(jobs)} jumps end differently, {past} in past / not past")
    print(f"MuJoCo used {seconds / len(jobs):.2f} s of computing time per jump")
    write_table("letters_2d.csv", ["variant", "engine", *COLUMNS], rows)


if __name__ == "__main__":
    main()
