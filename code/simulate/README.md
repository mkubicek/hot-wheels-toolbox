# Simulation of jump 3

How fast must the car be to get over the gap at jump 3, and what would help it? These programs calculated the numbers of [docs/RESULTS.md](../../docs/RESULTS.md), section 3, and the 1,000 jumps in [data/](../../data/).

The simulation cannot confirm the films. The films were used to choose its numbers. It can say how the needed speed moves when something is changed.

Everything here runs with the data in this repository.

| Folder | What it is |
|---|---|
| [`jump_2d/`](jump_2d/) | our first engine: the jump from the side, in JavaScript. Random sets, the 14 chosen sets, the maps |
| [`jump_2d_check/`](jump_2d_check/) | a second engine for the same task, in C and Python. Another author, another method |
| [`jump_3d/`](jump_3d/) | the jump in 3D: MuJoCo with our own contact law in C. The 1,000 jumps, with one of the 14 cars and the side walls of the toy |
| [`what_if/`](what_if/) | the way through the upper bend plus the jump: what would help the car on track A |
| [`test_case.md`](test_case.md) | the task in words that both checking engines were written from |

A comparison of the engines is in [`benchmarks/simulation_engines/`](../../benchmarks/simulation_engines/).

## The scripts

Times are computing times on an Apple M3 Max. Most scripts use 2 processors and are done in half the time. The very first start of a script takes up to two minutes longer: uv loads the packages, and macOS checks each new library once.

| Script | What it does | Needs | Runs with this repository | Time |
|---|---|---|---|---|
| `jump_2d/random_sets.js` | step 1: 640 random sets of car, contact and track, limit speed of each | Node.js | yes | 2 min |
| `jump_2d/choose_sets.py` | step 2: chooses the 14 sets that agree with the films | step 1 or `results/` | yes | 1 s |
| `jump_2d/limits.js` | step 3: maps of the limit speed over gap, drop, lean and strip; eight single changes | step 2 or `results/`, Node.js | yes | 3 min |
| `jump_2d/measured_shapes.js` | step 4: limit speeds with the measured side views of A and B | step 2 or `results/`, Node.js | yes | 25 s |
| `jump_2d/shorter_car.js` | a later check: the limit speed with a car as short as in the close-up photos, 0.01 m/s lower | step 2 or `results/`, Node.js | yes | 20 s |
| `jump_2d/test_case.js` | the test case, 21 variants | Node.js | yes | 6 s |
| `jump_2d/check_engine.js` | tests of the engine against formulas | Node.js | yes | 3 s |
| `jump_2d_check/test_case.py` | the test case, 21 variants or your own | C compiler | yes | 9 s |
| `jump_2d_check/check_engine.py` | tests of the engine against formulas | C compiler | yes | 2 s |
| `jump_3d/simulate_jumps.py` | the 1,000 jumps, or N jumps at chosen speeds, with random launch errors | C compiler | yes | 2 to 3 s per jump, 1,000 jumps 5 min with 9 processes |
| `jump_3d/study.py` | one change at a time: car off centre or turned, other strips, other contact values; random scatter; how far the cars roll | C compiler | yes | 7 to 40 s per case, 75 cases; scatter 20 min; roll_on 6 min |
| `jump_3d/rear_wheels.py` | how the 1,000 jumps fail: counts the cars with a rear wheel that comes down short | `data/simulated_1000_jumps.npz` | yes | 2 s |
| `jump_3d/export_blocks.py` | writes the plain blocks of ramp and landing that the film of the 1,000 jumps shows, published as `data/render/simulation_blocks.json` | `jump_2d/results/` | yes | 1 s |
| `jump_3d/check_engine.py` | tests of the engine against formulas | C compiler | yes | 2 s |
| `jump_3d/stepper.py` | builds the C part | C compiler | yes | 3 s |
| `what_if/what_if.py` | gain of each change (RESULTS 3.2) and chance to get past (3.3) | `data/edge_speed_fitted.csv`, `jump_2d/results/` | yes | 2 s |
| `what_if/rough_ideas.py` | a first, rough ranking of ideas, not used for the results | | yes | 40 s |
| `load_jumps.py` | reads the motion of the 1,000 jumps | `data/simulated_1000_jumps.npz` | yes | 1 s |

`engine.js`, `track_and_car.js`, `limit_speed.js`, `workers.js`, `jump.py`, `one_jump.py`, `track_and_car.py`, `bend.py`, `rough_model.py` and `compile_c.py` are not scripts. The others load them.

## How to run

You need [uv](https://docs.astral.sh/uv/), a C compiler (macOS: `xcode-select --install`, Linux: gcc or clang) and Node.js 18 or newer. uv fetches Python 3.12, MuJoCo 4.2.0 and the other packages by itself.

Twenty jumps in 3D, less than a minute:

```sh
uv run code/simulate/jump_3d/stepper.py                                      # builds the C part, once
uv run code/simulate/jump_3d/simulate_jumps.py --speeds 0.92 --jumps 20
```

These 20 cars have the launch errors of the first 20 in `data/simulated_1000_jumps.csv`. All 1,000 jumps again: the same command without `--speeds` and `--jumps`, `--processes` says how many processors may work. With `--car test` car and road are those of the test case.

What would happen with a gap of 57 mm? First for all speeds, then one jump in numbers, both with the second 2D engine:

```sh
uv run code/simulate/jump_2d_check/test_case.py gap=57
uv run code/simulate/jump_2d_check/test_case.py gap=57 --speed 900
```

The study behind RESULTS 3.1 to 3.3:

```sh
node code/simulate/jump_2d/random_sets.js 4        # 4 = processors
uv run code/simulate/jump_2d/choose_sets.py
node code/simulate/jump_2d/limits.js 4
node code/simulate/jump_2d/measured_shapes.js 4
uv run code/simulate/what_if/what_if.py
```

Everything new lands in `out/simulate/`, which git ignores. Our own results of these steps are in `jump_2d/results/`. A script takes the fresh file from `out/simulate/` if there is one, otherwise ours. So you can start with any step. Our results of `jump_3d/study.py` are in [`benchmarks/simulation_engines/results/`](../../benchmarks/simulation_engines/results/).

The C parts are compiled on your computer into a folder `build/`. It is not part of the repository. Use the environment variable `CC` for another compiler.

## Which script made which number

| [RESULTS.md](../../docs/RESULTS.md) | Script |
|---|---|
| 3.1, 640 random sets | `jump_2d/random_sets.js`, `choose_sets.py` prints the ranges |
| 3.1, 14 chosen sets, and what the flatter landing of A costs | `jump_2d/measured_shapes.js` |
| 3.1, two separate agents, 2D | `jump_2d_check/test_case.py` |
| 3.1, two separate agents, 3D: half at about 0.91 m/s, nine of ten at about 0.94 m/s | `jump_3d/study.py scatter`, the line "no strip" |
| 3.2, the table | `what_if/what_if.py` |
| 3.2, 5, 10 or 20% less wall friction | not in this folder. It comes from the second friction fit |
| 3.3, model against film | `what_if/what_if.py` |
| 3.3, 1,000 simulated 3D jumps | `jump_3d/simulate_jumps.py`, counted by `load_jumps.py` |
| 3.3, how they fail | `jump_3d/rear_wheels.py` |
| 3.3, 20 cars per speed followed further | `jump_3d/study.py roll_on --car 12` |
| 3.3, 165 simulated 3D jumps | `jump_3d/simulate_jumps.py --car test --speeds 0.80 0.82 0.84 0.86 0.88 0.90 0.92 0.94 0.96 0.98 1.00 --jumps 15` |

## The numbers of one set

The names in `jump_2d/search_ranges.json` and in the results. A range of two numbers: every value is equally likely. Four numbers: middle, spread, lowest, highest of a bell curve. Lengths in mm.

| Name | Meaning |
|---|---|
| `length`, `wheelbase`, `front_overhang` | whole car; axle to axle; front axle to nose |
| `belly_height`, `nose_height`, `tail_height`, `roof_height` | heights above the road |
| `nose_length` | how far the front underside rises towards the nose |
| `com_share` | centre of mass: distance from the rear axle / wheelbase |
| `com_height`, `gyration_radius` | height of the centre of mass; radius of gyration for pitching |
| `wheel_radius` | |
| `damping` | of a contact, as a share of critical damping: 0.1 bounces a lot, 0.7 hardly |
| `body_friction`, `rolling_resistance` | body on plastic; share of the load on the wheels |
| `gap`, `drop`, `edge_rounding` | jump 3 of track A |
| `gap_b_minus_a`, `drop_b_minus_a` | how much more track B has |

## How the engines work

- **`jump_2d`:** a rigid body with nine corners and two wheels that turn freely. A contact is a stiff damped spring with friction. Time step 0.04 ms.
- **`jump_2d_check`:** the same car, but a contact is a single impulse with a bounce of 0.40 and Coulomb friction. No springs.
- **`jump_3d`:** MuJoCo finds the contacts and moves the bodies. The friction is ours: MuJoCo's own friction pushes a sliding car away from the road, and it bounces back too fast. The contact of a wheel with an edge is ours too: MuJoCo gives one point, we use both ends of the line. `stepper.c` does both. Time step 0.01 or 0.02 ms.
- **`what_if/bend.py`:** the speed along the upper bend with friction on the outer wall, the same formula as in the friction fit ([METHODS](../../docs/METHODS.md), 6).

## Known weak points

- The car was never weighed or balanced. Mass, centre of mass and inertia are guesses. That is why 640 random sets were tried.
- The 14 sets were chosen so that their limit fits the films. The car of the test case also comes from a search that had used a first film estimate. So no engine here is an independent check of the films.
- Between 0.80 and 0.84 m/s the car of the test case scrapes over the edge on its belly. On film none did. Car 12, the one of the 1,000 jumps, does not do it either. We chose it for that.
- "Got past" in 3D is decided as soon as the car rolls calmly and faster than 250 mm/s. Many of these cars stop later. Of 20 cars of the 1,000 jumps at 1.00 m/s 20 count as got past, but only 11 reach the end of the lower road. On film all 24 launches with this speed on average got round the lower bend. `study.py roll_on --car 12` shows it. How hard a real car rubs on this wall was not measured.
- How far real cars scatter at the ramp was not measured. The launch errors are assumptions.
- Single outcomes near a limit depend on tiny differences. Compare limits and shares, not single jumps. On another kind of processor some may change. With half the time step about 75 of the 1,000 jumps end differently, and the limit moves up by about 0.007 m/s.
- The friction values in `what_if.py` belong to one fit (`data/edge_speed_fitted.csv`). Other fits give other values, see RESULTS 2.1.
- Two inputs of `what_if/` are lost. The line through the bend was rebuilt from the measured points, and one length was set by hand so that the old total length comes out. The friction of every single launch is replaced by the middle value of its group. With the old limit for C1 (0.950 m/s, now 0.957) all numbers in RESULTS came out the same. Mean speeds differ from the old output by 0.001 m/s for car C2 and by up to 0.016 m/s for C1. Shares for C1 with much less friction differ by up to 13 points.
- `jump_2d_check` has only rigid parts, and in the variants "wheelbase 41" and "wheelbase 46" it keeps the outline of the car, while `jump_2d` moves the whole outline by 1.2 to 1.3 mm against the axles.
- Everything was run on macOS with Apple silicon only. For Linux we checked that both C files compile and that MuJoCo has all functions they need, but nothing was run there. Windows is not supported.

## What cannot be run again

- **The first random search.** It used a first film estimate of the speed limit, and the car of the test case is the middle of its result. Its inputs are lost. The car itself is in `test_case.md`.
- **The friction of every single launch.** Lost, see the weak points above.
- **The second friction fit**, the source of the last paragraph of RESULTS 3.2. It is not in this folder.
- **Two side studies in 3D** were left out: a strip that bends (it helped 0.02 to 0.03 m/s less than the rigid one) and side walls with opened ends.
