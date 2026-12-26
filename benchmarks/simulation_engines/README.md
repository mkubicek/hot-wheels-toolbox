# Simulation engines against each other and against the films

Three questions:

1. Do different programs give the same answer for the same jump?
2. Does the third dimension change the answer?
3. Does the model agree with the 89 filmed launches?

![Six calculations of the same jump](results/engines.png)

The task is the written [test case](../../code/simulate/test_case.md): a toy car jumps over a gap of 60 mm. For every speed from 0.60 to 1.20 m/s, in steps of 0.01 m/s, a program says `+` got past, `s` stuck or `.` fell. That is 61 answers per variant. There are 21 variants: other gaps, other heights, a strip at the landing edge, other values of the car.

## Who takes part

| Name | Program | Contacts | Friction |
|---|---|---|---|
| springs | own 2D engine, [JavaScript](../../code/simulate/jump_2d/) | stiff damped springs | own |
| impulses | own 2D engine, [C](../../code/simulate/jump_2d_check/) | one impulse per hit | own |
| MuJoCo 2D | [`mujoco_2d.py`](mujoco_2d.py) | MuJoCo | added by hand |
| 3D | [MuJoCo with own C code](../../code/simulate/jump_3d/) | MuJoCo, contact of wheel and edge our own | own |

"springs" and "impulses" were written by two AI agents. The second agent knew only the text of the test case. The same agent wrote the comparison with MuJoCo in 2D. A third agent wrote the 3D version.

## 1. Same jump, different programs, in 2D

| | Outcomes that differ, of 1,281 | of these past / not past | "Always past from" in the 21 variants |
|---|---|---|---|
| impulses against MuJoCo 2D | 13 | 7 | the same in all 21 |
| springs against MuJoCo 2D | 145 | 56 | the same in 14, 0.01 m/s higher in 7 |

"Always past from" is the speed above which every jump gets past.

- The two programs that treat a hit as something very short agree almost everywhere. All 13 differences lie right next to a change of the outcome.
- The springs engine differs more, but only among slow jumps. From 0.90 m/s up it differs in 6 of 651 jumps.
- Below that there is a zone where a car can scrape over the edge on its belly, for example from 0.77 to 0.84 m/s in the first variant. The programs do not agree where this zone is. On film no car ever did this.

So the needed speed does not depend on the program. The zone with the scraping cars does. All answers: [`results/letters_2d.csv`](results/letters_2d.csv).

## 2. 2D against 3D, car starts exactly in the middle

| 3D version | Outcomes unlike 2D, of 244 | of these past / not past | Always past from: no strip, strip 10, 12, 15 mm |
|---|---|---|---|
| 2D (impulses), for comparison | | | 0.905, 0.795, 0.775, 0.745 m/s |
| 3D | 5 | 4 | 0.905, 0.795, 0.775, 0.745 m/s |
| 3D, held in the plane | 9 | 5 | 0.905, 0.795, 0.775, 0.745 m/s |
| 3D with MuJoCo's own friction | 16 | 10 | 0.905, 0.805, 0.775, 0.745 m/s |

The third dimension by itself changes nothing. What changes the answer is a car that does **not** start exactly straight:

| Start of the car | Always past from: no strip | with a 12 mm strip |
|---|---|---|
| exactly in the middle | 0.905 m/s | 0.775 m/s |
| 2 mm beside the middle | 0.895 | 0.775 |
| extra sideways speed of 0.05 m/s | 0.915 to 0.925 | 0.785 |
| front axle crooked by 1 degree | 0.915 | 0.795 |
| turned by 1 degree | 0.935 to 0.955 | 0.815 |
| turned by 2 degrees, towards the low wall | 1.015 | 1.015 |
| turned by 2 degrees, towards the tall wall | never, up to 1.2 m/s | never, up to 1.2 m/s |
| 24 cars with random launch errors: half of them / nine of ten get past | 0.912 / 0.944 | 0.796 / 0.830 |

A car that is turned by 2 degrees hits the square front end of a side wall. These numbers come from `code/simulate/jump_3d/study.py`. All 75 cases are in `results/study_3d_*.csv`.

Why not MuJoCo's own friction? A car drops on its wheels with 0.6 m/s and slides at the same time. It should bounce back with 0.40 of its speed, no matter how fast it slides:

| Sliding speed, m/s | 0 | 0.1 | 0.3 | 0.6 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|
| MuJoCo's own friction | 0.40 | 0.40 | 0.41 | 0.43 | 0.50 | 0.59 |
| our friction | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |

This is a known property of MuJoCo's contact model, not a bug: it makes the calculation fast and stable, and for slow contacts it hardly matters. Here the car hits a road at 1 m/s, so it does.

## 3. Model against film

**This is no proof.** The 14 sets of the 2D model were chosen because their speed limit fits these films. The limit of C1 is set 4.9% above that of C2, as fitted to the films. The limit on B is set 1.2% above that on A, because the gap is wider. So the table can only show that the model with these limits fits the films. With the limit of C2 on A for all four groups, 57% of C1 on B would get past.

| Launches | Mean speed | Model: gets past jump 3 | Film: got past jump 3 and the lower bend |
|---|---|---|---|
| C1 on A | 0.767 m/s | 0% | 0 of 20 |
| C2 on A | 0.868 m/s | 16% | 0 of 22 |
| C1 on B | 0.906 m/s | 20% | 5 of 23 (22%) |
| C2 on B | 0.996 m/s | 96% | 24 of 24 |

The 3D jumps with random launch errors next to the launches of the same speed. The test case has 15 jumps for each column. Car 12 of the 14 chosen sets has about 83, these are the 1,000 jumps in `data/`, with the side walls of the toy. A column covers 0.02 m/s: 0.88 stands for 0.87 up to 0.89 m/s.

| m/s | 0.80 | 0.82 | 0.84 | 0.86 | 0.88 | 0.90 | 0.92 | 0.94 | 0.96 | 0.98 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D model, test case, got past | 87% | 73% | 13% | 0% | 0% | 13% | 67% | 93% | 100% | 100% | 100% |
| 3D model, car 12, got past | 0% | 0% | 0% | 0% | 2% | 27% | 40% | 70% | 84% | 99% | 100% |
| film, A | 0 of 4 | 0 of 4 | 0 of 3 | 0 of 5 | 0 of 7 | 0 of 6 | | | | | |
| film, B | | | 0 of 1 | 0 of 4 | 0 of 2 | 0 of 3 | 1 of 3 | 5 of 8 | 3 of 5 | 6 of 6 | 6 of 6 |

- **Below 0.85 m/s the car of the test case is wrong.** At 0.80 and 0.82 m/s it mostly scrapes over the edge. On film no car that slow got past. Car 12 does not do this. We took it for the 1,000 jumps for that reason, so this is no success of the model.
- From 0.86 m/s up both cars and the films of B rise together. No launch on A was faster than 0.91 m/s, so A says nothing about the speeds that count.
- **"Got past" means less in the model than on film.** The model decides as soon as the car rolls calmly and faster than 0.25 m/s. On film the car must also get round the lower bend. We followed 20 simulated cars per speed further. Many stop, because the landing took nearly all their speed or because they rub along a side wall:

  | m/s | 0.92 | 0.94 | 0.96 | 0.98 | 1.00 |
  |---|---|---|---|---|---|
  | test case, got past | 13 of 20 | 18 of 20 | 20 of 20 | 20 of 20 | 20 of 20 |
  | test case, reached the end of the lower road | 2 of 20 | 5 of 20 | 12 of 20 | 17 of 20 | 20 of 20 |
  | car 12, got past | 7 of 20 | 12 of 20 | 20 of 20 | 20 of 20 | 20 of 20 |
  | car 12, reached the end of the lower road | 1 of 20 | 1 of 20 | 5 of 20 | 12 of 20 | 11 of 20 |

  With this stricter rule the test case needs about 0.04 m/s more, car 12 about 0.05. The films do not show this: from 0.97 m/s up all 20 launches on B got round the lower bend. So behind the landing the model is too pessimistic.
- The comparison is not fair in all points. The car of the test case comes from a first search that had already used a film estimate of the limit, and car 12 is one of the 14 that were chosen to fit the films. The drop of the test case is 31.7 mm, that of car 12 is 30.1 mm, the real ones are 30.3 mm (A) and 29.3 mm (B). The launch errors are assumptions. Film speeds have a common scale error of about 4%.

## What this benchmark shows, and what not

It shows that the needed speed for a **given** car and track does not depend on who wrote the program or how a hit is calculated. Mistakes in the code are unlikely to be the reason for a result.

It does not show that the given car is right. Mass, centre of mass, inertia, bounce and friction were never measured. A wrong number goes into all engines alike.

## Run times

Computing time of one core of an Apple M3 Max, until a jump is decided:

| Engine | Time step | One jump |
|---|---|---|
| springs, JavaScript | 0.04 ms | 2.7 ms |
| impulses, C | 0.01 ms | 6.2 ms |
| MuJoCo 2D, friction in Python | 0.004 ms | 490 ms |
| 3D, friction in C | 0.02 ms | 61 ms |
| 3D, friction in C | 0.01 ms | 117 ms |
| 3D with random launch errors | 0.02 ms | 220 ms |
| 3D, MuJoCo's own friction | 0.02 ms | 56 ms |

The own 2D engines are 10 to 180 times faster than the others. That is why the 640 random sets were done in 2D: 37,120 jumps in 2 minutes. MuJoCo 2D is slow only because its friction is written in Python and its steps are very short.

## How to run

You need [uv](https://docs.astral.sh/uv/), a C compiler and Node.js 18 or newer. Everything runs with the data in this repository. The first start of a script takes up to two minutes longer, because the packages are loaded.

| Script | What it does | Runs with this repository | Time |
|---|---|---|---|
| `compare_2d.py` | question 1. Two variants; `--all` for all 21 | yes | 1.5 min, `--all` 15 min |
| `compare_3d.py` | question 2 | yes | 80 s |
| `friction_rebound.py` | the table with the sliding car | yes | 2 s |
| `compare_film.py` | question 3 | yes | 2 s |
| `run_times.py` | the run times | yes | 30 s |
| `chart.py` | the picture, from the tables | yes | 2 s |

```sh
uv run benchmarks/simulation_engines/compare_2d.py --all --processes 4
uv run benchmarks/simulation_engines/compare_3d.py --processes 4
uv run benchmarks/simulation_engines/chart.py
```

`letters.py` and `mujoco_2d.py` are not scripts, the others load them. New results go to `out/benchmarks/simulation_engines/`, which git ignores. Ours are in [`results/`](results/).

## Known weak points

- Everything except MuJoCo itself was written with AI. All calculations share the text of the test case, so they also share its simplifications: one rigid body, two axles, no play.
- Single outcomes near a limit depend on tiny differences. On another kind of processor a few letters may change.
- In the variants "wheelbase 41" and "wheelbase 46" the springs engine moves the whole outline of the car by 1.2 to 1.3 mm against the axles, the others do not. This alone makes the 0.01 m/s in "wheelbase 46". In "upper ramp 5 longer" its road is 0.1 mm lower.
- The rule for "got past" is weaker in the model than on film, see part 3.
