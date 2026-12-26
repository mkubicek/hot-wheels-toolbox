# 1,000 simulated jumps over jump 3

Nothing here was filmed. A rigid toy car in MuJoCo, with our own contact law, jumps over the gap of track A: gap 60.6 mm, drop 30.1 mm. Every jump has its own speed, evenly spread from 0.80 to 1.04 m/s, and its own small random launch errors.

| from m/s | 0.80 | 0.82 | 0.84 | 0.86 | 0.88 | 0.90 | 0.92 | 0.94 | 0.96 | 0.98 | 1.00 | 1.02 | 1.04 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jumps | 82 | 83 | 83 | 83 | 84 | 83 | 83 | 83 | 84 | 83 | 83 | 83 | 3 |
| got past | 0 | 0 | 0 | 1 | 9 | 30 | 43 | 64 | 80 | 83 | 83 | 83 | 3 |

Together 479 got past, 365 were too slow behind the gap, 127 hung in the gap with the rear wheels and 29 fell. The slowest success had 0.871 m/s, the fastest failure 0.972 m/s.

Read ["What to keep in mind"](#what-to-keep-in-mind) before you use these numbers.

## Car and track

- **The car** is number 12 of the 14 sets in `code/simulate/jump_2d/results/chosen_sets.json`. These sets match the films. Number 12 also fails at low speed, as the toy does: below 0.90 m/s only 10 of 415 jumps got past. Gap and drop belong to the set too. Measured on the toy: 60.0 and 30.3 mm.
- **Slopes and bounce** are those of the [test case](../code/simulate/test_case.md). The ramp falls by 1.1 degrees and the landing by 0.6, measured on the toy: 1.9 and 1.4. This matters little: less than 0.01 m/s. Every contact gives back 0.40 of the speed. The damping of the set would give 0.35, and then the cars need about 0.03 m/s less.
- **The side walls** are as far apart as on the toy, read off the clean 3D model of track A. The ramp is 34 mm wide at its edge, the car 30.8 mm. The landing opens like a funnel: 63 mm at the edge, 57 mm from 55 mm behind it. There the real road bends, the simulated one goes on straight.

## simulated_1000_jumps.csv, one row per jump

| Column | Meaning |
|---|---|
| `speed_edge_jump_3_m_s` | speed at the start, when the front axle is 12 mm before the edge |
| `number` | 1 to 1000, slow to fast |
| `result` | `got past`, `stuck` or `fell` |
| `how_it_failed` | empty if it got past. `rear wheels hang in the gap`, `too slow behind the gap` (250 mm/s or less when it rolls calmly), `fell down` |
| `offset_mm` | launch error: how far beside the middle of the road, + = towards the tall side wall |
| `heading_deg` | launch error: the car points and moves this much to the side, + = towards the tall wall |
| `sideways_mm_s` | launch error: extra sideways speed |
| `steer_deg` | launch error: the front axle is crooked by this angle |

## simulated_1000_jumps.npz, the motion

264 poses per jump, 480 per second, from the start to 0.548 s. To keep the file small (2.1 MB), places are rounded to 0.02 mm and stored as whole numbers. The loader turns them back:

```python
import sys

sys.path.insert(0, "code/simulate")
from load_jumps import load_jumps

jumps = load_jumps()
jumps["pose"].shape  # (1000, 264, 7): x, y, z in mm, then the quaternion qw, qx, qy, qz
jumps["pose"][211, :, 0]  # row 212 of the CSV: way along the road, over jumps["time_s"]
```

`uv run code/simulate/load_jumps.py` prints a summary.

| Name | From the loader | In the file |
|---|---|---|
| `time_s` | 264 times | the same |
| `pose` | 1000 x 264 x 7 | `place_fiftieth_mm`: x, y, z in steps of 0.02 mm. `quaternion_32767`: four parts, 32767 = 1 |
| `speed_mm_s`, `number`, `got_past` | one value per jump, same order as the CSV | the same |
| `end_s` | the calculation ended here, afterwards the last pose is repeated | the same |

- x runs in driving direction from the edge of the ramp, y up, z towards the tall side wall.
- The place is that of the centre of mass: 21.9 mm in front of the rear axle and 7.9 mm above the road.
- The quaternion turns the car from "nose towards x, roof towards y".
- `end_s` is smaller than 0.55 for 253 jumps. There the car is at rest or has fallen. **A fallen car hangs in the air** at a height of 150 mm, because the calculation ends there.

## Make them again

```sh
uv run code/simulate/jump_3d/simulate_jumps.py --processes 4
```

With 9 processes this took 5.5 minutes on an Apple M3 Max. The random numbers have a fixed seed. On another kind of processor single jumps close to the limit may end differently.

`simulated_jumps.csv` and `.npz` are an older set: 165 jumps, 11 speeds from 0.80 to 1.00 m/s, 15 each. They use car and track of the [test case](../code/simulate/test_case.md): another car, a drop of 31.7 mm and a straight channel, 38 mm wide, as the lower road.

## What to keep in mind

- **It does not confirm the films.** The car was chosen because it fits them.
- **"Got past" is decided early**, as soon as the car rolls calmly on the lower road for 0.03 s. If it is faster than 250 mm/s then, it counts. Many of these cars stop later. For the slow ones the landing took nearly all the speed, the fast ones rub along a side wall. In the recording 54 of the 479 are already slower than 50 mm/s at the end. We followed 20 cars further, in the same model:

  | m/s | 0.92 | 0.94 | 0.96 | 0.98 | 1.00 |
  |---|---|---|---|---|---|
  | count as got past, of 20 | 7 | 12 | 20 | 20 | 20 |
  | reach the end of the lower road | 1 | 1 | 5 | 12 | 11 |

  `study.py roll_on --car 12` in `code/simulate/jump_3d/` repeats this. On film all 24 launches of C2 on B, with 1.00 m/s on average, got round the lower bend. So the model is too pessimistic about the way behind the landing. Use these jumps for the gap only.
- **The time step matters a little.** With half of it or a quarter (`TIME_STEP` in `simulate_jumps.py`, here 0.02 ms) and the same launch errors, about 450 jumps get past instead of 479. Between 0.91 and 0.96 m/s it is about half of them instead of 59%, elsewhere little changes. So the cars need about 0.007 m/s more than in this file.
- **How far real cars scatter was not measured.** The launch errors are assumptions: evenly spread up to 2.5 mm beside the middle, and bell curves with a standard deviation of 0.7 degrees of heading (never more than 1.5), 20 mm/s sideways and 0.4 degrees of steering. Cars that would touch a wall of the ramp at the start are drawn again. Wider errors make the rise from 0 to 100% slower.
- The car was never weighed or balanced. Its mass, centre of mass and inertia are guesses.
- **The cars roll too little to the side.** After the nose has touched, the real car rolls by about 25 degrees, always to the same side. The simulated cars roll by about 5 degrees, to either side. So do not use the jumps to see which rear wheel comes down first.
- **How the jumps fail:** in 515 of the 521 failed jumps at least one rear wheel sinks below the landing while it is still over the gap, in 432 of them by more than 1 mm. Of the 479 cars that got past, only 7 sank that far. `rear_wheels.py` in `code/simulate/jump_3d/` counts it.
