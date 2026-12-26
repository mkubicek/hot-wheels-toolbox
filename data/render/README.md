# Data for the pictures and films

The scripts in [`code/render/`](../../code/render/) read these files. **Do not take results from here.** Some values are filled in or calculated, so that the films run smoothly. The measured values are one folder up, and [docs/RESULTS.md](../../docs/RESULTS.md) explains them.

| File | What it holds | Where it comes from | Read by |
|---|---|---|---|
| `typical_run_A.csv`, `typical_run_B.csv` | one run of car C2 on each track, 480 rows per second | built from 22 launches on A and 24 on B | both: `all_launches_film.py`; A: `opener.py`, `chart_gap.py`, `reconstruction.py`, `check_rolling.py`; B: `fpv_lap.py`, `lap_with_names.py` |
| `speed_loss_A.csv` | where this run loses speed on A | fitted | `heat_map.py`, `all_launches_layers.py`, `all_launches_film.py`, `upper_bend.py` |
| `launches_at_jump_3.npz` | 14 launches on A at jump 3, the glass cars of the opener | partly measured, partly calculated | `opener.py` |
| `forty_launches.npz` | 40 launches on A at jump 3, the first ten of each combination of car and cells, and when each one starts in the film | partly measured, partly calculated; order and starts are made up | `forty_launches.py`, `forty_launches_text.py` |
| `all_launches_motion.npz` | all 89 launches as points that move along the track | timed from the films, partly calculated after jump 3 | `all_launches_film.py` |
| `simulation_blocks.json` | the plain blocks that stand for ramp and landing in the 3D simulation | written by `code/simulate/jump_3d/export_blocks.py` | `thousand_jumps.py` |

## Common to all files

- Places are millimetres in the frame of the clean model `models/jfd12_track_and_car.glb` (that file itself uses metres). y points up, the table top is at y = 20.5.
- `place_mm` is the way along the route from the launch. It belongs to the origin of the car. The edge of jump 3 is at about 2387 mm, one full lap is about 4220 mm. `data/route.csv` turns a place into x, y and z.
- `forward` points along the nose of the car, `up` through its roof. Both have length 1.
- The origin of the car is on the road, in the middle between the axles.
- Launches have the names of `data/launches.csv`: `1-01` is the first launch in clip 1.

## typical_run_A.csv, typical_run_B.csv

Columns: `time_s`, `place_mm`, `x_mm`, `y_mm`, `z_mm`, `forward_x/y/z`, `up_x/y/z`, `speed_m_s`.

The run on A ends on the lower road, where the car gets stuck. The run on B goes round the whole track. Its way back after jump 3 is partly calculated, not measured.

The speeds have the scale of the fit (0.87 m/s on A and 1.00 m/s on B at the edge of jump 3). `speed_m_s` is the speed of the origin of the car in space. The curves in `data/speed_curves.csv` are millimetres of `place_mm` per time. In the loop and in the upper bend the origin goes a shorter way than `place_mm` counts, so there the column is 2 to 6% lower. Right at the landing after jump 2 it is up to 9% higher. It is not a second measurement: the middle curve of C2 on each track was set equal to `place_mm` over time in these files.

## speed_loss_A.csv

Columns: `part` of the route, `place_mm`, `x_mm`, `y_mm`, `z_mm`, `side_x/y/z` (across the road), `up_x/y/z`, `speed_lost_m_s_per_10_cm`.

The effect of height is taken out, so a climb does not count as a loss. An empty value means not known. At jump 3 only the first centimetres of the landing have a value.

## launches_at_jump_3.npz

| Array | Meaning |
|---|---|
| `launch`, `how_it_ended` | name of the launch and its way of failing |
| `time_s` | 433 moments, seconds after the start of the launch |
| `time_at_edge_s` | when the nose of the car reached the edge of jump 3 |
| `position_mm`, `forward`, `up`, `wheel_turn_rad` | where the car is and how it stands |
| `visible` | 0 to 1, how strongly it is drawn |
| `drawing_shift_mm` | a small shift of the drawn car |

Up to the edge each launch has its own timing. After the edge a car follows the middle path of all launches that failed in the same way, at its own speed. Where a stalled car comes to rest is measured for some launches and estimated from the pictures for the others.

`drawing_shift_mm` is a correction of the drawing, not a measurement. Three of the calculated paths came too close to a side wall of the lower road. The shift, at most 8.4 mm, keeps the wheels between the walls.

## forty_launches.npz

| Array | Meaning |
|---|---|
| `launch` | 40 names, in the order of the film |
| `time_s` | 476 moments, 480 per second. At 0 the nose of the car is at the edge of jump 3 |
| `position_mm`, `forward`, `up`, `wheel_turn_rad` | where the car is and how it stands |
| `measured_until_s` | until this moment the fall of the car is measured on film, after it the fall is calculated. 0 for the 17 cars that got stuck: behind the edge they have no measured path of their own |
| `counted_s` | when one sees how the launch ends: a falling car is down in the gap and does not come up any more, any other car stands or only creeps |
| `solid_until_s` | when the car begins to go out or to turn into a see-through copy. 9 means never |
| `start_s` | when the nose is at the edge, on the clock of the film. Made up |
| `clock_s` | the second on the clock of the film for each of the 276 pictures in which something moves. Made up |

`measured_until_s`, `counted_s` and `solid_until_s` are on the clock of the launch, like `time_s`. Which launches got stuck is not in this file. The scripts read it from `data/launches.csv`, column `stayed_on_lower_road`.

Up to the edge each launch has its own filmed timing.

**The 23 falls.** The outline of the 3D car was laid over every picture of the launch. This gives the way ahead, the height and the three angles. One camera cannot see the way sideways, so it comes from the middle path of the falls of the same kind. Between 0.03 and 0.07 s after the edge the motion goes over from that middle path to the car's own path. After `measured_until_s` (0.25 to 0.54 s) the car falls on under gravity with the speed and the turn it has. At most 0.11 s of this is seen, and in more than half of the falls nothing. Where a path led through the toy, the car is pushed out of it: by up to 2.4 mm until the launch is counted, and by up to 14 mm after that, while the car goes dark.

**The 17 cars that got stuck** follow the middle path of all launches that stalled there, at their own speed. Where they come to rest was measured on the standing car for 9 of them (1-14, 1-15, 1-16, 1-18, 1-20 and 2-14 to 2-17). For the other 8 it is a rough estimate from the pictures: 1-13, 2-13, 2-18 and 2-20 share one place, 2-11, 2-12 and 2-19 another.

**Order, starts and clock are made up.** A search program mixed the launches so that both endings are spread evenly and no two solid cars touch. The clock runs at a third of the real speed at first, then up to twice as fast, and at 0.9 for the last landing. This program and the ones that measured the falls are not in this repository.

## all_launches_motion.npz

| Array | Meaning |
|---|---|
| `launch` | 89 names, in the order of `data/launches.csv` |
| `time_s` | 1104 moments, 240 per second, from the start of the launch |
| `position_mm`, `place_mm` | where the car is |
| `light` | 0 to 1, how bright its light is drawn: 0.42 where a car came to rest, 0 after a fall or a full lap |

Up to jump 3 the timing is that of each launch. After it, falls are calculated and cars that get past follow the typical run on B, shifted to their own time.

## simulation_blocks.json

`blocks` holds 14 plain blocks with `points_mm` and `triangles`: ramp, landing and side walls of the 1,000 simulated jumps. Here x points along the driving direction and starts at the edge of the ramp, y points up. The gap is 60.62 mm and the drop 30.15 mm, the values of car 12.

In the simulation the higher side wall of the landing is on the other side than on the toy, so the script mirrors z. The two `centre_of_mass` values are estimates. The car was never balanced.
