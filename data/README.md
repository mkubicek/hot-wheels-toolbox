# Data

Tables for your own analysis. [PROTOCOL](../docs/PROTOCOL.md) explains the codes (A, B, C1, C2, D, E) and the score letters, [RESULTS](../docs/RESULTS.md) the numbers, [LIMITS](../docs/LIMITS.md) what they do not show.

| File | One row is | Kind | Made by |
|---|---|---|---|
| `launches.csv` | one of the 89 filmed launches | scores given by an AI agent that looked at the films, speeds as in `speed_curves.csv` | [`code/measure/speed_curves/`](../code/measure/speed_curves/) |
| `speed_curves.csv` | one place on the route, one column per launch, speed in m/s | differences between launches on one track measured, level of each track fitted | the same |
| `route.csv` | one place on the route, every 2 mm: the path of the typical run on B | the road measured, jumps 1, 2 and 4 calculated | the same |
| `edge_speed_fitted.csv` | one of the 89 launches | fitted | [`code/measure/friction/edge_speed.py`](../code/measure/friction/edge_speed.py) |
| `jump_3_shape.csv` | one measure of jump 3 | measured | [`code/measure/jump3_photos/`](../code/measure/jump3_photos/), [`jump3_photos_second/`](../code/measure/jump3_photos_second/) |
| `motor_pitch.csv` | one recording, or one block of launches | measured | [`code/render/chart_sound.py`](../code/render/chart_sound.py), [`code/measure/motor_sound/`](../code/measure/motor_sound/) |
| `wax_runs.csv` | one of the 34 runs of the wax test | measured, the friction is fitted | [`code/measure/wax/`](../code/measure/wax/) |
| `simulated_1000_jumps.*` | one simulated jump | simulated | see [`simulated_1000_jumps.md`](simulated_1000_jumps.md) |
| `simulated_jumps.*` | one simulated jump, older set of 165 with another car | simulated | the same |
| [`render/`](render/) | data for the pictures and films, partly filled in | not for analysis | see [`render/README.md`](render/README.md) |

`uv run code/measure/check_results.py` recomputes the numbers in the documents that these tables allow.

## Good to know

- **Two speed scales.** `launches.csv` and `speed_curves.csv` come from another evaluation than `edge_speed_fitted.csv`. At jump 3 their speeds are 0 to 6% higher. Compare launches within one file only. In these two files only the differences between launches on the same track are measured: the middle C2 curve of each track was set equal to the typical run in [`render/`](render/), and that comes from the fit. So they are no second measurement of A against B. For that see RESULTS 1.2 and 1.3. RESULTS 1.3 uses `edge_speed_fitted.csv`.
- **`edge_speed_fitted.csv` is sorted by speed** within each group of track, car and cells. So its rows can only be matched with the rows of `launches.csv` by a best guess: same score, closest speed. [`thousand_jumps_text.py`](../code/render/thousand_jumps_text.py) does that.
- **Places** (`place_mm`) are millimetres along the route. `route.csv` turns them into x, y and z in millimetres; y and `up` point up. The frame is the one of the clean 3D model.
- **1.8 m/s in the upper bend.** This is how much speed the car loses there on A, counted from 1700 to 2300 mm of `place_mm` in `speed_curves.csv`. Up to 2350 mm, where the nose of the car reaches the edge of jump 3, it would be 1.9 m/s. On B it is 1.6 to 1.7 m/s.
- **Average speed in the upper bend.** This is no column, but two tables give it: 540 mm divided by the time from 1760 to 2300 mm of the route. In the wax test this time was measured, `time_54_cm_of_bend_ms` in `wax_runs.csv`. For the launches it is added up from `speed_curves.csv`, 1 / speed for every millimetre, and there the level of each track is fitted. The middle of the car goes a slightly shorter way in the bend, 526 instead of 540 mm. So its own speed is 2.6% lower in all rows. [`chart_speeds.py`](../code/render/chart_speeds.py) calculates these speeds for the picture [`speeds_in_the_upper_bend.png`](../figures/speeds_in_the_upper_bend.png). Car C2, cells E, ten runs each:

  | Film | Track | Runs | Average speed |
  |---|---|---|---|
  | launch clips, morning | A | `2-11` to `2-20` | 1.47 m/s |
  | launch clips, morning | B | `4-13` to `4-22` | 1.62 m/s, not in the picture |
  | wax test, evening | B | 1 to 10 before the wax | 1.70 m/s |
  | wax test, evening | B | 13 to 22 after the wax | 1.76 m/s |

## Columns of launches.csv

| Column | Meaning |
|---|---|
| `launch` | clip and number in the clip: `1-01` is the first launch in clip 1 |
| `score`, `meaning` | how the launch ended |
| `stayed_on_lower_road`, `got_round_lower_bend` | how far the car came after jump 3 |
| `seconds_after_first_launch` | real time since the first launch of the same clip |
| `speed_after_rollers_m_s` | speed at 370 mm, behind the launch ramp |
| `speed_loop_top_m_s` | at 980 mm, top of the loop |
| `speed_before_upper_bend_m_s` | at 1700 mm, right after jump 2 |
| `speed_end_of_upper_bend_m_s` | at 2250 mm |
| `speed_edge_jump_3_m_s` | at 2350 mm: the nose of the car is about at the edge |
| `time_rollers_to_jump_3_ms` | from 370 to 2350 mm |
| `scatter_pictures` | typical distance of the measured times from the smooth curve, in pictures of 8.3 ms |

## Columns of wax_runs.csv

| Column | Meaning |
|---|---|
| `part`, `run` | 11 runs before the wax, 23 after it. The last one is not counted and has no numbers |
| `seconds_in_clip` | start in the slow motion clip. One second of the clip is 0.2 s of real time |
| `time_54_cm_of_bend_ms` | real time from 1760 to 2300 mm |
| `wall_friction` | friction on the outer wall of the upper bend, fitted for every run |
| `speed_green_ramp_m_s` | mean speed from 2300 to 2360 mm |
| `speed_before_bend_percent` | speed in the flight of jump 2, right before the bend. 100 is the mean of the 11 runs before the wax |
| `result` | how the run ended |

Car and cells are not in the table, because they were not noted at the time. The person who ran the test told us afterwards: car C2, cells E, the track on a flat floor.
