# Measuring

These scripts turned the photos, the films and the sound into the numbers of [docs/RESULTS.md](../../docs/RESULTS.md), chapters 1 and 2.

**None of them runs without the private photos and clips, and those are not in this repository.** The scripts are here so that you can read how each number was made. There are three exceptions:

- `check_results.py` runs right away. It recomputes what the tables in [`data/`](../../data/) allow.
- `wax_second/motor_pitch.py` runs right away, too.
- Five scripts hold all their numbers in themselves. They run if `JFD12_PRIVATE` names an empty folder: `clips/launch_ramp_line.py`, `friction/car_line.py`, `jump3_clips_second/collect_results.py`, `car/car_heights.py`, `car/mass_model.py`.

## Check the numbers yourself

```sh
uv run code/measure/check_results.py
```

It needs [uv](https://docs.astral.sh/uv/) and a few seconds. It reads the numbers out of the documents, calculates them again from the data, and prints "document, recomputed, same or not". If something differs by more than rounding, it says so and ends with error code 1.

It covers laps and 95% ranges, Fisher tests, the first row of the speeds at jump 3, the sorting by one time limit, the shape of jump 3, motor pitch, the wax test, the simulated jumps, and the counts of launches in all documents. The rest needs the clips. The table "Which script made which number" says what.

## What is in here

| Folder or file | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| [`check_results.py`](check_results.py) | recomputes the numbers of the documents and compares | `data/`, `last_24_cm_times.json` | yes |
| [`photos/`](photos/) | 3D models in true size, exact cameras, road joints of the upper bend | photos, phone scans | no |
| [`clips/`](clips/) | when the car passes each place, in all 89 launches; where A falls behind | launch clips, `photos/` | one script |
| [`friction/`](friction/) | friction in the upper bend, main fit | launch clips, `clips/` | one script |
| [`friction_second/`](friction_second/) | the same with a second fit; launch speeds | `friction/`, `clips/` | no |
| [`jump3_photos/`](jump3_photos/) | shape of jump 3 | photos, `photos/` | no |
| [`jump3_photos_second/`](jump3_photos_second/) | the same with a second method | photos, `photos/` | no |
| [`car/`](car/) | size and shape of the car | clips of the cars from below | two scripts |
| [`jump3_clips/`](jump3_clips/) | the car at jump 3, picture by picture | launch clips, `clips/`, `photos/` | no |
| [`jump3_clips_second/`](jump3_clips_second/) | the same with a second method; the limit of 223 ms | launch clips, the folders above | one script |
| [`motor_sound/`](motor_sound/) | pitch of the motor | motor recordings, launch clips | no |
| [`wax/`](wax/) | the wax test, main evaluation | wax clip | no |
| [`wax_second/`](wax_second/) | the wax test, timed in two other ways | wax clip | one script |
| [`speed_curves/`](speed_curves/) | the tables `launches.csv`, `speed_curves.csv` and `route.csv` | launch clips | no |
| [`last_24_cm_times.json`](last_24_cm_times.json) | time of 58 launches for the last 24 cm before jump 3, for `check_results.py` | | |
| [`private_data.py`](private_data.py) | finds the private files; the other scripts import it | | |

Each folder has its own README with all scripts in the order of running. That is also the order of the folders in this table. `motor_sound/`, `wax/` and `speed_curves/` need no other folder, so start there if you have clips of your own.

## Which script made which number

"Checked" means that `check_results.py` recomputes the number.

| Number in docs/RESULTS.md | Script | Checked |
|---|---|---|
| **1.1** laps, "stayed on the lower road", "got round the lower bend" | seen in the clips by an AI agent, typed in `clips/launch_list.py`; published as `data/launches.csv` | yes |
| 1.1 ranges of 95%, Fisher tests | `check_results.py` | yes |
| **1.2** the whole table, the two pairs of clips, and the effect of cells (+4.8%) and car (+7.8%) | `clips/compare_tracks.py` | no |
| 1.2 lead of B in milliseconds | `check_results.py`, from `data/render/all_launches_motion.npz` | yes |
| **1.3** all times of a launch fitted together | `friction/edge_speed.py`; published as `data/edge_speed_fitted.csv` | yes |
| 1.3 tracking along the route | `friction_second/ramp_speed_final.py`; speed needed: `friction_second/speed_needed.py` | no |
| 1.3 tracking of the jump | `jump3_clips/medians.py`; speed needed: `jump3_clips/speed_limits.py` | no |
| 1.3 second analysis of the jump | the row above times 1.025, the scale correction of the second analysis: `jump3_clips_second/collect_results.py`. Its own medians: `jump3_clips_second/launch_speeds.py` | no |
| 1.3 time for the last 24 cm, and 10 ± 1% | `jump3_clips_second/same_road_times.py` | yes |
| 1.3 one limit of 223 ms sorts 55 of 58 | `jump3_clips_second/one_limit.py` | yes |
| **1.4** shape of jump 3 | `jump3_photos/average_runs.py`, `jump3_photos/geometry_file.py`, `jump3_photos/key_numbers.py` | only against `data/jump_3_shape.csv` |
| 1.4 numbers in brackets | `jump3_photos_second/ramp_and_road.py` | only against `data/jump_3_shape.csv` |
| **1.5** tipping at the edge: 50 ms, 20 and 17 degrees | `jump3_clips_second/launch_speeds.py`, typed in `jump3_clips_second/collect_results.py` | no |
| 1.5 nose touches after 85 ms, 33 to 38 degrees, roll of 25 degrees | `jump3_clips/launch_numbers.py`, `jump3_clips/landing.py` | no |
| 1.5 speed kept in the first 42 ms: 80% and 97% | `jump3_clips_second/speed_after_touch.py` gives two readings. The numbers are a judgement between them, typed in `jump3_clips_second/collect_results.py` | no |
| 1.5 gap of 13 ± 2 percentage points | `jump3_clips_second/way_after_touch.py`, with the places from `jump3_clips/launch_results.py` | no |
| 1.5 the 29 misses: 11, 10, 8 | seen by eye, typed in `jump3_clips/launch_results.py` | only the 29 |
| 1.5 where the rear wheels come down, first column | `jump3_clips/far_rear_wheel.py` | no |
| 1.5 second column, and "55 of 58" | `jump3_clips_second/landing_places.py` | no |
| **1.6** launch speed | `friction_second/launch_speed.py`, `friction_second/launch_statistics.py` | no |
| 1.6 motor alone | `code/render/chart_sound.py`, seconds 6 to 12 of each recording; published as `data/motor_pitch.csv`. Seconds 3 to 13 give 0 to 0.1 Hz less: `motor_sound/pitch_alone.py` | yes, against the table |
| 1.6 motor in the clips | `motor_sound/pitch_in_clips.py` | yes, against the table |
| **1.7** both tables | `wax/friction_per_run.py`, `wax/before_and_after.py`, `wax/runs_table.py`; published as `data/wax_runs.csv` | yes |
| 1.7 all 22 runs, and without the first four | `check_results.py` | yes |
| 1.7 lines in the picture | `wax_second/line_times.py` | no |
| 1.7 sound of the landings | `wax_second/sound_of_landings.py` | no |
| 1.7 lower bend | `wax/lower_bend.py` | no |
| 1.7 pitch of the motor | `wax_second/motor_pitch.py` (runs here) | no |
| **1.8** joints in the upper bend | `photos/joint_steps.py`, `photos/wall_steps.py` | no |
| 1.8 loose bend | `clips/bend_sway.py` | no |
| 1.8 camera view | `clips/camera_view_check.py` | no |
| 1.8 cars getting slower or faster | `clips/drift_check.py` | no |
| **2.1** main fit | `friction/fit_friction.py`; one value for the whole wall: `friction/friction_law.py` | no |
| 2.1 main fit, same loss on both tracks | `friction/friction_checks.py` | no |
| 2.1 second fit | `friction_second/fit_laws.py`, `friction_second/robustness.py`; range typed in `friction_second/summary.py` | no |
| **2.2** speed lost, part by part | a script made for the replay that is not here; its curve is `data/render/speed_loss_A.csv` | no |
| 2.2 "another version" | `friction/speed_profile.py` | no |
| 2.2 energy | `friction_second/energy_budget.py`; ranges typed in `friction_second/summary.py` | no |

## How to run them

You need uv, ffmpeg and, for `photos/`, jpegtran and a Mac with Apple's Object Capture (see [`code/capture`](../capture/)). uv fetches the Python packages by itself. The text at the top of every script says how long it takes: the time of our own run, on a laptop that was busy with other work.

```sh
JFD12_PRIVATE=<folder> uv run code/measure/wax/picture_changes.py
```

The folder holds these files. The ending of a clip or recording does not matter.

| Name | What it is |
|---|---|
| `photos_A/`, `photos_B/` | the photos, each folder with `shots.json`, the list that `code/capture` writes; `photos_A/` also with `model.npz` from `code/capture/tools/mapper.py` |
| `scan_A.glb` | phone scan of the whole track A |
| `clip1`, `clip2`, `clip3`, `clip4` | the launch clips, see [PROTOCOL](../../docs/PROTOCOL.md) |
| `wax_clip` | the clip of the wax test |
| `motor_A_D`, `motor_B_D`, `motor_A_E`, `motor_B_E` | sound of each motor alone |
| `underside_C1`, `underside_C2` | a clip of each car turned under the camera |

Everything the scripts calculate goes to `work/` inside that folder, never into this repository. If a file is missing, a script stops with one sentence that says what is missing. Three scripts that read a picture (`car/match_cars.py`, `clips/clip_cameras.py`, `wax/camera_from_edges.py`) stop with an error of OpenCV or Python instead.

## Names and units

- **Launch.** Inside the scripts a launch is called `A-D-1_07`: track A, cells D, clip 1, launch 07 counted from 0. In `data/launches.csv` it is `1-08`, counted from 1.
- **Time.** The clips are slow motion: they run five times slower than reality, the sound too. About every fifth picture is a repeat. The scripts take the repeats out and count the "real pictures", 120 per second.
- **Place.** Millimetres in the frame of track A, y points up. Track B is laid onto it. At jump 3: `d` along the jump from the edge of the ramp, `h` height, `n` sideways.
- **Pitch** nose down is plus. **Roll** with the far side down is plus.

## Known weak points

- **Most scripts were not run again after tidying up,** because files from the first steps no longer exist. For all of them we checked by program that the tidied text still does the same: names, comments and layout changed, unused parts were cut out, steps and numbers stayed. Really run again on the private files: `motor_sound/`, `wax/`, `wax_second/`, `speed_curves/`, `car/` without `size_in_clips.py`, and in `photos/` the scripts `scale_from_lidar.py` and `photos_for_builder.py`. The results were the same, in `wax/` and `speed_curves/` apart from the last digit.
- **Some numbers were typed in:** start times and scores of all launches, places read from photos, and in a few scripts results of the script before. The README of each folder names them. Where these folders say that a value was read "by eye" or "by hand", an AI agent looked at the pictures and wrote it down.
- **Every evaluation has its own speed scale.** There are five for the launch clips: the four rows in RESULTS 1.3 and `speed_curves/`, which made `data/launches.csv` and takes its level for C2 from the first row. Compare within one of them only.
- **Some first steps are missing.** The shape of jump 3 and the outlines of the car came from searches with start values from earlier scripts. The results of those searches are here, the first tries are not.
- The scripts were written one by one during the search for the cause. Two folders for one question mean two separate evaluations, not two versions.

## What was left out

- first tries, start-value searches and older versions of the scripts above
- viewers that only drew check pictures from the private photos and clips
- the figures of the first report; the figures of this repository are made in [`code/render/`](../render/)
- the long sound analysis behind `wax_second/motor_pitch.py`; its result for every run is typed in there
- the lower road in the second friction fit; no number in the documents comes from it
- the script that joined all fits to the typical runs of the replay

The simulations are in [`code/simulate/`](../simulate/).
