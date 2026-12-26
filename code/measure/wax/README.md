# Wax test, main evaluation

34 runs of one car on track B, 11 before the wax and 23 after it. The 3D car is laid over every picture of the upper bend. This gives the first two tables of [RESULTS](../../../docs/RESULTS.md) 1.7 and [`data/wax_runs.csv`](../../../data/wax_runs.csv).

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `picture_changes.py` | How much every picture of the wax clip differs from the picture before it. A repeated picture shows almost no change | **wax clip** | no |
| `picture_clock.py` | Finds the repeated pictures of the wax clip and gives every picture the number of the real picture it shows | picture_changes_0.npy, _1.npy, _2.npy | no |
| `still_pictures.py` | Two pictures of the empty track, one from before and one from after the wax | **wax clip** | no |
| `camera_from_edges.py` | Place, direction and focal length of the camera of the wax clip, from the coloured edges of the 3D model | still_before.png and still_after.png, models/jfd12_track_and_car.glb | no |
| `car_outlines.py` `before` | Visible outline of the 3D car for every place on the route. Walls and supports in front of the car hide parts of it | cam_before.json or cam_after.json, models/jfd12_track_and_car.glb, data/render/typical_run_B.csv | no |
| `lap_traces.py` `0 1` | Change of the picture along the route for every run, over the whole lap: the car shows up as a bright line | **wax clip**, clock.npz, cam_before.json, cam_after.json, data/render/typical_run_B.csv | no |
| `bend_traces.py` `0 1` | The same along the upper bend, in full size and at three heights above the road (7, 14 and 20 mm) | as lap_traces.py | no |
| `bend_times.py` | First estimate of when the car passes each place of the upper bend, from the traces | bd/ | no |
| `lap_times.py` | When the car passes the launch ramp, the loop, the lower road and the return road, for every run | sm/ | no |
| `place_one_camera.py` `0 1` | Place of the car in every real picture of the upper bend. FINAL version: one camera for all runs | **wax clip**, clock.npz, masks_before.npz, masks_after.npz, Tbend.npz, still_before.png, still_after.png | no |
| `friction_per_run.py` | **Result**: friction on the wall of the upper bend and passing times for every run of the wax test | f4/, data/render/typical_run_B.csv | no |
| `before_and_after.py` | **Result**: the wax test in numbers: friction, times and speeds before the wax, after it, and in the last ten runs | final_0.npz, final_1.npz | no |
| `lower_bend.py` | **Result**: time from the third jump to the return road, over the lower bend, which was not waxed | Tlap.npz, final_0.npz, final_1.npz | no |
| `place_in_pictures.py` `0 1` | Place of the car in every real picture: the outline of the 3D car is laid over the change of the picture | **wax clip**, clock.npz, masks_before.npz, masks_after.npz, Tbend.npz, Tlap.npz | no |
| `speed_in_the_air.py` | Speed of the car in the air before the upper bend (jump 2), only from the picture, as a check of the launch | **wax clip**, clock.npz, masks_before.npz, f3/ | no |
| `runs_table.py` | **Result**: writes the table of all runs of the wax test, as in data/wax_runs.csv, and compares the two | final_0.npz, final_1.npz, air.npz; data/wax_runs.csv for the comparison | no |

The others import these files, they are not scripts of their own:

- `clip_reader.py`: reads pictures of the wax clip and holds the start times of the runs
- `model_and_route.py`: shape of the track and the car, and the route of the car on track B, from files of this repository
- `bend_curvature.py`: curvature and slope of the route in the upper bend

## Notes

- `car_outlines.py` runs with `before` and with `after`.
- The scripts count the runs from 0: 0 to 10 are before the wax, 11 to 33 after it. Run 33 is not counted, because the car tipped onto its side.
- **A trap.** The camera sagged by 2.7 pixels during the clip. Without a correction for every run, a change of 6% looks like 10%. `place_one_camera.py` therefore uses one camera for all runs and takes the shift of each run out.
- **After tidying up, the whole chain was run again on the private clip.** In 33 runs the time in the bend differs from `data/wax_runs.csv` by 0.4 ms at most, the friction by 0.001, the speed on the green ramp by 0.013 m/s. The changes in the document stay the same (-6.4% friction, -3.2% time). The rest comes from the 3D model: here the published one is used, the first evaluation had a slightly finer one.

## Weak points

- The clean 3D model is track A, the clip shows track B. It fits the picture with a median error of 1.3 pixels.
- The start times of the runs and the first guess of the camera were read by eye.
