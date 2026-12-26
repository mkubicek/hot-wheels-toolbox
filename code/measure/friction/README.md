# Friction in the upper bend, first fit

The main fit of the friction on the outer wall ([RESULTS](../../../docs/RESULTS.md) 2.1), the first row of the speeds at jump 3 (1.3) and "another version" of the speed losses (2.2).

Only the scripts marked "yes*" run without the private photos and clips. The others show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `car_crops.py` `0 89` | Cuts the piece from jump 2 to the landing after jump 3 out of the clips and keeps only what changes: the car | **launch clips**, clips/cam2_&lt;clip&gt;.json, the driving lines | no |
| `car_line.py` | Real line of the car through the banked upper bend | nothing | yes* |
| `car_outline.py` | A simple solid car that can be placed on the driving line and drawn into the clips as an outline | route/geo.npz (car_line.py), clips/cam2_&lt;clip&gt;.json, photos/T_B_to_A.npy and the driving lines | no |
| `tracker.py` | Finds the place of the car in single pictures: moves the outline of the car along the line until it fits the picture | route/crops/ (car_crops.py), geo.npz (car_line.py), par.json (shape of the car), clips/takeoff.json | no |
| `fit_outline.py` `48` | Searches the shape of the simple car, and how high it rides, that fits the pictures of 28 launches best | route/crops/, occ_&lt;clip&gt;.npz (tracker.py) | no |
| `track_all.py` | Place of the car's middle in every picture of the upper bend and of the green ramp, for all 89 launches | route/crops/, occ_&lt;clip&gt;.npz (tracker.py), par.json (fit_outline.py) | no |
| `clock_offset.py` | Offset between the two clocks of the clip work: long_strips.py and bend_strips.py start at different moments | **launch clips**, route/crops/ | no |
| `loss_along_bend.py` | How much speed the car loses at each place of the upper bend, without assuming a friction law | route/track_&lt;clip&gt;.json (track_all.py), clock.json, clips/sections.json, takeoff.json | no |
| `friction_law.py` | Does one friction value for the whole outer wall explain all times? Prints the fit and what is left over in mm | the same as loss_along_bend.py | no |
| `fit_friction.py` | Friction on the outer wall of the upper bend, A against B. Makes the main fit in RESULTS 2.1 | the same as loss_along_bend.py | no |
| `friction_checks.py` | Does "A brakes harder" survive other assumptions? Makes the line "same loss on both tracks" in RESULTS 2.1 | the same as loss_along_bend.py | no |
| `first_half_line.py` | Line of the road from the launch to jump 2 on A, in four pieces: launch, air1 (gap before the loop), loop, takeoff2 | photos/loop.npz (clips/loop_shape.py) | no |
| `fit_loop.py` | Speed from the launch ramp through the loop to jump 2: an energy balance fitted to the measured times and speeds | route/route.json (first_half_line.py), clips/sections.json (launch_times.py), photos/ramp.npy | no |
| `speed_profile.py` | Joins all fits to one speed curve from the launch to jump 3 and adds up where the speed goes | loopfit.json (fit_loop.py), fitmu.json (fit_friction.py) | no |
| `edge_speed.py` | Speed at the edge before jump 3 for every single launch. Makes the first row in RESULTS 1.3 | the same as loss_along_bend.py | no |

\* Set `JFD12_PRIVATE` to an empty folder. All numbers this script needs are typed in it. The result goes to the empty folder.

The others import these files, they are not scripts of their own:

- `launch_reader.py`: reads the real pictures of one launch, cut out of the clip

## Notes

- **The law.** On the wall the car loses speed by friction, `v dv/ds = -mu v²/R - c g - g dh/ds`: friction value times the force that presses the car against the wall, rolling loss, and height. Before that it loses a part of its speed at the first contact after jump 2, out of sight.
- `tracker.py` runs once with `NEWOCC=1`. This makes the maps of what hides the car. `fit_outline.py` stops after the given number of seconds and goes on at the next call. We called it four times, with 45, 48, 48 and 48 seconds. To skip the search, copy `car_shape.json` to `work/route/par.json`.
- [`friction_second/`](../friction_second/) is a second, separate evaluation. Both read the same places of the car from `track_all.py`, but the fit is a different one.

## Weak points

- `car_shape.json` is the end of a search that was stopped by time. Another computer will end at slightly other numbers.
- The knots of the driving line in `car_line.py` and the friction per group in `edge_speed.py` are typed in from earlier outputs.
- After tidying up, only `car_line.py` was run again.
