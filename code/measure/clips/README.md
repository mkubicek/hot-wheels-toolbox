# Measuring in the launch clips

When does the car pass each place, in all 89 launches? This gives "A against B" ([RESULTS](../../../docs/RESULTS.md) 1.2) and three of the checks in 1.8.

Only the scripts marked "yes*" run without the private photos and clips. The others show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `bend_line.py` | Driving line of the car through the upper bend, from the photo model of A | photos/A_guide.npz | no |
| `camera_start.py` `A-D-1 A <clip> <second>` | First estimate of where the phone stood in a launch clip and which way it looked | one picture of **launch clips**, photos/pf&lt;track&gt;/, pm_&lt;track&gt;.npz: points on the toy whose place in mm is known from the photos | no |
| `clip_cameras.py` | Final cameras of the four launch clips, all fitted together with one common lens (METHODS 3) | cam_&lt;clip&gt;.json, still_&lt;clip&gt;.png (camera_start.py), photos/pf&lt;track&gt;/, pm_&lt;track&gt;.npz | no |
| `bend_strips.py` | Position-over-time pictures of all 89 launches: jump 2, upper bend, jump 3 | **launch clips**, cam2_&lt;clip&gt;.json, photos/path.npz, p6_loop_end_Ax.json, p6_green_end_Ax.json (edges of the road at the two jumps, road_pieces.py) | no |
| `bend_speeds.py` | When nose and tail of the car pass each place of the upper bend, and the speed there | st_&lt;clip&gt;_&lt;launch&gt;.npz (bend_strips.py), photos/path.npz | no |
| `bend_delay.py` | Where the car on A falls behind the car on B: time since a place at the start of the upper bend, place by place | st_&lt;clip&gt;_&lt;launch&gt;.npz, bend.json (bend_speeds.py), photos/path.npz | no |
| `bend_comparison.py` | Effect of the track and of the car on the speed in every part of the upper bend, at equal speed before it | delay.npy, nose.json, bend.json, photos/path.npz | no |
| `loop_shape.py` | Shape of the big loop from the photo model: circle, axis and sideways drift of the channel | photos/A_toy.npz, A_guide.npz | no |
| `launch_ramp_line.py` | Driving line on the launch ramp through six points that were read by hand from the 3D model | nothing | yes* |
| `launch_strips.py` | Position-over-time pictures of all launches from the launch ramp through the loop to jump 2 | **launch clips**, cam2_&lt;clip&gt;.json, photos/ramp.npy, loop.npz, path.npz, p6_loop_end_Ax.json | no |
| `launch_times.py` | Time at which the car passes the launch ramp, the top of the loop and jump 2, for all launches | up_&lt;clip&gt;_&lt;launch&gt;.npz (launch_strips.py), st_&lt;clip&gt;_&lt;launch&gt;.npz (bend_strips.py), table.json | no |
| `jump_2_strips.py` | Flat strips along jump 2 and the upper bend, in which nose and tail of the car can be seen in every picture | **launch clips**, cam2_&lt;clip&gt;.json, photos/path.npz, p6_loop_end_Ax.json | no |
| `jump_2_speed.py` | Speed in jump 2, measured from nose and tail together | ns_&lt;clip&gt;_&lt;launch&gt;.npz (jump_2_strips.py) | no |
| `lower_road_strips.py` | Position-over-time pictures of all launches from jump 3 along the lower bend | **launch clips**, cam2_&lt;clip&gt;.json, photos/lowroad.npz, path.npz, p6_green_end_Ax.json | no |
| `long_strips.py` | One long position-over-time picture per launch, from jump 2 to the lower bend, on one clock | **launch clips**, cam2_&lt;clip&gt;.json, the driving lines | no |
| `read_times.py` | Passing times of nose and tail for every launch: upper bend, green ramp, jump 3, lower road | on_&lt;clip&gt;_&lt;launch&gt;.npz (long_strips.py), sections.json (launch_times.py), photos/path.npz | no |
| `compare_tracks.py` | How much slower the car is on A than on B, place by place, at equal launch speed. Makes RESULTS 1.2 | sections.json (launch_times.py), takeoff.json (read_times.py), photos/path.npz | no |
| `camera_view_check.py` | Can the different camera view of A and B fake a speed difference? Makes "0.1%" in RESULTS 1.8 | cam2_&lt;clip&gt;.json, photos/path.npz, T_B_to_A.npy, p6_green_end_Ax.json, p6_loop_end_Ax.json | no |
| `drift_check.py` | Do the cars get slower or faster during a clip? Makes "+0.11 ± 0.10% per launch" in RESULTS 1.8 | sections.json (launch_times.py), takeoff.json (read_times.py) | no |
| `bend_sway.py` | How far the upper bend sways while the car runs through. Makes "2.4 to 3.0 mm" in RESULTS 1.8 | **launch clips**, cam2_&lt;clip&gt;.json, takeoff.json | no |

\* Set `JFD12_PRIVATE` to an empty folder. All numbers this script needs are typed in it. The result goes to the empty folder.

The others import these files, they are not scripts of their own:

- `launch_list.py`: when every one of the 89 launches starts, and how it ended. Read by eye from the four launch clips
- `clip_reader.py`: reads the clips and turns places in mm into pixels. Nearly all scripts that work with the clips import it
- `loop_line.py`: driving line of the car through the big loop

## Notes

- `launch_list.py` holds the start time and the score of every launch. Both were read from the clips by eye.
- The idea of a "strip": the pixels along the road of one picture become one line of a new picture, the next picture gives the next line. In it the car is a slanted band, and the slope is its speed.
- The view on A and on B is not quite the same. `camera_view_check.py` shows what this does to the comparison: 0.1% on the green ramp.
- The car lands after jump 2 out of sight of the camera. The times start behind that place.

## Weak points

- The clips are slow motion, and about every fifth picture is a repeat. If `bend_strips.py` takes out the wrong one, a time is off by one picture (8 ms).
- After tidying up, only `launch_ramp_line.py` was run again. The others need the 3D models and cameras from [`photos/`](../photos/), and these files no longer exist.
