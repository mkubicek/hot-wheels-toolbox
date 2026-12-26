# Jump 3 in the clips, second analysis

A separate check of [`jump3_clips/`](../jump3_clips/) with another method: the car rolls off the edge as plain mechanics, and this motion is fitted to the edges in all pictures of a launch at once. It also holds the comparison by time ([RESULTS](../../../docs/RESULTS.md) 1.3: 223 ms).

Only the scripts marked "yes*" run without the private photos and clips. The others show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `repeated_pictures.py` | Marks the repeated pictures of every launch with the rule of the first analysis | **launch clips**, photos and clips as for clips/long_strips.py | no |
| `rolling_model.py` | The car rolls off the edge as plain mechanics. This motion is fitted to the edges in all pictures of a launch | jump3_photos/geometry.json, car/result.json | no |
| `track_launches.py` `0 89` | Fits the rolling model to every launch and reads the place of the tail after the landing | **launch clips**, theirrep.npz (repeated_pictures.py), jump3_clips/launches.json (only for the start values), jump3_photos/geometry.json, car/result.json | no |
| `launch_speeds.py` | Speeds of all launches in the second analysis of the jump, and the limits that sort them | all_&lt;first&gt;.json (track_launches.py), jump3_clips/launches.json | no |
| `landing_places.py` | Where the rear axle comes down. Makes the column "Second analysis" of the last table in RESULTS 1.5 | the same as launch_speeds.py | no |
| `speed_after_touch.py` | How much of its speed the car keeps right after the nose touches the lower road (RESULTS 1.5) | the same as launch_speeds.py | no |
| `nose_reaches_edge.py` | A speed scale without the camera: at which speed does the nose just reach the edge of the lower road? | jump3_photos/geometry.json, car/result.json | no |
| `collect_results.py` | Collects the results of this second analysis with their errors | nothing | yes* |
| `all_times.py` | Puts the times and speeds of all analyses side by side for every launch | clips/takeoff.json (clips/read_times.py), friction/launch.json (friction/edge_speed.py), clock.json (friction/clock_offset.py), jump3_clips/launches.json, speeds.json (launch_speeds.py) | no |
| `same_road_times.py` | Times for the last 24 cm of road before the edge, sorted per group. Makes the second table of RESULTS 1.3 | all_speeds.json (all_times.py) | no |
| `one_limit.py` | Does track A need another speed at jump 3 than track B? One limit for both on the time for the last 24 cm of road | all_speeds.json (all_times.py), jump3_clips/launches.json | no |
| `way_after_touch.py` | Way of the car in the 5 pictures after the nose touches, against the 5 pictures before, for A and B at equal time | all_speeds.json (all_times.py), jump3_clips/launches.json | no |

\* Set `JFD12_PRIVATE` to an empty folder. All numbers this script needs are typed in it. The result goes to the empty folder.

The others import these files, they are not scripts of their own:

- `camera_and_places.py`: camera of the launch clips, places near jump 3, and a reader for the clips
- `outline_tracker.py`: outline of the car model against the edges of the picture
- `ramp_edge.py`: shape of the green ramp and its edge, from the photo measurement
- `landing_road.py`: height of the lower road, its front edge, and the room between road and car
- `tail_places.py`: place of the car after the landing, from its tail end above the near blue wall

## Notes

- In the outputs "mine" is this second analysis, "theirs" or "claimed" is the first one.
- It needs the shape of jump 3 (`work/jump3_photos/geometry.json`) and the car (`work/car/result.json`).
- **The row "second analysis of the jump" in RESULTS 1.3 holds the speeds of the first analysis times 1.025.** This factor is the scale correction that the second analysis found. Its own medians are 0.74 (A, C1), 0.88 (A, C2), 0.86 (B, C1) and 0.95 m/s (B, C2).
- `../last_24_cm_times.json` holds the times that `same_road_times.py` prints. With them [`check_results.py`](../check_results.py) can repeat the sorting by one time limit.

## Weak points

- `collect_results.py` holds typed numbers. "80 and 97% of the speed are left" is a judgement between two readings (67 against 90%, and 85 against 102%).
- After tidying up, only `collect_results.py` was run again.
