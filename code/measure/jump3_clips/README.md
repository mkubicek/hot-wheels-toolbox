# Jump 3 in the clips, first analysis

The car is followed picture by picture over the green ramp, through the air and onto the lower road. This gives the third row of the speeds in [RESULTS](../../../docs/RESULTS.md) 1.3 and the first column of the landing places in 1.5.

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `cut_launches.py` `0 89` | Cuts jump 3 and the landing of every launch out of the clips, without loss, and drops the repeated pictures | **launch clips**, clips/takeoff.json | no |
| `picture_shift.py` | Shift of every launch's picture against the picture the camera was fitted on. The tripod moves a little | cache/ (cut_launches.py), clips/still_&lt;clip&gt;.png | no |
| `first_outline.py` `'{"yaw":0,"b":0}' shape_a.json` | Fits the simple car outline to 176 flight pictures of 16 launches at once | cache/, bgshift.json | no |
| `track_single.py` `shape_a.json raw/ A-D-1` | First track of the car: every picture is fitted on its own, starting from the picture before | shape_a.json (first_outline.py), cache/, bgshift.json | no |
| `road_kick.py` | Finds the jolt of the lower road when the car lands on it. It gives the time of the first touch | cache/, bgshift.json | no |
| `track_start.py` `car_outline_first.json trk3 A-D-1` | Track of the whole launch with the finer car model. Gives the starting values for nose_on_ramp.py | raw/ (track_single.py), cache/, wall.npz (road_kick.py), car_outline_first.json | no |
| `nose_on_ramp.py` | Place of the nose on the green ramp in every picture, against one mean picture of the nose per clip | trk3/ (track_start.py), cache/, car_outline_first.json | no |
| `track_outline.py` `car_outline.json trk6 A-D-1` | Main track of the car without roll: outline of the car model against the mask, all pictures of a launch together | raw/ (track_single.py), cache/, wall.npz (road_kick.py), car_outline.json | no |
| `nose_places.py` | Turns the nose places of nose_on_ramp.py from pixels into mm along the ramp and joins them to the track of the car | nosetmp.npz (nose_on_ramp.py), trk6/ (track_outline.py) | no |
| `ramp_speed.py` | Speed on the green ramp for every launch: one straight line through the places of the rear axle | nosetmp.npz, trk6/ | no |
| `launch_numbers.py` | Numbers of every launch: speed, times, angles, first touch, speed after the landing | trk6/, nosetmp.npz, wall.npz, clips/takeoff.json | no |
| `car_colours.py` | Learns the colours of both cars from the pictures, one set for a steep and one for a level car | scal.pkl (launch_numbers.py), trk6/, cache/ | no |
| `track_roll.py` `trk7 all A-D-1,A-E-2,B-D-3,B-E-4` | Track of the landing with roll: the painted car against the pictures, all pictures of a launch together | trk6/ (track_outline.py), scal.pkl (launch_numbers.py), atlas.npz (car_colours.py) | no |
| `take_off_speed.py` | Speed at take-off: one straight line through the centre of mass over ramp and flight, until the first touch | scal.pkl (launch_numbers.py) | no |
| `speed_limits.py` | Speed needed to get past jump 3, from the jump tracking. Makes "C1 on B 0.88" in RESULTS 1.3 | scal.pkl (launch_numbers.py) | no |
| `limits_per_group.py` | Limit speed of jump 3 where all or none of a group got past, and a check of the speed scales of A and B | scal.pkl (launch_numbers.py) | no |
| `same_limit.py` | Does track A need more speed at jump 3 than track B? One limit for both tracks against one limit each | scal.pkl (launch_numbers.py) | no |
| `sudden_loss.py` | The sudden loss of speed after the first touch: a broken line through the places of the centre of mass | scal.pkl (launch_numbers.py) | no |
| `landing.py` | The landing with roll: median curves per group, and the rear wheels against the edge of the lower road | trk7/ (track_roll.py), scal.pkl | no |
| `far_rear_wheel.py` | Where the low rear wheel comes down, measured from the edge of the lower road | trk7/ (track_roll.py), scal.pkl | no |
| `standing_cars.py` | Places of the 14 cars that stop in sight, from the mean of their last pictures | trk6/, trk8/ (track_roll.py), atlas.npz | no |
| `final_places.py` | Final place of the stopped cars, from the strips along the lower road, in the last quiet moment before the car is lifted | clips/lo_&lt;clip&gt;_&lt;launch&gt;.npz (clips/lower_road_strips.py), scal.pkl, rest.pkl | no |
| `launch_results.py` | Joins all tracks of a launch and writes its results: speeds, angles, landing, end, and the motion picture by picture | scal.pkl, trk6/, trk7/, trk8/, rest.pkl, lorest.pkl | no |
| `medians.py` | Median curves and numbers per group. Makes the row "tracking of the jump" in RESULTS 1.3 | launches.json (launch_results.py) | no |
| `collect_results.py` | Collects the results of the jump tracking in one file, with limits and errors | medians.json (medians.py), launches.json (launch_results.py) | no |

The others import these files, they are not scripts of their own:

- `launch_reader.py`: pictures of jump 3 and the frame of the jump
- `simple_car.py`: first, simple model of the car, the camera near jump 3, the mask "car or not", and the fit of a pose to one picture
- `car_model.py`: the finer car model: 15 cross-sections and four wheels, and the fit of a pose with five numbers
- `road_contact.py`: heights of the ramp and of the lower road, how deep a pose cuts into them, and the time of the first touch
- `ramp_tools.py`: orange of the car in a picture, and the pose of the car while both axles stand on the green ramp
- `painted_car.py`: the car with its own colours: colour over length and angle around the long axis, drawn by rays from the camera
- `colour_tables.py`: colour tables of the cars without gaps, and the mix between the steep and the level table
- `split_limit.py`: numbers of all launches, and the limit that sorts passes and stops with the fewest mistakes

## Notes

- Set `OMP_NUM_THREADS=1`. The scripts with a clip name run once for every clip: `A-D-1`, `A-E-2`, `B-D-3`, `B-E-4`.
- After `car_colours.py`, `track_roll.py` runs twice: as in the table, and for the cars that stop with `NF=36 ST=14` in front and `trk8 stall ...` behind. Then run `launch_numbers.py` again.
- `car_outline_first.json` and `car_outline.json` are the shape of the car: heights and width at 15 places along its length. The second one also has the wheels, as measured in [`car/`](../car/).
- Two launches are left out: 1-12 (the view was blocked) and 3-06 (the car ran tail first).
- How each miss ended (dived, bounced, slid back) was seen by eye and is typed in `launch_results.py`.

## Weak points

- The search for the car shape had more steps than there are here. `car_outline.json` is its result.
- `collect_results.py` holds many numbers that were typed in from the other outputs.
- The near wall hides the wheels when the car lands. The place of the rear wheel is concluded from the position of the car. Its systematic error is 2.5 mm.
- Not run again after tidying up: the first step needs the cameras from [`clips/`](../clips/), and these files no longer exist.
