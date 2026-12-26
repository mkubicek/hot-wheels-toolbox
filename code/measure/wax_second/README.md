# Wax test, two checks

Two other ways to time the same runs, without 3D model and without camera: lines across the road in the picture, and the sound of the landings. Both are in the text of [RESULTS](../../../docs/RESULTS.md) 1.7. The pitch of the motor is the third check.

Only `motor_pitch.py` runs without the private clip. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `car_spot.py` `0 34` | Finds the car as a coloured spot in every real picture of the upper bend | **wax clip**, wax/clock.npz | no |
| `mean_way.py` | Mean way of the car in the picture, from jump 2 through the upper bend to just behind jump 3 | timer/trk/ | no |
| `unroll_road.py` `0 34` | Rolls the road out into a straight strip and adds up the change of the picture across the road | **wax clip**, wax/clock.npz, timer/mean_way.npy | no |
| `car_edges.py` | Front and rear end of the visible car along its way, for every real picture and run | timer/kym/ | no |
| `still_per_run.py` `0 34` | One quiet picture of the track for every run, taken while the car is out of the way | **wax clip**, wax/clock.npz | no |
| `toy_shift.py` | How far the toy moved in the picture during the wax test: shift, turn and stretch of its parts for every run | timer/still/ | no |
| `line_times.py` | **Result 1.7**, "lines in the picture": time of the car between fixed lines across the upper bend | timer/edges.npz, shift.npz, mean_way.npy, wax/clock.npz | no |
| `sound_of_clip.py` | Sound of the wax clip in real time. The clip is slowed down five times, so the sound is played five times faster | **wax clip** | no |
| `launch_sounds.py` | Time of the launch sound of every run: the steepest rise of the level near the time read by eye | sound/sound.npy | no |
| `landing_sounds.py` | Times of the landings of the car in the sound of every run | sound/sound.npy, launches.npy | no |
| `sound_of_landings.py` | **Result 1.7**, "sound of the landings": time from the landing in the upper bend to the landing behind jump 3 | sound/sound.npy, landings.npz | no |
| `motor_pitch.py` | **Result 1.7**, "the motor was not faster after the wax": pitch of the motor in the 32 runs with the motor on | nothing | yes |

The others import these files, they are not scripts of their own:

- `run_pictures.py`: pictures of one run of the wax clip, counted in real pictures
- `landing_candidates.py`: steps in the sound level that can be a landing of the car

## Notes

- The first seven scripts need `work/wax/clock.npz` from [`wax/picture_clock.py`](../wax/picture_clock.py).
- "Lines in the picture" is the time from the landing in the upper bend to its end. "Sound of the landings" is the time from the landing in the upper bend to the landing behind jump 3, so it contains the jump. The last group of the sound also contains run 33, which is not counted elsewhere.
- **After tidying up, both chains were run again on the private clip.** Every printed number was the same as before.

## Weak points

- `motor_pitch.py` starts from typed values, one for each run. The analysis of the sound that made them has about ten more scripts and is not here.
- The landings in the sound were picked by eye among the candidates of `landing_candidates.py`. Then their time was measured.
