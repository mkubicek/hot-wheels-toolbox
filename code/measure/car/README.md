# The car

Length, width, wheelbase, height of the axles and direction of the wheels, from a clip of each car turned under the camera. The simulations and the second analysis of jump 3 use these numbers.

Only the scripts marked "yes*" run without the private photos and clips. The others show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `base_outline.py` | One reference picture of the underside of each car, and the outline of its flat metal base, read by hand | **underside clips**: each car is turned in the hand under the camera, seen from below | no |
| `register_frames.py` `c1 8 0 1` | Maps every n-th picture of an underside clip onto the reference picture by the flat metal base (SIFT and RANSAC) | **underside clips**, ref_&lt;car&gt;.png, poly_&lt;car&gt;.npy (base_outline.py) | no |
| `match_cars.py` | Finds the same marks on the metal bases of both cars. Both are castings from the same mould | ref_c1.png, ref_c2.png, poly_c1.npy, poly_c2.npy (base_outline.py) | no |
| `align_cars.py` | Aligns the reference pictures of both cars exactly, by the edges of the whole base plate | ref_c1.png, ref_c2.png, refmatch.npz (match_cars.py) | no |
| `joint_calibration.py` | Calibrates both underside clips together: one plate for both cars, one focal length, a pose for every picture | reg_*.json (register_frames.py), H12.npy (align_cars.py) | no |
| `underside_pictures.py` `f 1 0 2.3` | Median pictures of both cars from below in one system of coordinates, 0.05 plate units per pixel | **underside clips**, the files of joint_calibration.py | no |
| `underside_crops.py` | Straightened pictures of a part of the car from below, for every calibrated picture of the clips | **underside clips**, um_f.npz (underside_pictures.py) | no |
| `tail_and_nose.py` | **Result**: length of the car. Place and height of tail and nose from the parallax between the pictures from below | underside_crops.py with its files | no |
| `wheel_angles_by_frame.py` | Angles of wheels and axles of both cars in every calibrated picture from below | underside_crops.py with its files | no |
| `wheel_angles.py` | **Result**: how far the wheels of both cars point inwards or outwards, and how much they wobble | toe.pkl (wheel_angles_by_frame.py) | no |
| `car_heights.py` | **Result**: heights of axles, wheels and body of the car from ten close-up pictures and the known shape of its base | hand_picks.py | yes* |
| `mass_model.py` | **Guess**: mass, centre of mass and inertia of the car from a model with thin walls. The car was never weighed | nothing | yes* |
| `return_frames.py` | Finds the pictures in which the car crosses the open place in front of the starter after a lap (clips of track B) | **launch clips** 3 and 4, clips/launch_list.py | no |
| `return_pictures.py` `1240 1235 1225 1218` | Mean picture of the car at fixed places in front of the starter, from about 20 returns, on a three times finer grid | **launch clips** 3 and 4, ret.pkl (return_frames.py) | no |
| `size_in_clips.py` | **Result**: size of the car in mm. Fits the wire model to the mean pictures of the car in front of the starter | clips/cam2_B-D-3.json, cam2_B-E-4.json (clips/clip_cameras.py) | no |
| `car_numbers.py` | **Result**: all numbers of the car with errors, and its side view. Input of the second analysis of jump 3 | massmc.npz (mass_model.py), wheel_angles.json (wheel_angles.py) | no |

\* Set `JFD12_PRIVATE` to an empty folder. All numbers this script needs are typed in it. The result goes to the empty folder.

The others import these files, they are not scripts of their own:

- `plate_tools.py`: tools for the calibration by the flat metal base of the car
- `hand_picks.py`: points on the car in close-up pictures, read by eye
- `wire_model.py`: wire model of the car in plate units, from the measurements of this folder

## Notes

- Result: 69.8 mm long, wheelbase 44.0 mm, 30.8 mm wide. The metal base of the car is flat and serves as a ruler. Its true size comes from the clips, where the track gives the scale.
- `register_frames.py` runs for `c1` and for `c2`.
- After tidying up, everything except `size_in_clips.py` was run again on the private clips. All results were the same as before.

## Weak points

- **The mass is a guess.** Nobody weighed the car. `mass_model.py` assumes the wall thickness and gives 30 ± 4 g.
- **The length may be 1.3 mm too much.** The close-up photos behind the [3D model](../../model/README.md) say about 68.5 mm. The simulations use 69.8 mm. How little this changes: `code/simulate/jump_2d/shorter_car.js`.
- The points in the close-ups were clicked by eye (`hand_picks.py`).
- When `size_in_clips.py` made its size, the slope of the road under the car had the wrong sign, so the nose of the model stood 2.6 degrees too high. It is corrected now, but could not be run again. With made-up cameras the size changes by 0.1% or less.
- Two of the three estimates of the true size are only typed in `car_numbers.py`. Their scripts are not here.
