# Shape of jump 3 from the photos, second measurement

A separate check of [`jump3_photos/`](../jump3_photos/): own points, own bundle adjustment, own lines. It gives the numbers in brackets in [RESULTS](../../../docs/RESULTS.md) 1.4.

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `find_points.py` `A 0 1` | Finds SIFT points around jump 3 in the photos | **photos** | no |
| `match_points.py` `A 0 1` | Finds the same point in pairs of photos | ft/. The two numbers: this worker, number of workers (0 1 = do all pairs) | no |
| `bundle_adjustment.py` `A A.npz` | Own bundle adjustment: cameras and 3D points together, from the matches | ft/ and gm/. A third argument 0 or 1 takes only every second photo (for a check) | no |
| `edge_lines.py` `A A.npz j_A.pkl` | Brightness across the edges of the ramp and the road and across the first slots, in every photo | **photos**, A.npz or B.npz, photos/A_guide.npz (what hides what) | no |
| `road_lines.py` `A A.npz k_A.pkl` | The same for more lines: slot 3, and the creases and wall tops along the ramp and the road | **photos**, A.npz or B.npz, photos/A_guide.npz (what hides what) | no |
| `groove_lines.py` `A A.npz g_A.pkl` | The same for the arrows pressed into the floor of the ramp: thin dark lines | **photos**, A.npz or B.npz, photos/A_guide.npz (what hides what) | no |
| `ramp_and_road.py` | **Result**: second measurement of gap, drop and slopes at jump 3, same photos (in brackets in the table of 1.4) | j_, k_, g_ files of both tracks | no |

The others import these files, they are not scripts of their own:

- `cameras.py`: cameras of the photos in the frame of jump 3
- `moved_cameras.py`: moves the own cameras into the common frame of the two tracks
- `line_fit.py`: fits all lines of both tracks together, with a small correction for every photo

## Notes

- All but the last script run once for A and once for B. `find_points.py` and `match_points.py` stop after about 50 seconds. Start them again until nothing is left.
- 98 photos of A and 97 of B were used. The points miss the photos by 0.45 pixels.

## Weak points

- It uses the same photos and the same scale as the first measurement. An error of the size would be in both.
- Not run again after tidying up.
