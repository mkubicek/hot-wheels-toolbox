# Shape of jump 3 from the photos, first measurement

Gap, drop and slopes of jump 3 on both tracks ([RESULTS](../../../docs/RESULTS.md) 1.4). The edges of the two plastic parts are straight lines in space. They are found in all photos at once, while every photo may still move a little.

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `part_shift.py` `B - A4 rsB` | Finds how far the blue road and the green ramp sit from the places of another run, each part on its own | ba_&lt;run&gt;.npz, **photos**, cameras | no |
| `adjust_rounds.py` `A - A8 jump3_photos/tmpl_rsA1.npz` | Adjusts cameras and edges in rounds: cut profiles, find edges, fit, and again with a smaller window | **photos**, cameras (jump_frame.py), the start lines tmpl_&lt;...&gt;.npz | no |
| `compare_runs.py` `A8:Ah1b A8:Ah2b` | Compares the edges of two runs after the best fit of movement, turn and size | ba_&lt;run&gt;.npz | no |
| `refine_cameras.py` `C1 A - A8 ba_A8` | Last step of the adjustment: goes on from adjusted cameras and holds the photos closer to their first calibration | **photos**, cameras, cam_&lt;cameras&gt;.npz, &lt;shape&gt;.npz | no |
| `start_lines.py` | Start lines for the last runs of both tracks, from the runs F1 (A) and E1 (B) | ba_F1.npz, ba_E1.npz | no |
| `lip_outlines.py` `lipI1.pkl A:I1:0,0,0:0,0,0` | Cuts profiles across the edge of the ramp and the landing edge out of every photo of a run | cam_&lt;run&gt;.npz, photos | no |
| `behind_joint_lines.py` `A I1 farA 0 0 0` | Corners and wall tops behind the first joint of the lower road, in short pieces | photos, cam_&lt;run&gt;.npz | no |
| `lip_points.py` `lipI1.pkl:lipH1.pkl ...` | Exact place of the ramp edge and the landing edge at five places across the road, from outlines and front views | the files of lip_outlines.py | no |
| `smooth_surfaces.py` | Smooth surfaces through the measured edges: height of the ramp and of the lower road at every place | lips_all.txt (lip_points.py), ba_&lt;run&gt;.npz of the last runs | no |
| `average_runs.py` | **Result**: gap and drop of jump 3 as the mean of the last runs, with the spread between runs and between photo halves | lips_all.txt (lip_points.py) | no |
| `zone_surface.py` | The surface of jump 3 on both tracks: ramp, lower road, and the road behind the first joint | shape_model.py with its files, farA.json (behind_joint_lines.py) | no |
| `geometry_file.py` | Writes the shape of jump 3 for the other scripts and for the simulations: profiles, edges, slots, walls, errors | zone_surface.py and shape_model.py with their files | no |
| `key_numbers.py` | **Result**: the numbers of jump 3 with their total errors, chapter 1.4 of RESULTS | geometry.json (geometry_file.py) | no |

The others import these files, they are not scripts of their own:

- `jump_frame.py`: frame of jump 3 and the cameras of the photos in it
- `edges_first.py`: straight edges of the two plastic parts at jump 3: the first guess, read by hand
- `edges.py`: list of all edges with their type and the viewing angles from which they can be used
- `edge_profiles.py`: cuts colour profiles across every edge in every photo
- `moved_cameras.py`: applies the movements found by the adjustment to the cameras, saves and loads cameras
- `line_profiles.py`: colour profiles across any line in space, from all photos with adjusted cameras
- `adjustment.py`: the adjustment: seven numbers for every photo (movement, turn, focal length) and the end points of all edges, fitted together
- `camera_movement.py`: whole movement of the photos since the first calibration, and the equations of the fit. For refine_cameras.py
- `find_line.py`: finds a straight edge of the plastic near a guessed line
- `shape_model.py`: shape of jump 3 on both tracks from the measured lines

## The runs

The fit was started several times from different lines and cameras, and with half of the photos. The spread between the runs is the main part of the error. `tmpl_...`, `ba_...` and `cam_...` are files in `work/jump3_photos/`.

1. **Move the lines of A onto B and onto the photo halves:** `part_shift.py` with `B - A4 rsB`, `A 1 A4 rsA1`, `A 2 A4 rsA2`, `B 1 A4 rsB1`, `B 2 A4 rsB2`.
2. **Adjust in rounds:** `LIM=1.6 adjust_rounds.py B - B1 jump3_photos/tmpl_rsB.npz`. Then with `SKIP='j_mid j_l' WINS='4 2.5 2 2 1.6'`: `A - A8` from `tmpl_rsA1`, `A 1 Ah1b` from `tmpl_rsA1`, `A 2 Ah2b` from `tmpl_rsA2`; and with `LIM=1.6` too: `B - B2` from `tmpl_rsB`, `B 1 Bh1b` from `tmpl_rsB1`, `B 2 Bh2b` from `tmpl_rsB2`.
3. **Check:** `compare_runs.py A8:Ah1b A8:Ah2b Ah1b:Ah2b A8:B2 B2:Bh1b B2:Bh2b`.
4. **Refine:** `refine_cameras.py` with
   - `C1 A - A8 ba_A8`, `C2 A - A7 ba_A7`, `D1 B - B1 ba_B1`, `D2 B - B2 ba_B2`
   - halves: `Ch1 A 1 Ah1b ba_Ah1b`, `Ch2 A 2 Ah2b ba_Ah2b`, `Dh1 B 1 Bh1b ba_Bh1b`, `Dh2 B 2 Bh2b ba_Bh2b`
   - from the first cameras: `E1 B - - ba_D2`, `F1 A - - ba_C2`, `Eh1 B 1 - ba_E1`, `Eh2 B 2 - ba_E1`, `Fh1 A 1 - ba_F1`, `Fh2 A 2 - ba_F1`
   - after `start_lines.py`: `H1 B - - start_B`, `Hh1 B 1 - ba_H1`, `Hh2 B 2 - ba_H1`, `I1 A - - start_A`, `Ih1 A 1 - ba_I1`, `Ih2 A 2 - ba_I1`
5. **Lips** (the two edges of the gap) for every run of step 4: `lip_outlines.py lip<run>.pkl <track>:<run>:<shift>:<shift>` with the shifts `0,0,0:0,0,0` on A and `-0.4,0.2,0:-1.5,-1.2,0` on B, and `HALF=1` or `HALF=2` for the halves.
6. **Road behind the joint:** `behind_joint_lines.py A I1 farA 0 0 0` and `B H1 farB -0.5 -1.4 0.8`.
7. **All lips in one table:** `lip_points.py lipI1.pkl:lipH1.pkl lipF1.pkl:lipE1.pkl lipC1.pkl:lipD1.pkl lipC2.pkl:lipD2.pkl lipIh1.pkl:lipHh1.pkl lipIh2.pkl:lipHh2.pkl > work/jump3_photos/lips_all.txt`.
8. The last five scripts of the table.

## Weak points

- **The very first steps are missing.** The runs A3 to A7 made the start files `ba_A4` and `ba_A7`. They were runs of `adjust_rounds.py` too, but their first lines came from scripts that are not here.
- The corners of the side walls were found with `find_line.py` and then typed in `shape_model.py` and `zone_surface.py`.
- The errors in `geometry_file.py` are typed. They come from comparing the runs above. `key_numbers.py` adds the error of the scale (0.7%).
- Not run again after tidying up.
