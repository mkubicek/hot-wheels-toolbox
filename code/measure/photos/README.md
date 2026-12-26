# Measuring in the photos

From 308 photos (200 of A, 108 of B) to 3D models of both tracks in millimetres, exact cameras, and the joints of the upper bend.

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `scale_from_lidar.py` | Finds the size and the upright direction of the photo map of track A by laying it onto the phone scan | photos_A/model.npz: points and camera positions of all photos in units of their own, made by code/capture/tools/mapper.py; scan_A.glb, the phone scan | no |
| `photos_for_builder.py` `A` | Collects the photos of one track for the model builder, Apple's Object Capture | **photos** | no |
| `import_model.py` `photos/outA <model.obj> A` | Moves a finished photo model into the frame of the toy: millimetres, y up, origin as in the photo map | the output folder of code/capture/tools/recon.swift with its poses.json, the .obj model in it, shots.json | no |
| `camera_places.py` `A photos/outA` | Writes where the camera stood for every photo that the model builder has placed, in the frame of the toy | &lt;track&gt;_full.npz, &lt;track&gt;_sim.npz, shots&lt;track&gt;.json, poses.json in the folder of the builder | no |
| `close_holes.py` `A` | Cuts the toy out of the photo model and closes holes in the plain road surfaces | &lt;track&gt;_full.npz | no |
| `compare_tracks.py` `A B` | Lays the photo model of B onto the model of A and measures how every part of the toy sits on the two copies | A_toy.npz, B_toy.npz | no |
| `export_usdz.py` `A <model.obj> <target file>` | Writes the finished photo model of one track as a USDZ file in true size, only the track | &lt;track&gt;_full.npz, &lt;track&gt;_faces.npz, the .obj model of the builder with its texture | no |
| `find_points.py` `A` | Finds striking points in every photo of one track (SIFT), first step of the exact camera calibration | **photos**, &lt;track&gt;_poses.json | no |
| `match_points.py` `A` | Finds the same points in different photos. The 3D model tells where a point must appear in the other photo | pf&lt;track&gt;/ (find_points.py), &lt;track&gt;_poses.json, &lt;track&gt;_full.npz | no |
| `calibrate_photos.py` `A A` | Exact position, focus and lens shift of every photo: a bundle adjustment of its own | pf&lt;track&gt;/, pmatch_&lt;track&gt;.npz, &lt;track&gt;_poses.json | no |
| `grey_copies.py` | Saves a grey, upright copy of every photo, so that the next scripts can read parts of it fast | **photos**, &lt;track&gt;_poses.json | no |
| `joint_places.py` | Places and directions of the four road joints of the upper bend, read by hand from the photos of A | A_toy.npz (only for the height of the road at each joint) | no |
| `joint_views.py` `"1st blue"` | Flattens every photo of one road joint onto the plane of the road | joints.json, &lt;track&gt;_toy.npz, gray/, the photos and their cameras (photo_tools.py) | no |
| `joint_heights.py` `"1st blue" A` | Measures one road joint in all photos: how the slot edges move with the viewing direction | joints.json, gray/, the photo list and the cameras | no |
| `joint_steps.py` `1st_blue A` | Step in the road at one joint of the upper bend, in mm (RESULTS 1.8, "Joints in the upper bend") | gap_&lt;joint&gt;_&lt;track&gt;&lt;half&gt;.npz (joint_heights.py) | no |
| `wall_views.py` `"1st blue" A` | Flattens every photo of the outer wall of the upper bend at one joint | joints.json, A_toy.npz, T_B_to_A.npy, gray/, the photo list and the cameras | no |
| `wall_seams.py` `1st_blue A` | Finds the dark line of a wall joint in every flattened photo and saves the brightness across it at four heights | wall_&lt;joint&gt;_&lt;track&gt;&lt;half&gt;.npz (wall_views.py) | no |
| `wall_steps.py` | Step and gap of the wall joints in the upper bend (RESULTS 1.8, "Joints in the upper bend") | ws_&lt;joint&gt;_&lt;A, A1, A2, B, B1, B2&gt;.npz (wall_seams.py; 1 and 2 are the halves of the photos) | no |
| `road_places.py` | The flat pieces of road that road_pieces.py measures; places read by hand | joints.json | no |
| `road_pieces.py` `green_end A` | Exact place, tilt and direction of one flat piece of road from all photos | places.json, cal_&lt;track&gt;&lt;half&gt;.json, T_B_to_A.npy, gray/, the photo list | no |
| `lower_road.py` | Height of the lower blue road along its middle line on both tracks | &lt;track&gt;_guide.npz, T_B_to_A.npy | no |

The others import these files, they are not scripts of their own:

- `lidar_scan.py`: reads a phone scan of a whole track: points in mm, triangles and the colour of every point
- `photo_tools.py`: tools for all measurements in the photos: list of photos, projection, 3D model, and flat views of a patch of road

## Notes

- Everything with a track name runs once for A and once for B. Between `photos_for_builder.py` and `import_model.py` Apple's Object Capture builds the model, see [`code/capture`](../../capture/) (13 to 32 minutes on the graphics chip of a Mac).
- **Half tests.** `calibrate_photos.py A A1 0 2` and `A A2 1 2` use every second photo. With these cameras the joints and walls were measured again. How far the halves differ gives the errors.
- `road_pieces.py` measured the road pieces at the two jumps for the clips. The runs with the ending `x` use the calibrated cameras of A (`cal_Ax.json` is a copy of `cal_A.json`).

## Weak points

- The places of joints and road pieces were read from the photos by eye (`joint_places.py`, `road_places.py`).
- All sizes hang on one step, `scale_from_lidar.py`. The size may be off by 0.7%.
- After tidying up, only `scale_from_lidar.py` (201.3 mm per unit, as before) and `photos_for_builder.py` were run again. The others need the 3D models and cameras of the first run, and these files no longer exist.
