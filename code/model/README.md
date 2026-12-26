# 3D model of the track and the car

These scripts build the clean 3D model of track A and the car. The finished file is [`models/jfd12_track_and_car.glb`](../../models/). Here you can see how each piece is made, change it, and build the file again.

```sh
blender -b --factory-startup -P code/model/build.py
```

This takes about 15 seconds and needs no graphics chip. The new file is `out/model/jfd12_track_and_car.glb`. Git ignores the folder `out/`.

You need [Blender](https://www.blender.org). We used 5.0.1. Nothing has to be installed into it. On a Mac the program is `/Applications/Blender.app/Contents/MacOS/Blender`. You can start the scripts from any folder.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `build.py` | builds all six parts and writes them as one GLB file | Blender | yes |
| `compare.py` | says how far a new model is from the finished one, part by part | Blender, the result of `build.py -- --pieces` | yes |
| `replace_car.py` | puts a newly built car into the finished model and leaves the track as it is, byte for byte | a car made with `build.py -- --parts car --car-at-origin` | yes |

Options stand behind two dashes: `blender -b --factory-startup -P code/model/build.py -- --parts car --out car.glb`. The option `--help` explains them.

## The other files

| File | Content |
|---|---|
| `parts/bends.py` | the two blue bends with their green ends, slots, clips and brackets |
| `parts/loop.py` | the loop with its clips, its green end up to jump 2, the splash screen |
| `parts/base.py` | the orange road near the table: launch ramp, return road, the straight lane into the motor box, clips and arms |
| `parts/motor.py` | the motor box with battery cells, switch, disc and the two booster wheels |
| `parts/frame.py` | the navy frame, the tray on the table, the green supports |
| `parts/car.py` | the car: clear shell with print, what one sees inside, metal base, four wheels that can turn |
| `data/*.json` | measured numbers. The first line of each file says what they are and where they come from |
| `shapes.py` | building blocks for all parts: boxes, plates with holes, tubes, cuts, round edges |
| `glb.py` | writes and reads GLB files |

**Units.** All numbers are millimetres. y points up, x and z lie in the table plane, the table top is at y = 20.5. The parts that stand askew have their own axes. Their files explain them. The GLB file is in metres.

## Is the new model the same as the finished one?

Almost. The input files of three parts were lost. Their numbers were read back from the finished model, so small differences are left. This is what `compare.py` says:

| Part | Pieces | Triangles | Largest distance of a corner point | Surface that is more than 0.05 mm away |
|---|---|---|---|---|
| car | 27 | 55,795 | 0.001 mm | none |
| motor | 81 | 43,026 | 0.007 mm | 0.03% |
| frame | 13 | 51,376 | 0.008 mm | 0.1% |
| loop | 52 | 48,252 | 0.07 mm | 0.04% |
| bends | 88 | 63,277 | 0.22 mm | 0.1% |
| base | 52 | 58,380 | 0.43 mm | 0.4% |

- All together: 320,106 triangles, the finished model has 319,771. Names, colours, order and turning points of the nodes are the same.
- **One place differs by 6 mm, and there the new model is the better one.** It is the underside of the arm between the return road and the motor box (`base_arm`). In the finished model a wrong face covers a strip of the hollow. You see it only from below.
- To get there we changed two pieces in `parts/base.py`, the arm and the ladder-shaped bracket. With the numbers read back, Blender left a rest of a cutter standing on the arm and a hole beside the road. Now both pieces are cleaned before their edges are rounded.

## How the shape was measured

The scripts that did this are not here. They need the photos and the uncut scan, which show a private room. This is what they did:

1. **Start.** Photo mesh A gives the rough shape in millimetres, see [METHODS](../../docs/METHODS.md), section 1. It rounds edges by 2 to 3 mm and has lumps, so it was used only as a guide.
2. **Edges of the road.** Every few millimetres a plane was laid square across the road. For every point of this plane the photos were asked: does an edge run along the road through this point? Where many photos agree, there is an edge. Four edges were followed along each road and smoothed: both feet and both rims of the walls.
3. **Loop.** It lies in one flat plane. A curve whose bending changes only slowly was fitted to its rims in the mesh. Its size was checked in the photos, at the border between orange and background.
4. **Splash screen.** It is a flat sheet, bent round one axis. The bend came from the mesh, the outline from photos that were laid flat onto it.
5. **Motor box, frame, supports.** Photos were pulled straight onto the plane of each face. The corners were read off there. Corners off these planes were found from several photos at once.
6. **Car.** Fitted to 11 close-up photos all round it. The pattern of the cloth under the car gave the places of the camera, 104 pictures of a film of the same scene helped. The scale comes from the wheelbase. Wheelbase, wheel radius and the distance between the wheels are those measured before in [`../measure/car`](../measure/car/README.md), because the films and the simulation rely on them. The outline of the shell is typically 0.3 mm off in these photos, at worst 1.9 mm. The print is typically 0.1 mm off, also in 12 pictures of the film that were not used for it. Chrome, base and wheels were only compared by eye. Seats, dashboard and frames inside are roughly as in the photos. The underside is older and simpler; it was read off the launch clips and one public video of the same car.

AI models did most of this work and wrote the part scripts. Each part was checked by laying it over the photos. How well the clean model fits photos that were not used for any model: [LiDAR against photos](../../benchmarks/lidar_against_photos/README.md), section 1.

## Known weak points

- **Only track A.** There is no clean model of B.
- **Many corners were read off by eye.** The tables do not say which photo a number comes from.
- **Undersides, clips and hidden places are simplified.** Colours are rough. Logos and stickers of the track were left out on purpose. The car carries its print, because one knows it by that, but not the small brand logo on its roof.
- **Lengths along the lower bend** in `data/bends_parts.json` may be off by up to 0.1 mm. The shape is not affected.
- **Another version of Blender may cut and round differently.** Then `compare.py` shows larger distances. The cuts are sensitive: a change of 0.01 mm in one number can leave a hole. Look at the model after every change.
- The file has plain colours only. The soft shadows of the ghost replay are added by [`../replay/pack_model.py`](../replay/).
