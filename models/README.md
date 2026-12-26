# 3D models

All files are glTF binary (`.glb`): metres, y points up. Any glTF viewer opens them, Blender too. They hold shapes and plain colours only. There are no photo textures inside.

| File | What it is | Size of the mesh |
|---|---|---|
| `jfd12_track_and_car.glb` | clean model of track A and the car: every part drawn again in Blender by the scripts in [`code/model/`](../code/model/README.md), from numbers measured in the photos | 319,771 triangles |
| `photo_mesh_A.glb`, `photo_mesh_B.glb` | raw photo meshes, made by Apple's Object Capture from 193 of 200 and 105 of 108 phone photos. The surface is as this software gave it. Only the table and the room were cut away, the size was set and the colours were removed | about 77,000 triangles each |
| `lidar_closeup_A.glb`, `lidar_closeup_B.glb` | one quick close-up scan of the middle of each track with the LiDAR scanner of an iPhone 16 Pro and the app Scaniverse; table and room cut away | about 15,000 triangles each |

## Good to know

- **How good is each model?** Tools, settings and errors in one table: [LiDAR against photos](../benchmarks/lidar_against_photos/README.md#which-tools-which-settings-which-error).
- **Size.** The size of both photo models comes from the phone scan of the whole track A. It may be off by 0.7%, and could be confirmed only to about 2.5%.
- **Small details.** The raw photo meshes round edges by 2 to 3 mm. Gap and drop at jump 3 were therefore measured in the photos, not in the mesh. See `../data/jump_3_shape.csv`.
- **Raw mesh of B.** The thin landing lip at jump 3 is missing in `photo_mesh_B.glb`, so its gap looks far too wide. That is a flaw of the mesh, not of the toy.
- **LiDAR close-ups.** They show only the middle of the track, because only that part was scanned. What is missing around it is not an error of the scanner. Their corners sit on a 5 mm grid, so finer details are not in them.
- **Different origins.** The photo meshes and the LiDAR close-ups have another origin than the clean model. Move them by x -29.0, y +20.5 and z +33.7 mm to lay them onto it.
- **Leftovers around the toy.** About 1% of the triangles of the two photo meshes are not the toy: mostly grey webs that the software stretched from its lower edges towards the table. `../benchmarks/lidar_against_photos/background_triangles.json` lists them. A few flat scraps of the table top are left too, together about 22 cm² on A and 12 cm² on B.
- **Clean model.** The road, the walls and the supports were measured in the photos, with the photo mesh as a guide. Undersides, clips and hidden parts are simplified. The car was fitted to 11 close-up photos: its outline is typically 0.3 mm off (at worst 1.9 mm), its print 0.1 mm. What one sees through its clear shell and from below is simplified, and the small brand logo on the roof was left out. How each part was made, and how to build the file again: [`code/model/`](../code/model/README.md).
