# The page of the ghost replay

These files build [`replay/ghost-replay.html`](../../replay/): two cars drive through a 3D model of the track at the same time, one with the typical run on A, one with that on B. What you see and how to use the page stands in [`replay/README.md`](../../replay/README.md).

```sh
uv run code/replay/build_page.py
```

This takes a few seconds. The new page is `out/replay/ghost-replay.html`. The script says whether it is the same as the finished page. Git ignores the folder `out/`.

You need [uv](https://docs.astral.sh/uv/) and [bun](https://bun.sh). We used bun 1.3.12. The first run downloads three.js, after that no internet is needed. You can start the scripts from any folder.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `build_page.py` | joins texts, program, motion and 3D model to one HTML file | bun | yes |
| `pack_model.py` | works out soft shadows and packs the 3D model for the page | | yes |

The second script is only needed if you change the 3D model. Without it, the packed model is taken from the finished page.

```sh
uv run code/replay/pack_model.py out/model/jfd12_track_and_car.glb     # made by code/model/build.py, about 20 seconds
uv run code/replay/build_page.py --model out/replay/model.bin
```

## The other files

| File | Content |
|---|---|
| `page/index.html` | the frame: texts, buttons, style. On its own it only says "Loading" |
| `page/app.js` | the program: scene, cars, coloured stripes, camera, chart |
| `page/camera_path.json` | direction of the camera in the view "Follow": time in s, azimuth and elevation in degrees. A search found it: from there both cars can be seen as well as possible, and the camera moves smoothly |
| `page/package.json` | the version of three.js |
| `page/licence_apache_2.0.txt` | licence of the room light, which three.js took over from Google's model-viewer. It goes into the page |
| `motion.json` | the typical run on both tracks, see below |

## Where the motion comes from

The script that made `motion.json` is not here. It needs measurements taken from the recordings, and some of them were lost. This is what it did, for car C2:

1. **Launch ramp, loop, upper bend, green ramp.** The speeds come from the friction fit to the filmed times, 22 launches on A and 24 on B. See [METHODS](../../docs/METHODS.md), section 6. The speed before the rollers, 0.74 m/s, is a guess, and so is the way it rises between them.
2. **Jumps 1, 2 and 4.** The car flies from one end of the road to the next as gravity wants it. This is calculated.
3. **Jump 3.** This is the middle path of the tracked launches, with the tilt of the car. On A these are the launches in which the car got stuck, on B those in which it drove on. See METHODS, section 5.
4. **Lower bend and way back, only B.** This is calculated. Friction was chosen so that the filmed times come out right: the time at the end of the lower bend, and 3.18 s for the whole lap (the middle of 12 laps). The speed at the end of the bend was matched as well as possible.
5. **Joining.** Where two sources meet, place and tilt were blended over about 0.03 s. Then the car was moved until no wheel reaches into the road or the walls of the 3D model: by up to 7 mm on the launch ramp and in the loop, less elsewhere.

`h` in the file is the speed that the road takes away, without the effect of height. The sudden loss at the landing after jump 2 is a value of the fit too: this place is hidden in the films. It is drawn over the first 35 mm. At jump 3 the loss is spread over the way on which the car brakes.

### Keys of motion.json

Places are mm in the frame of the 3D model: y points up, the table top is at y = 20.5.

| Key | Content |
|---|---|
| `dt` | time between two rows, 1/480 s |
| `cars.A`, `cars.B` | one row for each moment. `n` number of rows, `p` place of the car (the point on the road between its axles), `f` forward, `u` up, `v` speed in m/s, `s` way since the start, `part` part of the route, `h` speed lost per 10 cm in m/s, `null` = not known |
| `marks` in both runs | the time in s at which each part of the route begins |
| `lines` | the road in eight pieces, one row about every 3 mm. `p` its middle, `u` up, `w` to the right, `wl` and `wr` the left and right edge, `hh` height of the road above `p` at ten places across: five for the stripe of A, five for that of B. `tA` and `tB` say when the car passes, `hA` and `hB` how much speed it loses there |
| `car`, `note`, `new` | not used by the page |

The two runs are also in [`data/render/`](../../data/render/) as tables, with the same numbers: `typical_run_A.csv` and `typical_run_B.csv`.

## Take pictures of the page with a program

Set `window.CAPTURE = true` before the page loads. Then it does not start by itself. When `RP.ready` is true, these commands work:

| Command | What it does |
|---|---|
| `RP.set(1.05)` | shows the moment 1.05 s. `RP.END` is the last one |
| `RP.mode('whole')` | changes the view: `follow`, `whole` or `bend` |
| `RP.look(1.05, 150, 35, 450, [-120, 255, -70])` | your own camera, here jump 3 from the front: moment, azimuth and elevation in degrees, distance in mm, point it looks at |

## Is the new page the same as the finished one?

Yes, byte for byte, if you use the same version of bun. Another version may give the variables other short names.

If you pack the model again, the soft shadows change a little, because the GLB file holds rounded directions. For 3% of the points they differ by more than 2 of 255. In pictures of the page we found no visible difference: 0.05 of 255 on average.

## Known weak points

- **Motion that is not measured looks like the rest.** The page says so only for the way back.
- **Both cars drive on the model of A.** There is no clean model of B. Its gap and drop at jump 3 differ by about 1 mm.
- **The rollers of the motor** turn at a speed that only looks right.
- **Not tested on a real phone.** We opened the page in Chromium, Firefox and WebKit (the engine of Safari) on a Mac, in Chromium also in a window as small as a phone.

## Licences of others

- [three.js](https://threejs.org) 0.180.0 draws the scene. It has the MIT licence. `build_page.py` writes its text into the page, in front of the program.
- The room that lights the scene, `RoomEnvironment`, is a part of three.js. It is based on `EnvironmentScene` of Google's [model-viewer](https://github.com/google/model-viewer), which has the Apache License 2.0. `build_page.py` writes that text into the page too.
