# Pictures and films

These scripts draw everything in [`figures/`](../../figures/) except the ghost replay and the picture of the photo app: the 3D films, the charts and the heat map. They also check that the wheels in the films turn the right way.

"Runs" means: runs with the data in this repository.

| Script | What it does | Needs | Runs |
|---|---|---|---|
| `opener.py` | film: the typical run at jump 3 of track A, first among glass cars, then alone and seen from behind. The film shows the second shot first | Blender | yes |
| `lap_with_names.py` | step 1 of the film "one lap with names": the car drives a calm lap on track B and leaves a bright line. At the end everything but the upper bend and jump 3 gets darker | Blender | yes |
| `lap_with_names_text.py` | step 2: writes each name when the car is there | step 1, ffmpeg | yes |
| `forty_launches.py` | step 1 of the film "forty launches": the first ten launches of each combination of car and batteries on track A, 40 in all, one car after the other at jump 3 | Blender | yes |
| `forty_launches_text.py` | step 2: the cars that got stuck as see-through copies, and the two counters | step 1, ffmpeg | yes |
| `upper_bend.py` | step 1 of the film "where the speed goes" (`upper_bend.mp4`): the upper bend from above, once the dark toy, once only the pink light of its road | Blender | yes |
| `upper_bend_text.py` | step 2: two cars, the pink road, a falling box plot for each track, the words | step 1, ffmpeg | yes |
| `thousand_jumps.py` | step 1 of the film "1,000 simulated jumps": two jumps close up, then the camera flies back until all 1,000 are in the picture | Blender | yes |
| `thousand_jumps_text.py` | step 2: the words, 40 filmed jumps of car C2, and the speed it needs. Also saves the last picture of the film | step 1, ffmpeg | yes |
| `all_launches_layers.py` | step 1 of the film "All 80 launches at once": track, depth and glow | Blender | yes |
| `all_launches_film.py` | step 2: 80 lights, the speed chart, the lead of track B, the text | step 1 | yes |
| `fpv_lap.py` | film: one lap behind the car, like a tiny racing drone. The line of the car is measured, its speed is made up. `flight.py` holds the motion | Blender | yes |
| `scan_comparison.py` | film: LiDAR scan against photo mesh in grey clay | Blender | yes |
| `reconstruction.py` | film: photos, points, finished model. With `--hold`: step 1 of the scene "bundle adjustment", 80 pictures in which all points and all cameras stand still | Blender, **private** point cloud and camera positions | no |
| `lines_of_sight.py` | step 2 of that scene: lines of sight from the cameras first miss 11 matched points, then they meet there | `reconstruction.py --hold`, **private** matched points, camera positions and point cloud | no |
| `error_panels.py` | film: LiDAR close-up, photo mesh and clean model side by side. The outline of the toy, measured in photos, lights up in the colour of their errors | | yes |
| `heat_map.py` | step 1 of the heat map: where track A eats speed | Blender | yes |
| `heat_map_labels.py` | step 2: title and labels | step 1 | yes |
| `chart_launches.py` | chart: every launch as one mark | | yes |
| `chart_gap.py` | chart: jump 3 from the side, true to scale | | yes |
| `chart_wax.py` | chart: friction before and after the wax | | yes |
| `chart_speeds.py` | chart: average speed in the upper bend, three box plots: track A, track B, track B after the wax | | yes |
| `chart_sound.py` | chart: the pitch of the motor | ffmpeg, **private** sound recordings | no |
| `cut_films.py` | joins the pictures into films with captions | ffmpeg, all pictures of a film | yes: `opener`, `all_launches`; no: `scan_to_model` |
| `previews.sh` | smaller moving copies of four films, for the README of the repository | ffmpeg, img2webp | yes |
| `check_rolling.py` | check: do the wheels of the 3D car roll without slipping? | Blender | yes |
| `check_wheels.py` | check: do the wheels turn the right way in the finished pictures? | pictures of `opener.py` | yes |

`render_data.py`, `stage.py`, `style.py`, `lettering.py` and `flight.py` are not scripts. The others import them: reading data, Blender helpers, colours and fonts, words and film files for the square films, the motion of `fpv_lap.py`.

## How to run

You need [Blender](https://www.blender.org) 5.0 (we used 5.0.1), [uv](https://docs.astral.sh/uv/) and, for sound and films, ffmpeg. On a Mac the program `blender` is `/Applications/Blender.app/Contents/MacOS/Blender`. uv fetches the Python packages by itself. Start from any folder. The scripts find the data by their own place.

A quick look at a few small pictures, 1 to 20 seconds for each line. The first start of a script takes longer, because uv fetches the packages:

```sh
blender -b --factory-startup -P code/render/opener.py -- --pictures 120 --width 640 --samples 8
blender -b --factory-startup -P code/render/lap_with_names.py -- --pictures 193,346 --width 540 --samples 8
uv run code/render/lap_with_names_text.py --pictures 193,346
blender -b --factory-startup -P code/render/forty_launches.py -- --pictures 0,150,275 --width 640 --samples 8
uv run code/render/forty_launches_text.py --pictures 150,300
blender -b --factory-startup -P code/render/upper_bend.py -- --width 270 --samples 8
uv run code/render/upper_bend_text.py --pictures 120,305
blender -b --factory-startup -P code/render/thousand_jumps.py -- --pictures 248 --width 540 --samples 8
uv run code/render/thousand_jumps_text.py --pictures 359
blender -b --factory-startup -P code/render/heat_map.py -- --width 640 --samples 12
uv run code/render/heat_map_labels.py
uv run code/render/chart_launches.py
uv run code/render/chart_speeds.py
uv run code/render/error_panels.py --pictures 134
```

Six finished films, together about 80 minutes on an Apple M3 Max:

```sh
blender -b --factory-startup -P code/render/opener.py
blender -b --factory-startup -P code/render/lap_with_names.py
uv run code/render/lap_with_names_text.py
blender -b --factory-startup -P code/render/forty_launches.py
uv run code/render/forty_launches_text.py
blender -b --factory-startup -P code/render/upper_bend.py
uv run code/render/upper_bend_text.py
blender -b --factory-startup -P code/render/thousand_jumps.py
uv run code/render/thousand_jumps_text.py
blender -b --factory-startup -P code/render/all_launches_layers.py
uv run code/render/all_launches_film.py
uv run code/render/cut_films.py opener all_launches
```

The scripts with `_text` in their names write their films themselves. Of these six, only the opener and the film of all launches need `cut_films.py`.

Everything lands in `out/render/`, which git ignores. Each script explains its options with `--help`. For Blender scripts it stands behind the two dashes: `blender -b --factory-startup -P code/render/opener.py -- --help`.

`chart_launches.py` and `all_launches_film.py` show the first ten launches of each combination of track, car and batteries, 80 in all. With `--first 0` they show all 89.

If you own the private recordings, put them into one folder and set `JFD12_PRIVATE` to it. The first lines of `chart_sound.py`, `reconstruction.py` and `lines_of_sight.py` say which files they look for.

The scene "bundle adjustment", on an Apple M3 Max about 1.5 minutes for step 1 and 15 seconds for step 2:

```sh
JFD12_PRIVATE=<folder> blender -b --factory-startup -P code/render/reconstruction.py -- --hold
JFD12_PRIVATE=<folder> uv run code/render/lines_of_sight.py
```

`error_panels.py` needs no Blender and no private data. One picture takes about 10 seconds, all 135 take 5 to 10 minutes with 3 processes on an Apple M3 Max.

## What is real in these pictures, and what is not

- **Opener.** The solid car is the typical run on track A. Each glass car is one filmed launch with its own speed and its own way of failing. When a glass car starts is **not** real: the starts are spread out, so that single cars can be told apart. After the edge the paths are partly calculated. The white bar shows how far the rear wheels come down before the edge of the landing: 8 to 10 mm in the typical run, 8.8 mm on average in the films ([RESULTS.md](../../docs/RESULTS.md), 1.5). Its label rounds that to 1 cm. The film shows this moment four times slower than the rest, so that there is time to read.
- **One lap with names.** The pace of the car is made up: calm, and slow over the jumps, so that there is time to read the names. A lap takes 8 s here. The real car needs about 3 s and is fastest right behind the motor. The car stays on the line of the typical run on track B: the road and the flight over jump 3 are measured, the flights over jumps 1, 2 and 4 are calculated. The toy is the clean model. It was measured on track A, track B has nearly the same shape. Jump 4 makes no trouble and has no name in this film. The car is white, because orange stands for track A in our pictures. The rollers of the motor stand still.
- **Forty launches.** Three things are filmed: how each launch ended, how fast its car came to the edge, and how the 23 cars fell into the gap. Only the last moments of some falls are calculated. The 17 cars that got stuck follow the middle path of all launches that ended like this. Where they stand is measured for 9 of them and estimated for the other 8, so 17 cars show only 12 outlines. The order and the starts are made up: in reality 4 to 14 seconds lie between two launches. The film starts three times slower than reality and gets up to twice as fast. Both cars are drawn alike: all 20 launches of C1 fell in, and 3 of the 20 of C2. All 42 launches that count on track A give the same picture: 24 fell in, 18 got stuck.
- **Upper bend from above.** Cars and boxes follow the speed curves of the first ten launches of each combination, 40 for each track. The spread inside a track is measured, the level of each track is fitted, so the film is no second measurement of A against B ([data/README.md](../../data/README.md)). That all launches pass the beginning of the bend together is arranged. Each drawn car is at the average place of its 40 launches, at 0.4 times its size, and the two lanes are made up. "−1.8 m/s" is calculated by the script: the middle speed on track A falls from 2.71 m/s at 1700 mm of the way to 0.90 m/s, when its cars are at 2288 mm on average. Counted up to 2300 mm it is 1.8 m/s too, up to 2350 mm it would be 1.9. On track B the loss is 1.64 to 1.67 m/s, depending on where the bend is said to end. That could be 1.6 or 1.7, so it has no number. The pink is fitted as well: its colour comes from the typical run of car C2 on track A, its strength from the average of all 80 launches. It is not true to scale.
- **All launches.** The timing up to jump 3 comes from the films. Falls after it are calculated. The two tracks run on two halves of the road only to tell the lights apart. The lead is the mean of four comparisons, each with the same car and the same batteries on both tracks ([RESULTS.md](../../docs/RESULTS.md), 1.2). Up to the upper bend the tracks differ by only 4 ms and the batteries by 31 to 47 ms, so in the data the two fields run mixed there. The two lanes hide that. Lights that pass close behind a part of the toy, or behind the tower at the end of the upper bend, shine through it, only a little darker.
- **1,000 jumps.** The field is pure simulation: the slowest cars in the column on the far left, the fastest on the far right, and every car with its own small launch errors. This car was chosen because it fits the films, so the film explains our launches, it does not confirm them. A track turns light green if its car has landed and still rolls faster than 0.25 m/s, else grey. Many cars on green tracks stop later, see [the data page](../../data/simulated_1000_jumps.md). The close-up shows number 10 (0.80 m/s) and number 831 (1.00 m/s) of these jumps, five times slower than in reality. The slow one falls. Only 29 of the 521 failed jumps end like that, 22 of them below 0.81 m/s, all others get stuck. The place within a column means nothing, and the moments at which the cars start are made up. The 40 dots are filmed: car C2, on each track the first ten launches with each set of batteries. For them, light green means that the car got past jump 3 and round the lower bend: 0 of 20 on track A, 20 of 20 on track B. Their speeds are fitted. The white line stands half way between the fastest dot that failed (0.909 m/s) and the slowest one that got past (0.918 m/s). That is our estimate of what this car needs, it was not measured. "4 cm/s too slow" is the distance from the mean of track A, 0.871 m/s, to this line.
- **Speeds in the upper bend.** Ten runs of car C2 with cells E in each box. Track A comes from the launch clips of the morning, and its level is fitted. Track B, before and after the wax, comes from another film, made in the evening of the same day at another place and measured in another way. So only the step to the wax (+3%) is from one film. In the launch clips track B was 10% ahead of track A, not 16% as here, see [LIMITS.md](../../docs/LIMITS.md#limits-of-the-wax-test). The runs after the wax are the last ten of 22. All 22 together are hardly faster than before (1.71 against 1.70 m/s). The scale starts at 1.4 m/s, so the steps look larger than they are. The candle is only a drawing.
- **Lines of sight.** The places of the cameras and of the 11 points are measured. The rest explains an idea. How far the lines miss at the start is invented: 30 to 75 mm, so that everybody can see it. The real ones missed by a few millimetres at most. How they come together is invented, too: in the calculation the cameras and the points move, here only the lines do. Which cameras look at a point is chosen by chance, and some lines go through a part of the toy.
- **Errors of the three models.** "Scaniverse LiDAR" is one quick scan with this app, "Object Capture" is photogrammetry by Apple. "Refined, redrawn" is the clean model: exact cameras from SIFT points and bundle adjustment, then every part drawn again in Blender ([settings and conditions](../../benchmarks/lidar_against_photos/README.md#which-tools-which-settings-which-error)). Colours and numbers are measured, see [the test](../../benchmarks/lidar_against_photos/README.md#only-the-part-that-the-lidar-close-ups-show). Only the colour is the error, not the gap between a point and the grey model: in the test every model had its own best camera, in the picture all three stand at the same place. A photo has no depth, so each point is drawn on the outline of the clean model or of the photo mesh, whichever was closer. The numbers come from eight photos, four of each track. The points come only from the four photos of track A, because the grey models are those of track A. Single points can be further off than the worst photo.
- **Heat map and glow.** A fit for car C2 on track A, not a measurement at every place. The colour scale is bent, so that small losses show at all.
- **Typed numbers.** "−1.8 m/s" in the heat map, and the "0.5 m/s" of the loop there and in the film of all launches, are not calculated by the scripts. They are the speed of the typical run on track A before a part minus the speed behind it: upper bend 2.69 to 0.92 m/s (from 1700 to 2300 mm of the way), loop 3.79 to 3.26 m/s (from 540 to 1450 mm). In [RESULTS.md](../../docs/RESULTS.md) the loop has 0.6 m/s, because there the effect of height is taken out. The films of all launches and of the upper bend calculate their 1.8 m/s from the speed curves.
- **More detail** in [`data/render/README.md`](../../data/render/README.md).

## Known weak points

- Tested on one computer only: macOS, Apple M3 Max, Blender 5.0.1. The scripts also look for NVIDIA, AMD and Intel graphics chips and else use the processor. That was never tried.
- Blender 5.0 prints warnings about `Material.use_nodes`. They are harmless now, but Blender 6.0 will need a change there.
- Two runs do not give exactly the same pixels, because the graphics chip adds up the light in a different order. In our tests the mean difference was below 0.15 of 255.
- The published charts use the font Helvetica Neue, which comes with macOS. Other systems take another font, and the text may run into something.
- `error_panels.py` needs the package embreex, which has no version for Linux on ARM.
- `check_wheels.py` says something only where the wheel is large and fully visible, and only in pictures of the finished size (1280 px). The right picture numbers are in its first lines.
