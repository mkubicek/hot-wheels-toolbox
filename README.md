# Hot Wheels toolbox

Unofficial: a private hobby project, [not connected to Mattel](#not-official).

**Why does a toy car stop at the third jump?**

We have two copies of the same motorised track, the Hot Wheels JFD12 "Mid-Air Crash". On track A the car stopped at jump 3 in every filmed launch. On track B it often finished the lap. So we filmed, measured, scanned and simulated both. This page shows what we found and where to read more.

<a href="replay/README.md"><img src="figures/previews/ghost_replay.webp" alt="Slow motion of the same car on both tracks. On track A it falls behind in the upper bend and gets stuck at jump 3. On track B it drives a full lap." width="720"></a>

*The same car on both tracks. You can drive this yourself and look around: [ghost replay](replay/README.md).*

**On this page:**

- [In short](#in-short)
- The investigation: [the track](#the-track), [1 the test](#1-the-test), [2 the motor](#2-the-motor), [3 the gap](#3-the-gap), [4 the upper bend](#4-the-upper-bend), [5 the missing speed](#5-the-missing-speed), [6 candle wax](#6-candle-wax)
- [3D models](#3d-models), [benchmarks](#benchmarks), [films](#films)
- [What this does not show](#what-this-does-not-show)
- [All documents](#all-documents), [try it](#try-it), [repeat the test with your own track](#repeat-the-test-with-your-own-track)
- [What is not in here](#what-is-not-in-here), [how it was made](#how-it-was-made), [licence](#licence)

## In short

| | Track A | Track B |
|---|---|---|
| Complete laps, first 10 launches of each combination | 0 of 40 | 18 of 40 |
| Complete laps, all launches that count | 0 of 42 | 20 of 45 |
| Complete laps with the same car (C2), all that count | 0 of 22 | 18 of 22 |
| Gap at jump 3 | 60.0 mm | 60.9 mm |
| Speed of that car at jump 3. Our estimate: at least 0.91 m/s needed | 0.87 m/s | 1.00 m/s |

- **Not the motor.** It shoots the car out equally fast on both tracks, within 2%.
- **Not the gap.** It is not wider on A. The car arrives there too slowly.
- **The upper bend takes the speed,** about 1.8 m/s on A. Calculated from the films, the friction there is 8 to 17% higher on A than on B, depending on the fit.
- **Candle wax helped a little,** and only after a dozen runs. It was tried on B only.
- **This is not proven.** More friction in the bend of A is the best explanation left. It was found by ruling out others, and it says nothing about other copies of this toy.

Read [what this does not show](#what-this-does-not-show) before you quote a number.

## The track

<img src="figures/previews/lap_with_names.webp" alt="One slow lap on the track. The motor, the jumps and the upper bend are named when the car is there. At the end only the upper bend and jump 3 stay bright." width="480">

The motor shoots the car up the orange ramp, through the gap of jump 3 and round the big loop. Over jump 2 it flies into the blue upper bend. A short green ramp leads to jump 3: a gap of about 60 mm, with a drop of about 30 mm. Then come the lower bend, jump 4 and the way back to the motor.

| Short name | Meaning |
|---|---|
| A, B | the two copies of the track |
| C1, C2 | two cars of the same casting. C2 is the better one |
| D, E | two sets of batteries: Duracell, slightly more used, and Energizer, newer |
| combination | one track, one car and one set of batteries, so there are eight |

## 1. The test

We filmed 89 launches at 120 pictures per second, 10 to 13 for each combination.

![Every one of the 89 launches as a mark, in filmed order. Track A has only crosses, track B has 20 full laps, 18 of them with car C2](figures/launches_all.png)

Two launches do not count, because the motor was already off. On A no launch became a full lap: 0 of 42. On B it was 20 of 45. Most other pictures on this page show only the first 10 launches of each combination, 80 in all.

<img src="figures/previews/forty_launches.webp" alt="Forty launches on track A at jump 3, one car after the other. 23 fell in, 17 got stuck." width="480">

This is how the 40 of them on A ended: 23 cars fell down, 17 landed and got stuck.

**More:** [how we filmed and scored](docs/PROTOCOL.md) · [all counts](docs/RESULTS.md#11-complete-laps) · [the table of all launches](data/README.md)

## 2. The motor

Is motor A just weaker? Slower motors hum lower. So we recorded both with a phone, without a car.

![The hum of both motors after switching on, pitch in Hz over seconds. Motor A stays below motor B](figures/motor_sound_simple.png)

![Left: motor A spinning up, with its overtones. Right: the pitch of both motors with both sets of batteries, in Hz](figures/motor_sound.png)

Motor A hums 3 to 4% lower: 246.3 against 255.3 Hz with the Duracells, 255.2 against 262.8 Hz with the Energizers. Just before the filmed launches the difference was smaller. And motor A shoots the car out as fast as motor B, within 2%. So the launch is not the reason.

**More:** [all speeds and pitches](docs/RESULTS.md#16-motor-and-launch) · [how the sound was measured](docs/METHODS.md#7-motor-sound) · [test of the pitch trackers](benchmarks/pitch_trackers/README.md)

## 3. The gap

Is the gap at jump 3 wider on A? We measured it in the photos of both tracks.

![Jump 3 from the side, true to scale. The gap is 60.0 mm on track A and 60.9 mm on track B](figures/gap_at_jump_3.png)

No: the gap is 60.0 mm on A and 60.9 mm on B. The drop differs by 1 mm too. So the gap is not the reason either.

One thing stays open: on A the car loses more speed right after its nose touches the lower road. The road there is a bit flatter on A, but that explains only a part.

**More:** [shape of jump 3](docs/RESULTS.md#14-shape-of-jump-3) · [the jump itself](docs/RESULTS.md#15-the-jump-itself) · [how the photos were measured](docs/METHODS.md#1-photo-models)

## 4. The upper bend

Where does the car on A fall behind? Here are 80 launches at once.

![All 80 launches at once as lights on the track, with their speed. Between the start and the end of the upper bend the speed falls from 2.7 to 0.9 m/s on track A and to 1.0 m/s on track B](figures/all_80_launches.png)

At equal launch speed, A keeps up with B until jump 2. Then it falls behind in the upper bend: B gains 30 milliseconds there. On the ramp before jump 3 the car is 11% slower on A.

<img src="figures/previews/upper_bend.webp" alt="The upper bend from above. Two cars drive through it, the road turns pink where speed is lost, and two box plots fall. On track A the speed falls by 1.8 m/s." width="480">

![Where track A takes the speed: the upper bend 1.8 m/s, the loop 0.5 m/s](figures/where_the_speed_goes.png)

On A the car loses 1.8 m/s in this bend, more than anywhere else. It leans on the outer wall there. Calculated from the films, this wall has 8 to 17% more friction on A than on B, depending on the fit.

**More:** [where A falls behind](docs/RESULTS.md#12-where-a-falls-behind) · [the friction](docs/RESULTS.md#21-friction-on-the-outer-wall-of-the-upper-bend) · [how it was calculated](docs/METHODS.md#6-friction-fit) · [what else we checked](docs/RESULTS.md#18-checked-and-not-the-cause)

## 5. The missing speed

How much too slow is the car on A? We simulated 1,000 jumps, from slow to fast, and put the filmed ones below them.

<img src="figures/thousand_jumps_simulated.png" alt="1,000 simulated jumps from slow to fast: the slow ones fail, the fast ones get past. Below them 40 filmed jumps: on track A all are too slow" width="540">

Car C2 reaches jump 3 with 0.87 m/s on A and 1.00 m/s on B. By our estimate it needs at least 0.91 m/s. So on A it is about 4 cm/s too slow. The 40 dots are the first 10 launches of each combination with this car.

- On film, 0 of 53 launches below 0.91 m/s got past jump 3. Above 0.96 m/s it was 21 of 21, in between 6 of 13. These are all 87 launches that count. "Got past" means: landed and got round the lower bend.
- A simulation that was tuned to these films shows the same steep step. Of 1,000 jumps, 24 of 456 got past below 0.91 m/s and 332 of 336 from 0.96 m/s up, in between 123 of 208. Here a car counts as past if it has landed and still rolls.

**What would help?** The simulation says: as little friction as on B, the whole toy leaning 2 degrees forward, or a thin strip that makes the landing edge longer. None of this was tried on a toy.

**More:** [speed at jump 3](docs/RESULTS.md#13-speed-at-the-edge-before-jump-3) · [what the simulation says](docs/RESULTS.md#3-simulated) · [the programs](code/simulate/README.md) · [the 1,000 jumps as a table](data/simulated_1000_jumps.md)

## 6. Candle wax

Two AI models, asked independently, had recommended candle wax. We rubbed it on the outer wall of the upper bend and on the green ramp behind it, on B only.

![Friction in the upper bend of track B, one dot per run. First worse after the wax, then better](figures/wax_test.png)

That gave 20% more friction in the first run, 6% less in the last ten of 22. All 22 together: no clear gain. The car drove 10 complete laps in a row before the wax and 18 in a row after it.

<img src="figures/speeds_in_the_upper_bend.png" alt="Average speed of car C2 in the upper bend: track A 1.47 m/s, track B 1.70 m/s, track B with candle wax 1.76 m/s" width="480">

The same as speed: 1.70 m/s in the ten laps before the wax, 1.76 m/s in the last ten after it. The 1.47 m/s of track A come from the launch clips, filmed at another time and place. In those clips B was 10% faster than A, not 16% as in this picture.

**More:** [all numbers of the wax test](docs/RESULTS.md#17-wax-on-b) · [how we did it](docs/METHODS.md#9-wax-test-on-b) · [its limits](docs/LIMITS.md#limits-of-the-wax-test)

## 3D models

We measured the toy in three ways.

![The same part of the toy three times: LiDAR close-up, photo mesh, clean model](benchmarks/lidar_against_photos/results/side_by_side.png)

| Model | How it was made | Typical error in the middle of the toy |
|---|---|---|
| LiDAR close-up | one quick scan of each track, iPhone 16 Pro with the app Scaniverse | 6.4 mm |
| photo mesh | 193 phone photos of A and 105 of B, Apple's Object Capture | 2.0 mm |
| clean model | made from A only: exact cameras from SIFT points and bundle adjustment, then every part drawn again in Blender | 1.1 mm |

We tested them with the outline of the toy in eight photos that no model was made from. This is no ranking of LiDAR and photogrammetry: we had one toy, one quick scan of each track and one set of settings. And the photos won on shape, not on size: their size in millimetres came from a phone scan.

![Four moments of the photo app: walk to your left, move back a little, got it, 61 views still missing](figures/photo_app.png)

We took the photos of track B with a small web app of our own. It says where to stand, and when the phone is in the right place, the photo takes itself.

**More:** [the files and how to use them](models/README.md) · [LiDAR against photos](benchmarks/lidar_against_photos/README.md) · [how the clean model was built](code/model/README.md) · [the photo app](code/capture/README.md)

## Benchmarks

| Tool | Tested against | Result |
|---|---|---|
| [3D models](benchmarks/lidar_against_photos/README.md) | eight photos that no model was made from | the table above |
| [Pitch trackers](benchmarks/pitch_trackers/README.md) | made-up motor sounds with a known pitch | at most 0.4 Hz off in noise like ours |
| [Our second 2D engine for jump 3](benchmarks/simulation_engines/README.md) | MuJoCo, an open physics engine | 13 of 1,281 outcomes differ |
| [Simulated jumps](benchmarks/simulation_engines/README.md) | the filmed launches | got past in the model and on film: C1 on A 0% and 0%, C2 on A 16% and 0%, C1 on B 20% and 22%, C2 on B 96% and 100%. The model was tuned to these films, so this is no proof |

![How far three pitch trackers are off on made-up motor sounds. In noise like ours a few tenths of a Hz](benchmarks/pitch_trackers/results/synthetic_test.png)

![The same jump calculated in six ways. All need the same speed](benchmarks/simulation_engines/results/engines.png)

**More:** [all benchmarks and how to run them](benchmarks/README.md)

## Films

GitHub does not play films from a repository. Open one, click "View raw" and start the file you get.

| Film | What it shows |
|---|---|
| [ghost_replay](figures/ghost_replay.mp4) | the same car on both tracks at the same time |
| [lap_with_names](figures/lap_with_names.mp4) | one slow lap, with the names of the parts |
| [one_lap](figures/one_lap.mp4) | one lap from behind the car |
| [opener](figures/opener.mp4) | how the car gets stuck at jump 3 of track A, close up |
| [forty_launches](figures/forty_launches.mp4) | how 40 launches on track A ended |
| [all_80_launches](figures/all_80_launches.mp4) | 80 launches at once, with their speed |
| [upper_bend](figures/upper_bend.mp4) | how the speed falls in the upper bend |
| [thousand_jumps_simulated](figures/thousand_jumps_simulated.mp4) | 1,000 simulated jumps, from slow to fast |
| [scan_to_model](figures/scan_to_model.mp4) | from the LiDAR scan and the photos to the clean model |

All pictures and films are drawn from data, none is a photo or a film of the real toy. [This list](figures/README.md) says for each one what is measured, fitted, simulated or made up.

## What this does not show

- **How other copies behave.** We tested two. Nobody knows how many are like A and how many like B.
- **Which batteries are better.** Two used sets were compared, and one was newer.
- **Whether use wears the track out.** We did not measure wear. Both tracks were only days old, worked for some minutes and then showed the same problem.
- **Where the friction comes from.** We did not measure the surface of the wall.
- **Whether wax repairs A.** We tried it on B only.

The test has weak points too. The launches were not in random order, and an AI agent that knew the track did the scoring. [LIMITS](docs/LIMITS.md) names them all, also where our own analyses disagree.

## All documents

| You want to | Read |
|---|---|
| know how we filmed, scored and what went wrong | [Protocol](docs/PROTOCOL.md) |
| see all numbers | [Results](docs/RESULTS.md) |
| know how each number was measured | [Methods](docs/METHODS.md) |
| know what the numbers do not show | [Limits](docs/LIMITS.md) |
| work with the tables | [Data](data/README.md), [the 1,000 simulated jumps](data/simulated_1000_jumps.md), [data for the pictures](data/render/README.md) |
| use the 3D models | [Models](models/README.md), [how they were built](code/model/README.md) |
| open the ghost replay | [Replay](replay/README.md), [how the page was built](code/replay/README.md) |
| use a picture or a film | [Pictures and films](figures/README.md), [the scripts that draw them](code/render/README.md) |
| know how good the tools were | [Benchmarks](benchmarks/README.md): [LiDAR against photos](benchmarks/lidar_against_photos/README.md), [pitch trackers](benchmarks/pitch_trackers/README.md), [simulation engines](benchmarks/simulation_engines/README.md) |
| simulate jump 3 | [Simulation](code/simulate/README.md), [the test case in words](code/simulate/test_case.md) |
| take photos for a 3D model of your own | [Photo app](code/capture/README.md) |
| follow one measurement step by step | [Measuring](code/measure/README.md): [photos](code/measure/photos/README.md), [shape of jump 3](code/measure/jump3_photos/README.md) and its [second measurement](code/measure/jump3_photos_second/README.md), [launch clips](code/measure/clips/README.md), [jump 3 in the clips](code/measure/jump3_clips/README.md) and its [second analysis](code/measure/jump3_clips_second/README.md), [speed along the route](code/measure/speed_curves/README.md), [friction](code/measure/friction/README.md) and its [second fit](code/measure/friction_second/README.md), [motor sound](code/measure/motor_sound/README.md), [wax test](code/measure/wax/README.md) and its [two checks](code/measure/wax_second/README.md), [the car](code/measure/car/README.md) |

## Try it

```sh
git clone <this repository> && cd hot-wheels-toolbox
open replay/ghost-replay.html          # macOS; on other systems open the file in a browser
uv run code/measure/check_results.py   # recomputes the numbers that the tables in data/ allow
```

The last line needs [uv](https://docs.astral.sh/uv/), which gets Python and the packages by itself. The first start can take a minute.

Each folder in [code/](code/) has a README that says which scripts run with the data in this repository and which need the private recordings.

## Repeat the test with your own track

[The protocol](docs/PROTOCOL.md) says how we filmed, what counts as a launch and what went wrong. You need a phone with slow motion at 120 pictures per second, a stand and patience. If you own a JFD12, your counts would help more than anything else in here: we only have two.

## What is not in here

No recordings: no photos, no film, no sound, no raw scans of rooms. They show private places, so they are not here. Dates, places and names are left out on purpose. [`tools/privacy_check.py`](tools/privacy_check.py) looks for them before every commit and push. It cannot see what a picture shows, so every picture, film and 3D model is named one by one in `.gitignore`, after somebody has looked at it.

If you want to commit something yourself, switch this check on in your clone first: `cp tools/hooks/* .git/hooks/`. It needs a list of private words in `../.private-words`, a no-reply address and the time zone UTC. The top of the script explains all three.

## How it was made

Most of the work was done with the AI models Opus 5.6 and Astra 6.3. People filmed, photographed, fed the cars by hand and waxed the bend.

Many scripts were written for one job on one computer. They are published so that you can check what was done, not as a finished product.

## Not official

This is a private project. It is not made, checked or supported by Mattel. "Hot Wheels" is a trademark of Mattel. Duracell and Energizer are trademarks of their owners, who have nothing to do with this project either. The 3D model was measured from our own toys, for study. A few details of the car, mostly on its underside, were read off our clips and one public video of the same car. Nothing of that video is in this repository.

## Licence

- **Code: [MIT](LICENSE).** Everything in `code/` and `tools/`, the scripts in `benchmarks/` and the program of the page in `replay/`.
- **Everything else: [CC BY 4.0](LICENSE-CC-BY-4.0.txt).** Texts, tables, pictures, films and 3D models. Name the source "hot-wheels-toolbox" with a link, name the licence, and say so if you changed something.

`replay/ghost-replay.html` also holds three.js (MIT) and a room light based on Google's model-viewer (Apache License 2.0). Both licence texts stand inside that file.

The design of the track and the cars, the print on the car, and all names and marks belong to Mattel. Our licences cover only our own work, not these.
