# Benchmarks

How good were our tools? Each one was tested against something else: real photos, films, a second program, or a made-up case whose answer is known.

## At a glance

| Tool | Tested against | Result | Can you repeat it? | More |
|---|---|---|---|---|
| Photo mesh | outline of the toy in eight photos that no model was made from | middle error 0.56 mm. The phone scans of the whole toy: 1.52 mm | no, the photos are private. The result for each photo is here | [outline test](lidar_against_photos/README.md#1-outline-test) |
| Phone LiDAR, close-up of the middle | outline of the toy in the same eight photos, only this part | middle error 6.4 mm. Photo mesh 2.0 mm, clean model 1.1 mm. The size of these numbers depends on which points count | no, the photos are private | [outline in the box](lidar_against_photos/README.md#only-the-part-that-the-lidar-close-ups-show) |
| Phone LiDAR, close-up of the middle | photo mesh of the same track | middle distance 3.9 mm on A, 4.0 mm on B. The scans sit on a 5 mm grid | yes | [distances](lidar_against_photos/README.md#2-distance-between-the-surfaces) |
| Phone scan of the whole toy, perhaps made from photos too | photo mesh of the same track | middle distance 1.8 mm on A, 2.5 mm on B. The scans are 1.0% and 1.7% larger | no, the scans show the room | [distances](lidar_against_photos/README.md#2-distance-between-the-surfaces) |
| Finished 3D models at jump 3 | gap measured in the photos, 60 mm on A and 61 mm on B | clean model 60 mm. Photo meshes 62.5 mm on A, 98 mm on B. LiDAR close-ups 82 and 112 mm | yes, except for the scans of the whole toy | [jump 3](lidar_against_photos/README.md#3-jump-3) |
| Pitch trackers | made-up motor sounds with a known pitch | at most 0.4 Hz off (0.14%) in noise like ours. A louder tone nearby fools two of the three methods | yes | [pitch trackers](pitch_trackers/README.md) |
| Pitch trackers | each other, on our four recordings | they agree within 0.12 Hz | no, the recordings are private | [pitch trackers](pitch_trackers/README.md#on-our-four-recordings) |
| Our second 2D engine for the impact at jump 3 | MuJoCo, an open physics engine, in 2D | 13 of 1,281 outcomes differ, all close to a limit | see there, also for the first engine and for 3D | [simulation engines](simulation_engines/) |
| Simulated jumps at jump 3 | the 89 filmed launches | got past in the model and on film: C1 on A 0% and 0%, C2 on A 16% and 0%, C1 on B 20% and 22%, C2 on B 96% and 100%. In 3D the car of the test case is wrong between 0.80 and 0.84 m/s: it scrapes across | see there | [simulation engines](simulation_engines/) |

A and B are the two copies of the track, C1 and C2 the two cars. "Middle" is the median.

Two results are easy to misread:

- **The photos won on shape, not on size.** Their size in millimetres came from a phone scan. And at jump 3 the finished photo meshes are no better than the scans.
- **The simulation was fitted to the films.** So the comparison with the films cannot confirm it.

## The scripts

"Runs" means: runs with the data in this repository.

| Script | What it does | Needs | Runs |
|---|---|---|---|
| `lidar_against_photos/distances.py` | distances between the LiDAR close-ups, the photo meshes and the clean model | | yes |
| `lidar_against_photos/jump_3.py` | gap and drop at jump 3 from five models, with a picture | | yes |
| `lidar_against_photos/scan_grid.py` | looks for a regular grid in the points of a mesh, with a chart | | yes |
| `lidar_against_photos/side_by_side.py` | picture: three models in the same view | | yes |
| `lidar_against_photos/chart_outline.py` | chart of the outline test, from its results | | yes |
| `lidar_against_photos/outline_test.py` | the outline test itself | **private** photos and scans | no |
| `lidar_against_photos/outline_in_box.py` | the outline test for the part that the LiDAR close-ups show | **private** photos | no |
| `pitch_trackers/synthetic_test.py` | tests the pitch trackers on made-up sounds, with a chart | | yes |
| `pitch_trackers/trackers.py` | reads the pitch of a motor from sound files | ffmpeg, a recording of your own | no, our recordings are **private** |
| `simulation_engines/` | has its own README | | |

`meshes.py` and `charts.py` are not scripts. The others import them.

## How to run

You need [uv](https://docs.astral.sh/uv/). It fetches Python and the packages by itself. Start from any folder; the scripts find the data by their own place.

```sh
uv run benchmarks/lidar_against_photos/distances.py       # 10 to 60 seconds
uv run benchmarks/lidar_against_photos/jump_3.py          # 5 seconds
uv run benchmarks/lidar_against_photos/scan_grid.py       # 10 seconds
uv run benchmarks/lidar_against_photos/side_by_side.py    # 10 to 60 seconds
uv run benchmarks/lidar_against_photos/chart_outline.py   # 2 seconds
uv run benchmarks/pitch_trackers/synthetic_test.py        # 2 minutes, a quick look with --sounds 10
```

The times are from our own computer. The first start takes longer, because uv downloads the packages.

The scripts that measure print their numbers next to those of our own run. Everything they write lands in `out/benchmarks/`, which git ignores. Our own results are in the `results/` folders.

You can test your own motor. Record it with a phone for 15 s and start the recording before you switch it on. Then `uv run benchmarks/pitch_trackers/trackers.py recording.wav`; formats other than WAV work too. The methods look for a pitch near 250 Hz, as our motors have it. For another motor, change the limits in the script.

`outline_test.py` and `outline_in_box.py` stop with a message that says which files they need. The folder with them goes into the variable `JFD12_PRIVATE`.

## How exact are the other numbers?

These checks were made during the analysis. They stand in the documents, not in a script here.

| What was checked | Result | Where |
|---|---|---|
| **Photo models** | | |
| photos that the software could place | 193 of 200 on A, 105 of 108 on B | [METHODS 1](../docs/METHODS.md#1-photo-models) |
| the same road joint, seen in different photos | scatters by 0.2 mm on A, 0.3 to 0.4 mm on B | METHODS 1 |
| size in millimetres | may be off by 0.7%, confirmed only to about 2.5% | METHODS 1 |
| size of A against B | equal within 0.35% | METHODS 1 |
| edges in the photo mesh | rounded by 2 to 3 mm | METHODS 1 |
| gap and drop at jump 3, measured twice | the two measurements differ by 0.05 to 0.25 mm; good to about 0.5 mm if the size is right to 0.7% | [RESULTS 1.4](../docs/RESULTS.md#14-shape-of-jump-3) |
| **Phone scans** | | |
| the flat table in the scans | uneven by 2 to 4 mm | [METHODS 2](../docs/METHODS.md#2-lidar-scans) |
| **Cameras of the clips** | | |
| camera position, fitted to 234 to 245 points on A and 150 to 167 on B | 1.7 to 1.8 pixels (median), about 1.3 mm at the upper bend | [METHODS 3](../docs/METHODS.md#3-cameras-of-the-clips) |
| different view on A and B | changes the passing time on the green ramp by 0.1% | METHODS 3 |
| camera that sagged during the wax test | 2.7 pixels. Without a correction, 6% would have looked like 10% | [METHODS 9](../docs/METHODS.md#9-wax-test-on-b) |
| **Times and speeds** | | |
| speed of A against B along the route | 0.5 to 1.1% (one standard error) | [METHODS 4](../docs/METHODS.md#4-speed-along-the-route) |
| speed in m/s | 2.5 to 4% more, from the common scale | METHODS 4 |
| jump tracking | 0.01 m/s for one launch, 2.5 mm along the road; common scale 4% | [METHODS 5](../docs/METHODS.md#5-jump-tracking) |
| four speed scales against each other | differ by up to 9% | [LIMITS](../docs/LIMITS.md#where-the-analyses-disagree) |
| time in the bend late after waxing, taken in three ways | 3.2%, 2.9% and 3.3% shorter than before | [RESULTS 1.7](../docs/RESULTS.md#17-wax-on-b) |
| **Scores and sound** | | |
| scores of the launches, looked at again by a second agent | agreed on 29 of 29 stalls and 6 of 6 misses; the other scores were not checked | [PROTOCOL](../docs/PROTOCOL.md#scores) |
| pitch of the motor between launches of the same block | scatters by 0.2 to 0.9 Hz | [METHODS 7](../docs/METHODS.md#7-motor-sound) |
| **Fits** | | |
| friction in the upper bend, A against B, two agents with their own methods | 17% and 17% more on A. With the same loss at the landing on both tracks: 8% and 14% more | [RESULTS 2.1](../docs/RESULTS.md#21-friction-on-the-outer-wall-of-the-upper-bend) |

## Known weak points

- **No outsider has checked these benchmarks.** They were written by AI agents of the same project that built the models.
- **Tested on one computer only:** macOS, Apple M3 Max, Python 3.11 and 3.12.
- **`outline_test.py` was tested with our private files.** It gives the published middle errors within 0.02 mm. Its package embreex has no version for Linux on ARM.
- **`jump_3.py` knows this toy.** The heights at which it looks for the ramp and the road are fixed. It cannot be used for another toy as it is.
- **`scan_grid.py` looks only along the three axes of each file.** We also searched all other directions in three samples of each file and found no other grid. That search is not part of the script.
- **The made-up motor sounds are simpler than real ones.** They have no rattling gears, no voices and no echo.
- **The pictures use the font Helvetica Neue**, which comes with macOS. Other systems take another font, and a text may run into something.
