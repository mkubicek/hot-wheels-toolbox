# Protocol: 89 filmed launches on two tracks

Two copies of the same toy car track. In the 89 filmed launches the car always stopped at or right after the third jump on one copy, and often completed the lap on the other. The films were made to find out where the two copies differ.

How the films were measured: [METHODS.md](METHODS.md). Numbers: [RESULTS.md](RESULTS.md). What they do not show: [LIMITS.md](LIMITS.md). The wax test on B was a later clip of its own and is described in [METHODS.md](METHODS.md#9-wax-test-on-b).

## What was tested

The toy is the Hot Wheels JFD12 "Mid-Air Crash". A motor with four large batteries (size D) drives two rollers that shoot a small car round the track. The manual calls it a one-time assembly, so no parts were swapped between the copies.

| Code | Meaning |
|---|---|
| A | the copy of the track that was bought first |
| B | the copy that was bought second |
| C1 | the first car |
| C2 | the second car, same casting as C1 |
| D | set of four Duracell cells, slightly used, each at least 1.556 V without load |
| E | set of four Energizer MAX cells, newer and less used than D, but not fresh; voltage not noted |

What happened before the test is the report of the person who put the toys together, not a measurement: both tracks were only days old at the time of the test, and A "worked" only for the first ten minutes, with about 5 complete laps in 20 runs. B worked a bit better and consistently for about 15 minutes, then the same problem started. It was not noted how this fits in time with the launches below.

The car's route:

1. rollers and orange launch ramp
2. jump 1, upwards through the gap of jump 3
3. big orange loop
4. **jump 2**, about 12 cm of free flight
5. **upper bend** (blue), about three quarters of a circle; the car leans on the outer wall
6. **green ramp**, almost level
7. **jump 3**, gap about 60 mm, drop about 30 mm
8. **lower bend** (blue)
9. jump 4 and the orange return lane, back to the rollers

## Filming

- One iPhone on a stand, about 1.25 m from the toy, about 0.4 m above the table, looking down by about 7 degrees.
- 120 pictures per second, 1920 x 1080. The files are slow motion: one second of video shows 0.2 s of real time and holds 24 real pictures, every fifth picture is a repeat.
- The view stayed the same between the two clips of one track (picture shift below 1 pixel). It changed between A and B: the toy sits about 110 pixels and the background about 380 pixels further to the side. Each clip therefore has its own camera calibration.
- Two places cannot be seen from there: the first 20 cm of the upper bend, where the car lands after jump 2, and the wheels at the landing after jump 3.

## Conditions and order

All four clips were made in the morning of day 1 within about 13 minutes, in this order.

| Clip | Track | Cells | Launches C1 | Launches C2 | Length in real time |
|---|---|---|---|---|---|
| 1 | A | D | 10 | 11 | 137 s |
| 2 | A | E | 10 | 11 | 120 s |
| 3 | B | D | 11 | 11 | 116 s |
| 4 | B | E | 12 | 13 | 122 s |
| | | | **43** | **46** | |

In every clip all launches of C1 came first, then all launches of C2, 12 to 15 s later.

## What counts as one launch

Every pass through the rollers is one launch. Its time mark is the moment the car enters the big loop. The motor kept running during a block, so the car came back to the rollers in different ways:

| The launch before ended with | Way back to the rollers | Cases | Time between the two launches |
|---|---|---|---|
| a complete lap | by itself | 20 | 2.9 to 4.5 s |
| a stop at the roller entrance | pushed in by hand | 3 | 4.2 to 5.3 s |
| a stall or a fall | put or pushed back by hand | 58 | 4.0 to 9.3 s |

The other 8 launches are the first of a block. So 69 launches were fed by hand and 20 by the car itself, all 20 on B. The way back was looked at on film in five cases; for the rest it follows from the scores and the times.

## Scores

| Letter | Meaning | Launches |
|---|---|---|
| R | complete lap: back in the rollers without help | 20 |
| Y | came round, but stopped at the roller entrance | 4 |
| X | got round the lower bend, fell off at its exit | 3 |
| B | landed after jump 3, but stalled on the lower road, often right behind the landing edge | 31 |
| M | missed the landing after jump 3 or fell back off it | 29 |
| - | not scored, see below | 2 |

"Got past jump 3" in these documents means that the car also got round the lower bend: R, Y, X and the two launches without a score. Of the 18 stalls on A, 3 cars hung with the rear wheels in the gap, 7 stood with their rear end within 3 cm of the landing edge and 7 crept on by 5 to 9 cm. One was hidden.

All launches in the order they were made:

```
clip  track  cells  C1            C2
1     A      D      MMMMMMMMMM    MBBBBBMBMBM
2     A      E      MMMMMMMMMM    BBBBBBBBBBB
3     B      D      MBBMMBBBBMM   RRXRYRRYRR-
4     B      E      RBRBBBBXBBXY  RRRRRRYRRRRR-
```

One AI agent scored the launches from the films. It knew the track, the car and the cells, so the scoring was not blind. A second agent looked again at 29 of the 31 stalls and 6 of the 29 misses and agreed.

## Left out, and why

- **Two launches scored "-"**, the last ones of C2 in clips 3 and 4. The motor was already off when the car came back, so nobody can say whether the lap would have counted. Success rates use the other 87 launches.
- **Two launches in the jump tracking only**: launch 12 of clip 1 (view blocked) and launch 6 of clip 3 (the car ran tail first). Both are stalls and stay in the success rates.
- **Two practice clips on B**, filmed by hand before the test. The picture moves by up to 205 pixels. They were not scored.

## Planned and done

The test was planned more strictly than it was carried out.

| | Planned | Done |
|---|---|---|
| Launches | 40, ten per clip | 89, 21 to 25 per clip |
| Order of the clips | B with D, A with E, B with E, A with D | A with D, A with E, B with D, B with E |
| Cars | alternating | one block each, C1 first |
| Motor | stopped before every launch | running through the block |
| Start | from a raised feed ramp, no push | by itself, or put or pushed back by hand |
| Counted | first lap only | every pass through the rollers |
| Break between clips | 3 minutes | between half a minute and just over 3 minutes |

## Not controlled

- **Order.** Track, cells and car were not mixed at random, and there is only one clip for each pair of track and cells. Anything that drifts with time can look like an effect of the track or the cells.
- **Cells.** Their voltage under load and their state in each clip were not measured. D and E differ in brand and in use at the same time.
- **Level.** How level the two toys stood while filming was not measured. They stood in different places and did not trade places.
- **Feeding by hand.** Position and push were not the same each time.
- **Cleaning.** The plan asked for cleaning both tracks first. Whether it was done was not noted.
- **History.** The number of earlier runs of each track and car is not known. Temperature was not noted.

## Recordings

The clips, photos and sound recordings are private and not part of this repository.
