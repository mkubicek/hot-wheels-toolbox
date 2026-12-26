# Limits

What the data in [RESULTS.md](RESULTS.md) can carry, and what they cannot.

## What may be said

In the filmed launches the car lost more speed in the upper bend of A than in that of B and reached jump 3 too slowly. Gap and drop of jump 3 differ by about 1 mm or less. Only the road behind the landing is flatter on A. More friction in the upper bend of A is the best explanation left. It was found by ruling out other causes, not by proving this one.

## What may not be said

- **Nothing about the product line.** Two copies were tested. Nobody knows how often other copies behave like A or like B.
- **Nothing about battery brands.** Two used sets of different brands were compared, and one of them was newer and less used. Brand and use cannot be separated.
- **Nothing about wear.** Wear was not measured. The person who put the toys together reports that both copies were only days old, worked for some minutes and then showed the same problem. Dirt, a changed surface, weaker cells or wear would all fit that. The newer cells alone did not cure A (0 of 21 laps). That friction builds up with use is only our guess. For it: before the wax the 11 runs on B got slower by 0.5% per run. Against it: the friction calculated for these runs did not clearly rise, and the launch clips of the morning show no clear trend ([RESULTS.md](RESULTS.md#18-checked-and-not-the-cause), "Cars getting slower or faster during a clip").
- **Nothing about the cause of the friction.** The surface of the wall was not measured.
- **Not that wax repairs A.** Wax was tried on B only.
- **Nothing about why C1 is slower than C2.** One difference was seen: the front right wheel of C1 swings by about 7 degrees while it turns, that of C2 by 3 ([`code/measure/car/`](../code/measure/car/)). Whether this costs the speed was not tested.

## Weak points of the test

- There is one clip for each pair of track and cells. Track, cells, order and time cannot be fully separated. See "Not controlled" in [PROTOCOL.md](PROTOCOL.md).
- On A every launch was fed by hand, on B 20 of 47 came straight from the lap before. Counting only launches fed by hand, C2 still gives 0 of 22 on A against 6 of 6 on B.
- For C1 alone the number of laps shows no difference between A and B (0 of 20 against 2 of 23). For C1 the difference shows in the speeds and in the landing after jump 3: the car stayed on the lower road in 0 of 20 launches on A and in 18 of 23 on B.
- Between the clips of A and of B the camera view changed, so the clips cannot tell whether one toy leaned more than the other. The model gives 0.09 m/s more margin at jump 3 for a lean of 2 degrees, so this matters.
- The AI agent that scored the launches also did a large part of the analysis.
- Later on day 1 both tracks stopped working. B ran again the same day, in the wax test. What was changed for that was not noted at the time. The person who ran the test told us afterwards: a flat floor, cells E and car C2, and this helped a bit. Which of the three did it was not tested. The state of A after that is not known.

## Where the analyses disagree

**How much more friction A has.** The car lands after jump 2 out of sight of the camera. If this landing costs the same on both tracks, friction is 8% higher on A in the main fit and 14% in the second; if it may differ, 17% in both. A harder landing alone does not explain the films: it would cost nearly the same share of speed at all later places, but A falls further behind along the whole bend.

**Whether A also needs more speed at jump 3.** The time over the last 24 cm does not tell: one limit fits both tracks, but every launch on A failed, so the times would look the same if A needed more. Two analyses of the jump say yes: at least 0.01 m/s, perhaps 0.04 or more. At equal time over this stretch the two jump analyses still read 2 to 5% more speed on A, the main fit reads 2% less. So at least one of these scales is wrong. All agree on one point: the extra loss on A comes after the nose has touched the lower road, not in the take-off or in the flight. At equal time before the edge the rear axle of C2 is 3 ± 1 mm further back on A 0.13 s after the nose has passed the edge. The road behind the landing is flatter on A, which explains only a part. No launch on A ever got past jump 3, so the speed needed on A was never seen. Even with the friction of B, A could still fail.

**How fast the car is.** Four speed scales differ by up to 9%. The speeds in `data/launches.csv` and `data/speed_curves.csv` are up to 12% above the lowest of the four. For C2 they take the level on each track from the first of the four and measure only how the single launches differ from it, so they do not confirm the difference between A and B once more. Comparisons within one scale are safer than any absolute speed, but even they differ: at the edge before jump 3 C2 is 8 to 13% slower on A than on B, depending on the method.

**Whether the motor of A is slower.** Separate recordings say 3 to 4%, the sound of the launch clips says 0 to 0.2% with D and 1.4 to 1.7% with E. The state of the cells may play a part. Voltage under load was not measured.

## Limits of the simulation

- The car was never weighed or balanced. Its centre of mass and inertia are guesses from the shape.
- The filmed speed limit was used to choose the values of the model. The model cannot confirm that limit. Before this choice it gave 0.85 m/s instead of 0.90, with a wide range.
- Between 0.80 and 0.84 m/s the car of the test case scrapes across the gap. The films show that real cars do not. For the 1,000 jumps we took one of the 14 fitted cars that does not do this.
- In the 3D jumps "got past" is decided early, as soon as the car rolls calmly and faster than 0.25 m/s. Many of these cars stop later: of 20 cars at 1.00 m/s 20 counted as past, 11 reached the end of the lower road. On film all 24 launches of C2 on B, with 1.00 m/s on average, got round the lower bend. So behind the landing the model is too pessimistic. How hard a real car rubs on the side wall there was not measured, and the simulated road goes on straight where the real one bends.
- The 1,000 jumps use a single car, number 12 of the 14 that were chosen to fit the films. The car of the test case came from a first search that had already used a film estimate of the limit. So no 3D jump predicts the films independently. How far real cars scatter at the ramp was not measured. The launch errors are assumptions.
- How much the wheels bounce was not measured, and the time step of the calculation matters a little. Both move the simulated limit: [`data/simulated_1000_jumps.md`](../data/simulated_1000_jumps.md) says by how much.
- The simulated car is 69.8 mm long. Close-up photos made later say about 68.5 mm. With the shorter car the calculated limit is 0.01 m/s lower ([`shorter_car.js`](../code/simulate/jump_2d/shorter_car.js)). That is less than the error of the limit, so the simulations were not repeated.
- All absolute speeds may be 4 to 5% too high.
- The car is rigid. In the test case the lower road is a straight channel, 38 mm wide, with square, blunt wall ends. A car that points more than about 1.7 degrees off meets such an end and falls at almost any speed. The toy opens like a funnel there, 63 mm wide at the edge. The 1,000 jumps have this funnel, and none of their cars from 0.98 m/s up failed.
- The suggested changes, a strip, a lean or a narrower gap, are calculated. None was tried.

## Limits of the wax test

- One waxing, one clip, one car, one track.
- There is no control series that was only rubbed. Rubbing also cleans. The pause and the running-in are other possible reasons.
- The first four runs after the wax were worse, the last ten better, and all 22 on average the same as before. The groups of runs were formed during the analysis, not before the test, so the ranges given are too narrow.
- The runs got slower by 0.5% per run before the wax and still got faster by 0.3% per run after it. So 6% is neither a final nor an exact value.
- Not only the bend was treated: the green ramp was waxed too, and fingers touched the lower landing.
- Car and cells were not noted at the time. The person who ran the test told us afterwards: car C2, cells E, the track on a flat floor. The pitch of the motor fits E: 261.7 Hz before the wax, against 264 Hz with E and 249 Hz with D in the launch clips. How level the track stood is not known.
- B was already faster in this clip before the wax than in the launch clips (318 against 347 ms for the same 54 cm). The 347 ms are the typical run, made from launches of C2 with both sets of cells. The first ten launches with E alone took 335 ms. The laps show it too: 2.93 s on average instead of 3.15 s with E. The reason is not known.
- **The picture with [the speeds in the upper bend](../figures/speeds_in_the_upper_bend.png) shows no pure effect of the track.** Its runs on track A were filmed in the morning of day 1, its runs on track B in the evening at another place, and the times were measured in two ways. There B is 16% faster than A. In the launch clips of the morning, with the same car and cells, B was 10% faster. Only the step from B to B with wax comes from one film. It is 3% for the last ten runs. For all 22 it is hardly there: 1.71 against 1.70 m/s.

## What would change the conclusion

| If this happens | Then |
|---|---|
| A is waxed or cleaned, reaches the speed C2 needs on B, and the car gets past jump 3 | friction in the bend was the main problem |
| A is waxed or cleaned, reaches that speed, and the car still stalls | the landing at jump 3 matters more than the friction |
| A and B trade places and the fault stays with the place | the place or the level is the cause, not the copy |
| B is rubbed the same way without wax and gains as much | the gain came from cleaning or running in, not from wax |
| the cells of A give less voltage under load than those of B | a part of the difference is electrical |
| a close view from above at 240 pictures per second shows that A loses more at the landing after jump 2 | the friction difference is smaller than 8% in the main fit and 14% in the second |
| more copies are tested, and some fresh ones behave like A | copies differ from the start, and use need not be the reason |
| the four launch clips are repeated with cars, cells and tracks in random order, and the difference disappears | the order of the clips made the difference |
| the car is weighed and balanced | the simulated speeds move; the comparison of A and B in the films does not |
