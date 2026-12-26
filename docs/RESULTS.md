# Results

All numbers come from two copies of one toy. Read [LIMITS.md](LIMITS.md) before using one of them. The codes (A, B, C1, C2, D, E) and the score letters are explained in [PROTOCOL.md](PROTOCOL.md), the methods in [METHODS.md](METHODS.md).

Measured, fitted and simulated values are kept apart. "±" is one standard error unless a table says otherwise. n is the number of launches.

## In short

1. No launch on A completed a lap (0 of 42). On B 20 of 45 did. The same car, C2, completed 0 of 22 on A and 18 of 22 on B.
2. At equal launch speed A keeps up with B until jump 2 (within 2%). Then it falls behind in the upper bend. On the ramp before jump 3 it is 11% slower.
3. The gap and the drop of jump 3 differ by about 1 mm or less between A and B. Still, the car loses more speed on A right after its nose touches the lower road. Why is not clear.
4. The best explanation left is more friction in the upper bend of A, 8 to 17% more, depending on the fit. This is by elimination, not proven, and the cause of the friction is not known.
5. Candle wax on B gave 20% more friction in the first run and 6% less in the last ten of 22 runs. Averaged over all 22 runs nothing clear was gained. Wax has not been tried on A.

## 1. Measured

### 1.1 Complete laps

| Track | Cells | Car | Scored launches | Complete laps | 95% range | Stayed on the lower road after jump 3* | Got round the lower bend* |
|---|---|---|---|---|---|---|---|
| A | D | C1 | 10 | 0 | 0 to 31% | 0 of 10 | 0 of 10 |
| A | D | C2 | 11 | 0 | 0 to 28% | 7 of 11 | 0 of 11 |
| A | E | C1 | 10 | 0 | 0 to 31% | 0 of 10 | 0 of 10 |
| A | E | C2 | 11 | 0 | 0 to 28% | 11 of 11 | 0 of 11 |
| B | D | C1 | 11 | 0 | 0 to 28% | 6 of 11 | 0 of 11 |
| B | D | C2 | 10 | 7 | 35 to 93% | 11 of 11 | 11 of 11 |
| B | E | C1 | 12 | 2 | 2 to 48% | 12 of 12 | 5 of 12 |
| B | E | C2 | 12 | 11 | 62 to 100% | 13 of 13 | 13 of 13 |

*These columns include the two launches that were not scored.

| Comparison | What is counted | Numbers | p (Fisher) |
|---|---|---|---|
| A against B, both cars | complete laps | 0 of 42, 20 of 45 | 2e-7 |
| A against B, C2 | complete laps | 0 of 22, 18 of 22 | 1e-8 |
| A against B, C2, only launches fed by hand | complete laps | 0 of 22, 6 of 6 | 3e-6 |
| A against B, C1 | complete laps | 0 of 20, 2 of 23 | 0.49, no difference shown |
| A against B, C1 | stayed on the lower road | 0 of 20, 18 of 23 | 1e-7 |
| C1 against C2, on B | complete laps | 2 of 23, 18 of 22 | 7e-7 |
| D against E, on B | complete laps | 7 of 21, 13 of 24 | 0.23, no difference shown |

Some charts and films show only the first ten launches of every combination, 80 in all: 0 of 40 complete laps on A, 18 of 40 on B, and with C2 0 of 20 on A and 16 of 20 on B. With C1 it is 0 of 20 on A and 2 of 20 on B.

The tests and the ranges treat launches as independent, which they are not: there are only two clips of each track, and the launches in one clip share their conditions. So the p values describe these four clips. They are no reliable test of significance, and they do not say why the launches differ.

### 1.2 Where A falls behind

Speed of A against B at equal time from the launch ramp to the top of the loop, n = 89.

| Place | A against B |
|---|---|
| in the flight of jump 2 | -1.9 ± 1.1% |
| upper bend, 40% of the way | -4.0 ± 0.7% |
| upper bend, 65% of the way | -6.7 ± 0.5% |
| upper bend, 75% of the way | -7.9 ± 0.5% |
| green ramp before jump 3 | -11.4 ± 0.6% (C1 -12.7 ± 0.9, C2 -10.5 ± 0.7) |

Compared at equal time from the top of the loop to jump 2 instead, the differences are 0.8 to 1.5 percentage points smaller. Here the two pairs of clips agree: -10.4% with D and -10.7% with E on the green ramp. The other two effects on the green ramp, here not corrected for the strength of the launch: E against D +4.8%, C2 against C1 +7.8%.

The same in time, compared only between launches with the same car and the same cells (the first ten of each combination): B comes into the upper bend 4 ms before A on average and leaves it 34 ms before A. It gains 30 ms inside the bend (95% range 25 to 36), and 26 to 36 ms in each of the four pairings. At the start of the bend the cells matter more than the track: launches with E are 31 to 47 ms ahead of launches with D there. So the launches of both tracks run mixed up to this point.

### 1.3 Speed at the edge before jump 3

Mean or median speed in m/s. Every method has its own scale, so compare within a row, never between rows.

| Method | A, C1 | A, C2 | B, C1 | B, C2 | Speed needed |
|---|---|---|---|---|---|
| all times of a launch fitted together | 0.77 | 0.87 | 0.91 | 1.00 | C2 0.91, C1 0.96 |
| tracking along the route | 0.74 | 0.83 | 0.87 | 0.94 | C2 0.87, C1 0.91 |
| tracking of the jump | 0.72 | 0.85 | 0.84 | 0.92 | C1 on B 0.88 |
| second analysis of the jump | 0.74 | 0.87 | 0.86 | 0.94 | C1 on B 0.90 |

n = 20, 22, 23, 24 (jump tracking 20, 21, 22, 24). "Speed needed" means: at this speed half of the launches get past jump 3 and the lower bend. For C1 it is fitted, and B alone shows it: in the first row 0 of 11 launches of C1 got past there below 0.91 m/s and 4 of 4 from 0.96 m/s up. C2 never got past on A (up to 0.909 m/s) and always did on B (from 0.918 m/s). So its value is only the middle between the two, and A may need more. Much less is unlikely: if half of the launches got past at 0.90 m/s there, the chance that all 22 of C2 fail would be below 1%. This takes the launches as independent, with the scatter that C1 shows on B. So "at least 0.91 m/s" is our estimate for A, not a measured limit. The scale of each row is uncertain by 2 to 5%. In the first two rows C2 is too slow on A and fast enough on B. In the two jump analyses the speeds overlap: C2 still stalls on A at 0.88 m/s (second analysis 0.96) and already gets past on B at 0.86 m/s (0.88). The last row is the row above times 1.025, a correction of the scale that the second analysis found. The medians of its own tracking are 0.74, 0.88, 0.86 and 0.95 m/s. [LIMITS.md](LIMITS.md) says more about this conflict.

How much slower C2 is on A than on B, here without correction for the launch speed, also depends on the method: 12 to 13% by the first two rows, 8% by the two jump analyses, 10 ± 1% by the time in the next table.

The time for the last 24 cm before the edge needs no speed scale:

| Launches | n | Time |
|---|---|---|
| C2 on A, stalled | 17 | 223 to 244 ms |
| C1 on B, stalled | 12 | 218 to 234 ms |
| C1 on B, got past | 5 | 211 to 222 ms |
| C2 on B, got past | 24 | 195 to 224 ms |

One limit of 223 ms for both tracks and both cars sorts 55 of these 58 launches correctly. The three wrong ones are all on B.

### 1.4 Shape of jump 3

From the photos. In brackets a second analysis of the same photos with its own points, cameras and lines. Both take the size from the same scan.

| | A | B |
|---|---|---|
| gap | 60.0 mm (60.2) | 60.9 mm (60.65) |
| drop | 30.3 mm (30.25) | 29.3 mm (29.25) |
| slope of the ramp at its edge | -1.9 ± 0.35 deg (-2.25) | -1.7 ± 0.8 deg (-1.6) |
| slope of the road behind the landing edge | -1.4 ± 0.15 deg (-1.3 to -1.7) | -3.0 ± 0.3 deg (-2.8 to -3.0) |

Gap and drop are good to about 0.5 mm if the size of the photo model is right to 0.7% ([METHODS.md](METHODS.md), 1). An error of the size moves A and B together, so the difference is known better: the gap of B is wider by 0.9 ± 0.3 mm, in the second analysis by 0.45 mm. So the width of the gap is not the reason why A fails. The clear difference is the last line: behind the landing edge the road of B falls more steeply.

### 1.5 The jump itself

- The car tips before it flies. The front wheels pass the edge about 50 ms before the rear wheels, and in this time the nose drops while the rear wheels still stand on the ramp. So a slower car tips more: when its rear wheels leave the ramp, C2 points about 20 degrees down on A and 17 on B (second analysis).
- In the air it keeps turning. The nose touches the lower road about 85 ms after it has passed the edge, 33 to 38 degrees nose-down. Then the car rolls by about 25 degrees to one side, on both tracks.
- Right after the nose touches, the car keeps less of its speed on A: about 80% against 97% on B in the first 42 ms (second analysis; a judgement between two readings, 67 against 90% and 85 against 102%). At equal time before the edge the gap is 13 ± 2 percentage points (main analysis).
- The 29 misses: 11 dive through the gap, 10 bounce off the landing edge, 8 land and slide back.
- What separates stalled from successful launches is where the rear wheels come down. Measured from the landing edge, minus means short of it, ± is the scatter between launches:

| Launches | First analysis: rear wheel on the low side reaches the road | Second analysis: rear axle 47 ms after the nose touches |
|---|---|---|
| C2 on A, stalled | -8.8 ± 3.5 mm | -9 ± 3 mm |
| C1 on B, stalled | -7.8 ± 3.2 mm | -5.5 ± 3 mm |
| C1 on B, got past | -0.9 ± 1.8 mm | +4 ± 3 mm |
| C2 on B, got past | -1.3 ± 2.7 mm | +7 ± 4 mm |

The first column has 2.5 mm systematic error on top. In the second analysis one limit for both tracks and both cars, 2.5 mm short of the edge, sorts 55 of 58 launches correctly.

### 1.6 Motor and launch

Launch speed in m/s; ± is the scatter between launches, the common scale error is 3.5%. It is calculated from the time between the launch mark and jump 2 with a model of the loop.

| Track, cells | C1 | C2 |
|---|---|---|
| A, D | 4.35 ± 0.08 | 4.25 ± 0.07 |
| B, D | 4.32 ± 0.08 | 4.27 ± 0.07 |
| A, E | 4.55 ± 0.06 | 4.47 ± 0.05 |
| B, E | 4.64 ± 0.07 | 4.53 ± 0.07 |

In all four pairings with the same car and the same cells, A launches the car within 2% of the speed on B: C1 and C2 with D +0.7 and -0.5%, with E -1.9 and -1.3%. The column `speed_after_rollers_m_s` in `data/launches.csv` comes from another evaluation and gives +1.0, -0.5, -2.4 and -2.0%. The comparison in 1.2 takes such differences out, so the launch does not explain why A falls behind in the upper bend.

Pitch of the motor hum in Hz:

| Track, cells | Motor alone, separate recording | In the clips, before launches of C1 / C2 |
|---|---|---|
| A, D | 246.3 | 248.6 / 248.5 |
| B, D | 255.3 | 248.7 / 248.9 |
| A, E | 255.2 | 260.6 / 260.2 |
| B, E | 262.8 | 265.0 / 264.0 |

In the separate recordings A hums 3 to 4% lower than B with either set of cells. In the clips the difference is below 0.2% with D and 1.4 to 1.7% with E. Whether the motor of A is really slower is therefore open.

### 1.7 Wax on B

One clip, one car, 33 counted runs. ± is the scatter between runs. The friction row is fitted. The wax went on the side of the upper bend, where the car leans, on the floor beside it and on the green ramp ([METHODS.md](METHODS.md), 9). Car and cells were not noted at the time. The person who ran the test told us afterwards: car C2, cells E, the track on a flat floor.

| | Before, n = 11 | After: runs 1 to 4 | After: runs 5 to 12 | After: last ten |
|---|---|---|---|---|
| time for 54 cm of the upper bend | 318 ± 8 ms | 343 ± 13 ms | 315 ± 7 ms | 308 ± 8 ms |
| friction in the upper bend | 0.248 ± 0.004 | 0.299, 0.271, 0.268, 0.250 | 0.242 ± 0.004 | 0.232 ± 0.005 |
| speed on the green ramp | 1.15 ± 0.04 m/s | 1.01 ± 0.04 m/s | 1.15 ± 0.04 m/s | 1.20 ± 0.05 m/s |

| Last ten runs against before | Change | 95% range |
|---|---|---|
| friction | -6.4% | -7.8 to -4.9% |
| time in the bend | -3.2% | -5.1 to -1.2% |
| speed on the green ramp | +5% | +2 to +8% |

- The gain appears only late. All 22 counted runs after the wax taken together are no faster than the 11 before: time -0.3% (95%: -2.6 to +2.2), friction -2.1% (-4.7 to +1.2), speed +0.3% (-3.3 to +3.8). Without the first four runs: time -2.1% (-3.9 to -0.4), friction -4.7% (-6.1 to -3.1), speed +3.0% (+0.2 to +5.9).
- Two independent timings show the same pattern. Lines in the picture: +7.6 ± 2.1% time in runs 1 to 4, -0.8 ± 1.1% in runs 5 to 12, -2.9 ± 1.1% in the last ten. Sound of the landings: +7.7% in runs 1 to 4, -0.6% in runs 5 to 14, -3.3 ± 1.0% after that.
- All 11 runs before the wax came back to the rollers, the last one with the motor already off. After the wax, run 1 stalled in the lower bend and run 4 stopped just before the rollers. The other counted runs were complete laps. That makes 10 complete laps in a row before the wax, and 18 in a row after it: runs 5 to 22.
- The lower bend was not waxed on purpose, but it got slower too: +19 ± 7% time in runs 2 to 4, +5.4 ± 1.4% in runs 5 to 12, back to normal in the last ten (-1.5 ± 1.0%).
- The motor was not faster after the wax (pitch -0.16 ± 0.04%).

**Average speed in the upper bend.** Three groups of ten runs, all with C2 and E ([picture](../figures/speeds_in_the_upper_bend.png)): 1.47 m/s on A, 1.70 m/s on B before the wax, 1.76 m/s on B in the last ten runs after it. This is 54 cm of the bend divided by the time for them, measured on B, with a fitted level on A. Only the step to the wax, +3%, comes from one film, and all 22 runs after the wax together have only 1.71 m/s. The step from A to B is no pure effect of the track: A was filmed in the morning of day 1, B in the evening at another place. In the morning, with the same car and cells, B had 1.62 m/s: 10% more than A, not 16% as in the picture ([LIMITS.md](LIMITS.md#limits-of-the-wax-test)).

### 1.8 Checked and not the cause

- **Joints in the upper bend:** no step up in the road is higher than 0.12 mm on A or 0.16 mm on B. The wall joints are flush or set back.
- **Loose bend:** it sways by 2.4 to 3.0 mm on both tracks while the car runs through.
- **Camera view:** changes the A/B comparison on the green ramp by 0.1%.
- **Cars getting slower or faster during a clip:** the passing time on the green ramp changes by +0.11 ± 0.10% per launch at equal launch speed, so there is no clear trend.

## 2. Fitted

### 2.1 Friction on the outer wall of the upper bend

| Fit | A | B | A / B |
|---|---|---|---|
| main fit, loss at the first contact free for each track | 0.251 (0.233 to 0.266) | 0.217 (0.197 to 0.229) | 1.17 (1.11 to 1.24) |
| main fit, same loss on both tracks | 0.245 | 0.226 | 1.08 (1.04 to 1.13) |
| second fit by another agent | 0.274 ± 0.02 | 0.235 ± 0.02 | 1.17 (1.14 to 1.32) |

n = 42 on A and 47 on B. The ranges of the main fit cover 80% of the resampled data, the range of the second fit covers several versions of the friction law. With the same loss on both tracks the second fit gives 1.14. One friction value for the whole wall is enough to explain all times, so there is no sign of a single bad spot.

### 2.2 Where the speed goes on A

| Part of the route | Speed lost |
|---|---|
| launch ramp | 0.1 m/s |
| loop | 0.6 m/s |
| first contact after jump 2 (out of sight) | 0.65 m/s |
| upper bend | 1.8 m/s, most of it in the first 30 cm |

The numbers are for C2. In the loop the speed itself drops by only 0.5 m/s. The loop ends 31 mm lower than it starts, and that gives a part of the loss back. All lines but the last have such effects of height taken out. The 1.8 m/s in the upper bend is counted from 1700 to 2300 mm of the way along the route. It is the plain difference of the speeds; with the height taken out it is 2.0 m/s.

The split between the last two lines depends on the fit. Another version, with both cars together, gives 0.54 m/s and, with the height taken out, 2.0 m/s. In energy, the first contact takes about 36% (27 to 53, a range set by hand) of what C2 loses on A between jump 2 and the green ramp. Friction on the wall and scrubbing of the wheels together take about 59%, rolling 4%. The friction value of 2.1 holds the two together as well. Their split is not known: three of the four versions of the fit simply took 60% for the wall.

## 3. Simulated

The line "E instead of D" in 3.2 was measured, on filmed launches. None of the other changes in this section was tried on a toy.

### 3.1 Speed needed at jump 3

| Model | A | B |
|---|---|---|
| 640 random sets of car and contact values, before looking at the films | 0.85 (0.76 to 0.92) m/s | 0.86 (0.77 to 0.94) m/s |
| 14 sets chosen because they match the films | 0.90 (0.87 to 0.94) m/s | 0.90 (0.87 to 0.94) m/s |

In some sets very slow cars scrape over the edge on their belly and get past too. On film no car did that. The second row leaves these cars out: it gives the speed from which on every jump gets past. With the measured shapes both tracks need nearly the same speed: in all 14 sets the two limits differ by 0.025 m/s or less. The flatter landing of A costs about 0.015 m/s (0.010 to 0.025).

Two separate agents calculated a test case with a slightly larger drop (gap 60 mm, drop 31.7 mm). In 2D every run gets past from 0.91 m/s up; at 0.90 m/s the car still gets stuck. In 3D, with small random launch errors, half of 24 cars clear the jump at about 0.91 m/s and nine of ten at about 0.94 m/s.

### 3.2 What would help C2 on A

C2 is missing about 0.04 m/s on A, C1 about 0.19 m/s, if A needs no more speed than B.

| Change | Gain in margin at jump 3 |
|---|---|
| friction in the upper bend as low as on B | +0.12 (0.08 to 0.16) m/s |
| whole toy leaning 2 degrees forward along jump 3 | +0.09 (0.08 to 0.10) m/s |
| thin 8 mm strip that makes the landing edge longer | +0.08 (0.07 to 0.09) m/s |
| E instead of D (measured, 11 filmed launches each) | +0.04 (0.02 to 0.06) m/s |
| gap 2 mm narrower | +0.02 (0.02 to 0.03) m/s |

Calculated from the second friction fit: 5, 10 or 20% less wall friction makes C2 on A faster by 3% (2 to 7), 7% (4 to 14) or 15% (8 to 30) at jump 3. The 5% more speed of the last ten runs with wax on B would lift C2 on A from 0.87 to about 0.91 m/s, our estimate of the least it needs.

### 3.3 Model against film

| Launches | Model: gets past jump 3 | Film: got past jump 3 and the lower bend |
|---|---|---|
| C1 on A | 0% | 0% |
| C2 on A | 16% | 0% |
| C1 on B | 20% | 22% |
| C2 on B | 96% | 100% |

The limits in this model are set, not predicted. That of C1 is 4.9% above that of C2, as fitted to the films. That on B is 1.2% above that on A, because the gap is wider. With the limit of C2 on A for all four groups, 57% of C1 on B would get past.

**1,000 jumps in 3D.** The car is number 12 of the 14 sets, and the side walls are as far apart as on the toy. Every jump has its own speed, evenly spread from 0.80 to 1.04 m/s, and its own small launch errors. Next to them all 87 filmed launches that count, both cars on both tracks:

| Speed at the edge of jump 3 | below 0.91 m/s | 0.91 to 0.96 m/s | from 0.96 m/s up |
|---|---|---|---|
| simulated, got past | 24 of 456 | 123 of 208 | 332 of 336 |
| filmed, got past | 0 of 53 | 6 of 13 | 21 of 21 |

Most films and pictures show only the first ten launches of each combination, 80 in all. There the counts are 0 of 50, 5 of 12 and 18 of 18. The picture of the 1,000 jumps shows the 40 of them with C2: 0 of 20, 5 of 5 and 15 of 15. Its 20 slow ones are those on A.

The simulated jumps in steps of 0.02 m/s. A column starts at the speed in its head. The three jumps at 1.04 m/s got past too.

| from m/s | 0.80 | 0.82 | 0.84 | 0.86 | 0.88 | 0.90 | 0.92 | 0.94 | 0.96 | 0.98 | 1.00 | 1.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jumps | 82 | 83 | 83 | 83 | 84 | 83 | 83 | 83 | 84 | 83 | 83 | 83 |
| got past | 0 | 0 | 0 | 1 | 9 | 30 | 43 | 64 | 80 | 83 | 83 | 83 |

<img src="../figures/thousand_jumps_simulated.png" alt="1,000 simulated jumps, below them 40 filmed ones" width="540">

**This is no proof.** The 14 sets were chosen because their limit fits the films, and car 12 was taken from them because it fails at low speed as the toy does. What the jumps add is how it goes wrong: in 515 of the 521 failed jumps at least one rear wheel sinks below the landing while it is still over the gap, in 432 of them by more than 1 mm. Of the 479 cars that got past, only 7 sank that far.

"Got past" in the simulation means: the car has landed, rolls calmly and is faster than 0.25 m/s. It does not mean a full lap. We followed 20 cars per speed further. At 0.92 m/s 1 of 20 reached the end of the lower road, at 0.94 1, at 0.96 5, at 0.98 12 and at 1.00 11. The others stopped on the way: for the slow ones the landing took nearly all the speed, the fast ones rub along a side wall. The films are kinder. There all 24 launches of C2 on B, with 1.00 m/s on average, got round the lower bend. So these jumps say something about the gap, not about the way behind it. One more difference: the simulated nose dive fits the films within about 2 degrees, but after the nose has touched, the simulated cars roll only about 5 degrees to one side. On film it is about 25. So the jumps do not show which rear wheel comes down first.

**The car of the test case** is wrong at low speed. In an earlier set of 165 jumps with this car, 15 for each speed, this many got past:

| m/s | 0.80 | 0.82 | 0.84 | 0.86 | 0.88 | 0.90 | 0.92 | 0.94 | 0.96 | 0.98 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| of 15 | 13 | 11 | 2 | 0 | 0 | 2 | 10 | 14 | 15 | 15 | 15 |

The successes at 0.80 to 0.84 m/s are cars that scrape over the edge on their belly. On film no car that slow got past: the slowest success was at 0.855 m/s in the jump tracking. That is why the 1,000 jumps use another car.

The motion of all 1,000 jumps: [data/simulated_1000_jumps.md](../data/simulated_1000_jumps.md). The programs: [code/simulate/](../code/simulate/). The programs against each other and against the films: [benchmarks/simulation_engines/](../benchmarks/simulation_engines/).
