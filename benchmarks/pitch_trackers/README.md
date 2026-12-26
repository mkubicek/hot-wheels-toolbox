# Pitch trackers

The hum of the motor gets higher when the motor runs faster. Three methods read its pitch from a phone recording: two trackers that follow it through time, and one long spectrum. Here all three are tested on made-up sounds whose true pitch is known.

- **On sounds like our recordings all three are good to 0.4 Hz**, that is 0.14%. The motors of track A and track B differed by 7.5 to 9 Hz in our recordings. So this difference is not an error of the method.
- **In much louder noise, or next to a louder foreign tone, they can be wrong by 10 Hz and more.** The harmonic sum is the safest, because it also looks at the overtones: one clearly wrong result in 500 sounds.

![Error of the three methods on made-up sounds](results/synthetic_test.png)

## The three methods

| Method | How it works |
|---|---|
| strongest line | takes the loudest pitch between 170 and 300 Hz in windows of half a second. The result is the middle value from 3 to 13 s after switching on |
| harmonic sum | adds up how far a pitch and its next five overtones stand out from the noise, then takes the loudest path through all windows that has no jumps. The result is the middle value of all windows near the most common pitch |
| one spectrum | takes the loudest pitch between 236 and 272 Hz in one spectrum from 6 to 12 s |

## On made-up sounds

Each case has 100 sounds of 16 s. The hum lies between 240 and 260 Hz. It has seven overtones as strong as in our recordings, it creeps up by 1 to 7 Hz, and it wanders a little. The first number is the middle error, the second one the largest error. "Wrong" means more than 2 Hz off.

| Case | Strongest line | Harmonic sum | One spectrum |
|---|---|---|---|
| like our recordings: hum 26 dB above the noise | 0.02 Hz, at most 0.12 Hz (0.05%) | 0.07 Hz, at most 0.27 Hz (0.11%) | 0.03 Hz, at most 0.35 Hz (0.14%) |
| noise 10 dB louder | 0.06 Hz, at most 0.26 Hz (0.10%) | 0.09 Hz, at most 0.42 Hz (0.17%) | 0.04 Hz, at most 0.28 Hz (0.11%) |
| noise 20 dB louder | 0.48 Hz, at most 13.6 Hz (5.3%), **14 of 100 wrong** | 0.18 Hz, at most 4.6 Hz (1.9%), **1 of 100 wrong** | 0.03 Hz, at most 0.55 Hz (0.22%) |
| hum 20 dB weaker, overtones as before | 0.50 Hz, at most 14.8 Hz (6.0%), **10 of 100 wrong** | 0.05 Hz, at most 0.34 Hz (0.14%) | 0.04 Hz, at most 11.9 Hz (4.6%), **1 of 100 wrong** |
| foreign tone 10 Hz above the hum, twice as loud | 10.7 Hz, at most 11.4 Hz (4.6%), **all wrong** | 0.08 Hz, at most 0.19 Hz (0.08%) | 10.6 Hz, at most 11.0 Hz (4.5%), **all wrong** |

All numbers, also the share of single windows that were wrong: [synthetic_test.csv](results/synthetic_test.csv).

## On our four recordings

Motor running without a car, one recording for each track and set of cells. The recordings are private, so nobody else can repeat this part.

| Track, cells | Strongest line | Harmonic sum | One spectrum |
|---|---|---|---|
| A, D | 246.19 Hz | 246.25 Hz | 246.31 Hz |
| B, D | 255.25 Hz | 255.25 Hz | 255.31 Hz |
| A, E | 255.25 Hz | 255.25 Hz | 255.25 Hz |
| B, E | 262.76 Hz | 262.75 Hz | 262.79 Hz |

The three agree within 0.12 Hz. The small differences come from the different pieces of time: the pitch was still rising when the recordings ended. On A with D it went from 241 Hz, one to two seconds after switching on, to 247 Hz after twelve seconds.

[RESULTS.md](../../docs/RESULTS.md#16-motor-and-launch) and [motor_pitch.csv](../../data/motor_pitch.csv) use the last column.

## What this test does not show

- **Pitch is not motor speed in turns per minute.** Nobody measured that.
- **A tracker cannot say why the pitch differs.** In the launch clips the two motors were much closer: below 0.2% with D, 1.4 to 1.7% with E. See [RESULTS.md, section 1.6](../../docs/RESULTS.md#16-motor-and-launch).
- **The made-up sounds are simpler than real ones.** They have no rattling gears, no voices and no echo. Real recordings can only be worse.
- **The launch clips were not tested here.** There the piece of sound before each launch is only about one second long, and it is scaled back from slow motion.

How to run the scripts: [../README.md](../README.md#the-scripts).
