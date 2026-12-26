# Pitch of the motor

Does one motor turn more slowly? The pitch of its hum gives a hint, in separate recordings and in the quiet seconds before every launch ([RESULTS](../../../docs/RESULTS.md) 1.6).

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `pitch_alone.py` | **Result**: pitch of each motor running alone, from the four sound recordings | **motor recordings** | no |
| `pitch_alone_second.py` | **Check**: the same four recordings with another method, a sum over six harmonics and a smooth path through the pitch | **motor recordings** | no |
| `pitch_in_clips.py` | **Result**: pitch of the motor in the launch clips, from the quiet seconds before every launch | **launch clips**, clips/launch_list.py | no |
| `pitch_in_clips_second.py` | **Check**: pitch of the motor in the launch clips with another method, every harmonic on its own over whole blocks | **launch clips**, clips/launch_list.py | no |

## Notes

- The launch clips are slow motion: five times slower, with the sound. The scripts multiply the pitch by five.
- `pitch_alone.py` uses seconds 3 to 13 of each recording: 246.19 Hz (A, D), 255.25 (B, D), 255.25 (A, E) and 262.76 (B, E). `data/motor_pitch.csv` and the chart use seconds 6 to 12 ([`code/render/chart_sound.py`](../../render/chart_sound.py)). The two differ by about 0.1 Hz at most.
- After tidying up, all four scripts were run again on the private recordings and clips. The results were the same as before.

## Weak point

- For B with E before the launches of C2, only a part of the launches has a clear hum: 4 of 13 in the usual piece of sound, 7 of 13 in a longer one. The document gives the longer one (264.0 Hz).
