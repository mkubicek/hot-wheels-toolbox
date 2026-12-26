# Friction in the upper bend, second fit

A separate evaluation of the same launches: launch speeds ([RESULTS](../../../docs/RESULTS.md) 1.6), the second row of the speeds at jump 3 (1.3), the second friction fit (2.1) and the energy (2.2).

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `places.py` | Reads the places of the car in the upper bend and on the green ramp. Other scripts import from here | route/track_&lt;clip&gt;.json (friction/track_all.py), clips/takeoff.json | no |
| `clock_offset.py` | Offset between the clocks of launch_strips.py and long_strips.py, found in the piece of jump 2 that both contain | clips/up_&lt;clip&gt;_&lt;launch&gt;.npz, on_&lt;clip&gt;_&lt;launch&gt;.npz, nose.json | no |
| `bend_motion.py` | Smooth motion of every launch through the visible part of the upper bend | route/track_&lt;clip&gt;.json, clips/takeoff.json | no |
| `ramp_crops.py` `0 89` | Pictures of the green ramp in which only the orange of the car is left (red minus green), for every launch | **launch clips**, route/par.json, clips/takeoff.json | no |
| `nose_brightness.py` | Brightness of the orange along lines on the green ramp. nose_on_ramp.py imports it | route/crops/ramp_&lt;clip&gt;_&lt;launch&gt;.npz (ramp_crops.py), par.json | no |
| `nose_on_ramp.py` | Place of the car's nose on the green ramp in every picture: the last point with half of the car's own orange | route/crops/ramp_&lt;clip&gt;_&lt;launch&gt;.npz (ramp_crops.py), par.json | no |
| `nose_speed.py` | Speed on the green ramp from the places of the nose | route/nose_ramp.json (nose_on_ramp.py), clips/takeoff.json | no |
| `gather.py` | Puts all times and speeds of every launch on one clock | route/sync.json, nose_ramp.json, track_&lt;clip&gt;.json, clips/sections.json, nose.json, takeoff.json | no |
| `outline_speed.py` | Speed on the green ramp from the tracked outline of the car, as a second reading beside the nose | route/track_&lt;clip&gt;.json, clips/takeoff.json | no |
| `ramp_speed.py` | Compares seven readings of the speed on the green ramp and finds the noise of each one | route/launches.json (gather.py), nose_ramp.json, track_&lt;clip&gt;.json | no |
| `loop_model.py` | Calculates the way from the launch ramp through the loop to jump 2: times and speeds for a given launch speed | photos/ramp.npy, loop.npz, route/launches.json (gather.py) | no |
| `launch_speed.py` | Launch speed and speed in jump 2 of every launch, from the time between the launch mark and jump 2 | route/launches.json (gather.py), photos/ramp.npy, loop.npz | no |
| `ramp_speed_final.py` | Best speed on the green ramp for every launch. Makes the row "tracking along the route" in RESULTS 1.3 | route/launches.json with the launch speeds (launch_speed.py), and the inputs of ramp_speed.py | no |
| `bend_model.py` | Curvature, bank and height of the driving line, and the equation of motion of the car in the upper bend | route/geo.npz and the driving lines, launches.json (gather.py) | no |
| `fit_laws.py` | Friction law of the upper bend, fitted to all launches and all their times together | route/launches.json (complete, after ramp_speed_final.py), track_&lt;clip&gt;.json | no |
| `less_friction.py` | What less friction in the upper bend would do to the speed at jump 3, for every law that fits the launches | the same as fit_laws.py | no |
| `robustness.py` `simple base jm3 jp3` | How much the friction fit moves when a speed scale is wrong, or when the first contact is the same on both tracks | the same as fit_laws.py | no |
| `predict_other_half.py` | **Check**: does the friction law predict launches it has not seen? Fitted on every second launch, tested on the others | the same as fit_laws.py | no |
| `predict_other_cells.py` `D` | **Check**: the same with a harder test. The law is fitted on the launches with one set of cells, tested on the other set | the same as fit_laws.py | no |
| `closed_form.py` | The simple law as a formula: ramp speed from the speed in jump 2, speed in jump 2 from the launch speed | route/rob_simple_base.json (robustness.py), launches.json | no |
| `energy_budget.py` | Where the energy goes between jump 2 and the green ramp, for all four laws, for car C2 on A and on B | route/rob_&lt;law&gt;_base.json (robustness.py), launches.json | no |
| `launch_statistics.py` | Mean, scatter and trend of the launch speed for every track, car and set of cells | route/launches.json (complete, after ramp_speed_final.py) | no |
| `speed_needed.py` | Speed on the green ramp at which half of the launches get past jump 3 | route/launches.json (complete, after ramp_speed_final.py) | no |
| `summary.py` | Collects the second friction analysis into two files | route/launches.json, closed.json, budget.json, rob_*.json, holdpack_*.json (predict_other_cells.py) | no |

## Notes

- It starts with the car places of [`friction/track_all.py`](../friction/track_all.py) and shares the folder `work/route/` with it.
- Four versions of the friction law: `simple` (one friction value), `bank` (with the tilt of the road), `seg` (four pieces of the bend, each with its own value), `joint` (with a sudden loss at two joints). The document gives `simple`.
- `robustness.py` changes one assumption at a time. It was run with `simple base jm3 jp3`, `simple rm25 rp25 tie`, `seg base tie`, `bank base tie jm3` and `joint base`.
- **The friction law is not proven.** `predict_other_half.py` fits it on every second launch and predicts the ramp speed of the others. It misses by 2.8%. A plain rule, "the car keeps a fixed share of its speed", misses by 2.5 and 2.9% ([METHODS](../../../docs/METHODS.md) 6).

## Weak points

- `summary.py` holds ranges that were typed in after reading all outputs: they cover several versions of the law, not only random errors.
- Not run again after tidying up.
