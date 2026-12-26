# Speed along the whole route

These scripts made [`data/launches.csv`](../../../data/launches.csv) and [`data/speed_curves.csv`](../../../data/speed_curves.csv): speed of every launch at every place of the route.

None of these scripts runs without the private photos and clips. They show how the numbers were made. [../README.md](../README.md) explains the names, the folder `JFD12_PRIVATE` and the programs you need.

The table is in the order of running. A name without a folder is a file that an earlier script has written.

| Script | What it does | Needs | Runs with the data in this repository |
|---|---|---|---|
| `route_strips.py` `0 89` | Colour of the picture along the whole route, picture by picture, for every launch | **launch clips**, data/render/typical_run_B.csv for the route | no |
| `passing_times.py` | When the car passes each place of the route, launch by launch | route.npz and st/, data/render/typical_run_A.csv and typical_run_B.csv | no |
| `speed_per_launch.py` | Smooth speed curves of all 89 launches from the passing times | pas/, data/render/typical_run_A.csv and typical_run_B.csv | no |
| `tables.py` | Writes launches.csv and speed_curves.csv as they are in data/, and compares them with the published files | speeds.npz; data/launches.csv, data/speed_curves.csv for the comparison | no |

The others import these files, they are not scripts of their own:

- `cameras_and_route.py`: cameras of the four launch clips, the list of launches and the typical runs

## Notes

- This is one more evaluation of the launch clips, made for the films and the tables. It measures only the differences between launches on the same track. `speed_per_launch.py` sets the middle C2 curve of each track equal to the typical run, which comes from the main fit. Its speeds have their own scale: 0.81 (A, C1), 0.87 (A, C2), 0.93 (B, C1) and 1.01 m/s (B, C2) at the edge of jump 3. Do not mix them with the rows in [RESULTS](../../../docs/RESULTS.md) 1.3.
- `data/route.csv` is the route that `route_strips.py` writes to `route.npz`, rounded.
- After tidying up, `route_strips.py` was run for two launches (equal to the last bit), the other three for all 89 from the first strips. Of 25,010 passing times one differs by one picture. The two tables differ from the published ones by 0.002 m/s at most.
