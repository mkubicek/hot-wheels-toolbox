# Ghost replay

The same car on both tracks at the same time: the solid car drives the typical run on track A, the see-through car that on track B. You see where the car on A falls behind, and how it gets stuck at jump 3.

**How to open it.** Download `ghost-replay.html` and open it in a browser. On GitHub, click the file and then the button "Download raw file". It is one file of about 5 MB with everything inside. It needs no internet and sends nothing. The browser has to be from the middle of 2023 or newer.

## Buttons and keys

| | |
|---|---|
| Play, Pause, space bar | start and stop |
| 6×, 12×, 30× | how slow the slow motion is |
| Follow, Whole track, Bend from above | where the camera is |
| drag, mouse wheel, two fingers | look around by yourself. A button for the view brings the camera back |
| Colours on the road | shows or hides the coloured stripes |
| chart below | speed along the road. Click into it or drag to go to another moment |
| arrow keys | 0.01 s back or on |

**The panel at the top.** It shows the speed of both cars and how many milliseconds B is ahead: how long ago B was at the place where A is now. In centimetres the lead would shrink every time both cars brake.

**The colours.** Each half of the road belongs to one car: the left half to A, the right half to B, as seen by the driver. The darker the colour, the more speed the car loses there. The darkest colour stands for 0.6 m/s per 10 cm or more.

## What is measured and what is not

This is not one real launch. It is a typical run of car C2, put together from 22 filmed launches on A and 24 on B.

| Part of the route | Where it comes from |
|---|---|
| launch ramp, loop, upper bend, green ramp | speeds fitted to the filmed times |
| jump 3 | tracked in the films, middle path of the launches |
| jumps 1, 2 and 4 | calculated as free flight |
| lower bend and way back, only B | calculated, so that the filmed times come out right. Where on this way the car loses its speed is not measured |

- All speeds have the scale of the fit. It may be off by about 4%.
- The landing after jump 2 is hidden in the films. How much speed goes there is a value of the fit.
- Both cars drive on the 3D model of A. The gap and the drop of B differ by about 1 mm.

The numbers behind it: [RESULTS](../docs/RESULTS.md). What they do not show: [LIMITS](../docs/LIMITS.md).

## Build it yourself

The sources are in [`code/replay/`](../code/replay/). One command builds the page again.

The page contains [three.js](https://threejs.org), Copyright © 2010-2025 three.js authors, under the MIT licence. The room that lights the scene is a part of three.js and is based on Google's [model-viewer](https://modelviewer.dev), Copyright 2021 Google LLC, under the Apache License 2.0. Both licence texts stand in the file, in front of the program.
