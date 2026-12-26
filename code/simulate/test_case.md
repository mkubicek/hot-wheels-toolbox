# The test case

One jump, described in words and numbers only. Two AI agents got this text and nothing else, and each wrote its own simulation. So an error in the first engine (`jump_2d/engine.js`) would not be copied. Their engines are in `jump_2d_check/` and `jump_3d/`.

The sizes were taken before the final measurement. The measured gaps are 60.0 mm (A) and 60.9 mm (B), the measured drops 30.3 mm (A) and 29.3 mm (B). The test case has 60 mm and 31.7 mm. It is a check of the programs, not a picture of track A or B.

The car values are the middle of a first search with random sets. That search had already used a first estimate of the speed limit from the films. So the test case does not predict the films independently.

Units: mm, g, s. x = driving direction, y = up, z = sideways. x = 0 is the edge of the ramp.

## Track, side view

- **Upper ramp:** a solid plate, 3 mm thick. The road goes straight from (-160, 268.2) to (-1.5, 265.03), then to (-0.6, 264.77) and to the corner (0, 264.18). So it falls by 0.02 mm per mm and has a slightly rounded edge. Below the corner the end face is vertical.
- **Lower road:** a solid plate, 3 mm thick. It starts at x = 60 with a vertical end face and a sharp upper corner at y = 233.3. The road falls by 0.01 mm per mm up to x = 260, then by 0.05 mm per mm up to x = 480.
- **Below:** nothing. If the centre of mass gets below y = 150, the car fell.
- **Option strip L:** a thin stiff strip lies on the lower road and sticks out over the gap by L. It goes from x = 60 - L to x = 120, is 32 mm wide and 0.8 mm thick (top at y = 234.1) and has a sharp corner at its front end. It is rigid.
- **In 3D:** both roads are channels, 38 mm wide inside. The side walls are 8 mm high on the upper ramp. On the lower road they are 20 mm (z = +19) and 9 mm (z = -19) high. The walls start where the road starts.

## Car, one rigid body with two axles

- Mass 35 g, wheelbase 43.5 mm. Centre of mass 22 mm in front of the rear axle and 8.4 mm above the road. Radius of gyration for pitching 19.6 mm (moment of inertia 35 * 19.6²).
- Wheels: radius 5.4 mm, turning freely, rolling resistance about 0.03 of the load. The spin of the wheels may be left out, or each wheel is a disc of 1 g. In 3D a wheel is 5 mm wide, and the outer distance is 32 mm.
- Outline from the side, x from the rear axle, y from the road: (-13, 6) (-7, 3.2) (50, 3.2) (59, 5.7) (59, 9.7) (44.5, 13.7) (28.7, 20) (4.4, 20) (-13, 14). In 3D the body is 27 mm wide.
- Radius of gyration in 3D: 9 mm for rolling, 20 mm for turning.

These masses and inertias are guesses. The car was never weighed or balanced.

## Contacts

Stiff, but not perfectly elastic: when the body drops on the plate, it bounces back with 0.35 to 0.45 of its speed. Sliding friction of the body on plastic is 0.35. Wheels roll along x; sideways they slide with friction 0.4 (3D).

## Start

Both axles stand on the upper ramp, the front axle at x = -12. The car rolls along the ramp with speed v and does not turn.

## Question

For v from 600 to 1200 mm/s, in steps of 10 mm/s:

| Letter | Meaning |
|---|---|
| `+` | got past: the car stands on its wheels on the lower road, has settled, and still rolls faster than 250 mm/s |
| `s` | stuck: upright on the lower road, but slower, or hanging on the edge |
| `.` | fell: through the gap, or it ends on its roof |

The **limit speed** separates failing from passing with the fewest wrong letters.
