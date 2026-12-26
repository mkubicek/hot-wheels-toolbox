"""Check: do the wheels of the 3D car roll without slipping, and in the right direction? No picture is drawn.

    blender -b --factory-startup -P code/render/check_rolling.py

Input    models/jfd12_track_and_car.glb, data/render/typical_run_A.csv
Output   text only
Time     5 seconds

Places the car at two moments half a millisecond apart and follows two points of a front wheel. On a wheel that
rolls, the highest point moves forward twice as fast as the car, and the point on the road stands still.
The second half of the table shows the same with the wheels turning the wrong way, for comparison.
"""

import pathlib
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

STEP = 0.0005  # seconds


def main():
    stage.start(640, 1)
    car, wheels = stage.add_car(data.clean_model())
    wheel = wheels[0]
    run = data.typical_run("A")
    radius = data.WHEEL_RADIUS / 100  # in Blender units
    print(f"{'turning':10} {'second':>7} {'car':>7} {'top of the wheel':>17} {'bottom of the wheel':>20}   (mm/s)")
    for name, sign in (("as drawn", 1), ("wrong way", -1)):
        for second in (0.930, 0.985):  # on the green ramp and in the air above jump 3
            frames = []
            for moment in (second, second + STEP):
                now = data.moment(run, moment)
                stage.place_car(car, now.position, now.forward, now.up)
                wheel.rotation_euler = (0, sign * now.way / data.WHEEL_RADIUS, 0)
                bpy.context.view_layer.update()
                frames.append(wheel.matrix_world.copy())
            before, after = frames
            forward, up = Vector(stage.turn_to_blender(now.forward)), Vector(stage.turn_to_blender(now.up))
            speeds = []
            for direction in (up, -up):
                on_wheel = before.inverted() @ (before.translation + direction * radius)
                moved = (after @ on_wheel) - (before @ on_wheel)
                speeds.append(moved.dot(forward) * 100 / STEP)
            print(f"{name:10} {second:7.3f} {now.speed * 1000:7.0f} {speeds[0]:17.0f} {speeds[1]:20.0f}")


if __name__ == "__main__":
    main()
