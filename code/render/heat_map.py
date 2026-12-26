"""Heat map, step 1 of 2: the dark track with a ribbon on its road that glows where the car loses speed.

    blender -b --factory-startup -P code/render/heat_map.py
    uv run code/render/heat_map_labels.py

Input    models/jfd12_track_and_car.glb, data/render/speed_loss_A.csv
Output   out/render/heat_map/track.png and label_points.json; step 2 writes the text
Time     finished picture (1600 px, 64 samples): 15 seconds on an Apple M3 Max

The loss belongs to the typical run of car C2 on track A. The effect of height is taken out, so a climb does
not glow. It is a fit to the filmed launches, not a direct measurement at every place.
"""

import json
import pathlib
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage


def main():
    parser = stage.options(__doc__.split("\n")[0], "heat_map", width=1600, samples=64, film=False)
    chosen = stage.read_options(parser)
    scene = stage.start(chosen.width, chosen.samples, noise=0.03, bounces=5)
    stage.add_track(data.clean_model())
    stage.paint_dark((0.045, 0.05, 0.058), roughness=0.55)
    material = stage.ribbon_material()
    for name, part in stage.ribbon_parts().items():
        stage.add_ribbon(name, part.position, part.side, part.up, part.loss, material)

    target = (-85, 250, -10)
    stage.add_floor("#15181d", 0.45, 0.205)
    stage.set_background((0.35, 0.45, 0.7), 0.09)
    stage.add_light((-200, 1500, -300), target, 9, 900, (0.8, 0.88, 1))
    stage.add_light((-1500, 500, -500), target, 7, 700, (0.55, 0.72, 1))
    camera = stage.add_camera()
    middle = np.array([-60, 262, -10.0])
    stage.aim_camera(camera, stage.from_angles(middle, 1560, 172, 30), middle, lens=40)
    camera.data.shift_x = -0.09  # room for the title
    camera.data.shift_y = 0.045
    bpy.context.view_layer.update()

    # where the lines of the labels end, as pixels of a picture of 1600 x 900
    points = {}
    for name, row in (("upper bend", 106), ("landing of jump 3", 10)):
        view = world_to_camera_view(scene, camera, Vector(stage.to_blender(data.speed_loss()[name].position[row])))
        points[name] = [round(view.x * 1600), round((1 - view.y) * 900)]
    (chosen.out / "label_points.json").write_text(json.dumps(points))
    stage.render(chosen.out / "track.png")


if __name__ == "__main__":
    main()
