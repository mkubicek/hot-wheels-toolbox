"""Film "where the speed goes", step 1 of 2: the upper bend from above, once the dark toy and once only its pink light.

    blender -b --factory-startup -P code/render/upper_bend.py
    uv run code/render/upper_bend_text.py

Input    models/jfd12_track_and_car.glb, data/render/speed_loss_A.csv
Output   out/render/upper_bend/: track.npy and pink.npy (linear light, square), camera.npy (places -> picture)
Time     finished film (1080 px, 128 samples): 10 seconds on an Apple M3 Max

The camera stands still in this film. So both layers are drawn only once here, and step 2 adds them up for every
picture: the pink light follows the cars.
The colour of the pink road shows how much speed the typical run of car C2 loses there on track A. This is a fit to the
filmed launches, the effect of height is taken out, see data/render/README.md.
"""

import pathlib
import sys

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage
from all_launches_layers import draw_layer


def add_pink_road():
    """A glowing ribbon on the road of the upper bend. The first 18 rows of the table are left out: they belong to the
    hard landing after jump 2, not to the bend."""
    bend = stage.ribbon_parts()["upper bend"]
    position, side, up, loss = (values[18:] for values in (bend.position, bend.side, bend.up, bend.loss))
    stage.add_ribbon("pink road", position, side, up, loss, stage.ribbon_material())


def main():
    parser = stage.options(__doc__.split("\n")[0], "upper_bend", width=1080, samples=128, film=False)
    chosen = stage.read_options(parser)
    scene = stage.start(chosen.width, chosen.samples, noise=0.01, bounces=5)
    scene.render.resolution_y = chosen.width
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    stage.add_track(data.clean_model())
    stage.paint_dark((0.052, 0.058, 0.068), roughness=0.5)
    target = (-85, 250, -110)
    stage.add_floor("#15181d", 0.6, 0.205)
    background = stage.set_background((0.35, 0.45, 0.7), 0.10)
    lamps = [
        stage.add_light((-200, 1500, -300), target, 9, 800, (0.8, 0.88, 1)),
        stage.add_light((-900, 700, -900), target, 7, 600, (0.55, 0.72, 1)),
        stage.add_light((900, 700, 900), target, 6, 200, (0.75, 0.85, 1)),
    ]
    camera = stage.add_camera()
    middle = (-90, 284, -245)  # of the picture
    stage.aim_camera(camera, stage.from_angles(middle, 345, turn=40, height=76), middle, lens=37)
    bpy.context.view_layer.update()
    lens = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=chosen.width, y=chosen.width)
    np.save(chosen.out / "camera.npy", np.array(lens @ camera.matrix_world.inverted()))

    draw_layer(chosen.out / "track.npy")
    add_pink_road()
    for lamp in lamps:
        lamp.hide_render = True
    background.node_tree.nodes["Background"].inputs[1].default_value = 0
    draw_layer(chosen.out / "pink.npy")  # alone in the dark: its own light and what it throws on the toy


if __name__ == "__main__":
    main()
