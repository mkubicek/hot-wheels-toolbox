"""Step 1 of the film "All 80 launches at once": the dark track, the depth and the glow of every stretch of road.

    blender -b --factory-startup -P code/render/all_launches_layers.py -- --width 960 --samples 24

Input    models/jfd12_track_and_car.glb, data/render/speed_loss_A.csv
Output   out/render/all_launches_layers/: one .npy file per layer (linear light) and layers.json (camera, stretches)
Time     finished film (1920 px, 72 samples): 90 seconds on an Apple M3 Max, 230 MB. With 960 px: 60 MB

The camera stands still in this film. So each layer is drawn only once here, and all_launches_film.py adds them up
for every picture. The ribbon is cut into 16 stretches, so that the glow can follow the cars.
"""

import json
import pathlib
import sys

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

# into how many stretches the ribbon of each part is cut
PARTS = {
    "launch ramp": 1,
    "loop": 5,
    "ramp of jump 2": 1,
    "upper bend": 7,
    "green ramp": 1,
    "landing of jump 3": 1,
}


def cut_places(part, rows, stretches):
    """Row numbers at which a ribbon is cut."""
    if part == "upper bend":  # its first 15 rows are the hot spot where the car lands after jump 2
        rest = np.linspace(15, rows - 1, stretches)[1:].round().astype(int)
        return np.r_[0, 15, rest]
    return np.linspace(0, rows - 1, stretches + 1).round().astype(int)


def add_ribbons():
    """All stretches of the ribbon, hidden. Returns [(object, description)]."""
    material = stage.ribbon_material()
    ribbons = []
    for part, known in stage.ribbon_parts().items():
        place = known.place  # way on the route, mm from the launch
        cuts = cut_places(part, len(place), PARTS[part])
        for number, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            piece = slice(a, b + 1)
            name = f"ribbon_{part.replace(' ', '_')}_{number}"
            ribbon = stage.add_ribbon(
                name, known.position[piece], known.side[piece], known.up[piece], known.loss[piece], material
            )
            ribbon.hide_render = True
            ribbons.append(
                (ribbon, dict(file=name + ".npy", part=part, from_mm=float(place[a]), to_mm=float(place[b])))
            )
    return ribbons


def set_camera(scene):
    """Returns the matrix from places to the picture and the one from places to the camera, for the film script."""
    camera = stage.add_camera()
    target = np.array([-60, 262, -10.0])
    stage.aim_camera(camera, stage.from_angles(target, 1560, 172, 30), target, lens=40)
    camera.data.shift_x = -0.195  # moves the toy to the right half, the chart needs the left one
    bpy.context.view_layer.update()
    to_camera = camera.matrix_world.inverted()
    size = dict(x=scene.render.resolution_x, y=scene.render.resolution_y)
    to_picture = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), **size) @ to_camera
    return [list(row) for row in to_picture], [list(row) for row in to_camera]


def draw_layer(path, precision=np.float16):
    """Draws the scene as it is now and keeps the linear light values as a NumPy file."""
    scene = bpy.context.scene
    picture_file = path.with_suffix(".exr")
    scene.render.filepath = str(picture_file)
    bpy.ops.render.render(write_still=True)
    picture = bpy.data.images.load(str(picture_file))
    picture.colorspace_settings.name = "Non-Color"
    width, height = picture.size
    values = np.empty(width * height * picture.channels, np.float32)
    picture.pixels.foreach_get(values)
    values = values.reshape(height, width, picture.channels)[::-1, :, :3]  # Blender starts at the bottom
    np.save(path, values.astype(precision))
    bpy.data.images.remove(picture)
    picture_file.unlink()
    print("layer", path.name, flush=True)


def draw_depth(scene, path):
    """Distance from the camera instead of light: one clean sample per pixel, no blur between pixels."""
    material = stage.new_material("depth")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    camera_data = nodes.new("ShaderNodeCameraData")
    shine = nodes.new("ShaderNodeEmission")
    links.new(camera_data.outputs["View Z Depth"], shine.inputs["Strength"])
    links.new(shine.outputs[0], nodes["Material Output"].inputs["Surface"])
    cycles = scene.cycles
    usual = dict(
        samples=cycles.samples,
        use_denoising=cycles.use_denoising,
        max_bounces=cycles.max_bounces,
        filter_width=cycles.filter_width,
    )
    bpy.context.view_layer.material_override = material
    cycles.samples, cycles.use_denoising, cycles.max_bounces, cycles.filter_width = 1, False, 0, 0.01
    draw_layer(path, np.float32)
    bpy.context.view_layer.material_override = None
    for key, value in usual.items():
        setattr(cycles, key, value)


def main():
    parser = stage.options(__doc__.split("\n")[0], "all_launches_layers", width=1920, samples=72, film=False)
    chosen = stage.read_options(parser)
    scene = stage.start(chosen.width, chosen.samples, noise=0.02, bounces=5)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    stage.add_track(data.clean_model())
    stage.paint_dark((0.052, 0.058, 0.068), roughness=0.5)
    ribbons = add_ribbons()
    target = (-85, 250, -10)
    stage.add_floor("#15181d", 0.45, 0.205)
    background = stage.set_background((0.35, 0.45, 0.7), 0.10)
    lamps = [
        stage.add_light((-200, 1500, -300), target, 9, 1100, (0.8, 0.88, 1)),
        stage.add_light((-1500, 500, -500), target, 7, 900, (0.55, 0.72, 1)),
        stage.add_light((900, 700, 900), target, 6, 110, (0.75, 0.85, 1)),
    ]
    to_picture, to_camera = set_camera(scene)
    layers = dict(
        width=scene.render.resolution_x,
        height=scene.render.resolution_y,
        to_picture=to_picture,
        to_camera=to_camera,
        ribbons=[about for _, about in ribbons],
    )
    (chosen.out / "layers.json").write_text(json.dumps(layers, indent=1))

    draw_layer(chosen.out / "track.npy")
    draw_depth(scene, chosen.out / "depth.npy")
    for lamp in lamps:
        lamp.hide_render = True
    background.node_tree.nodes["Background"].inputs[1].default_value = 0
    for ribbon, about in ribbons:  # each stretch alone in the dark: its own light and what it throws on the toy
        ribbon.hide_render = False
        draw_layer(chosen.out / about["file"])
        ribbon.hide_render = True


if __name__ == "__main__":
    main()
