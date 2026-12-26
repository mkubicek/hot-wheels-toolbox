"""LiDAR scan against photo mesh: the middle of track A in grey clay, same light, same camera path, no retouching.

    blender -b --factory-startup -P code/render/scan_comparison.py -- --pictures 40 --width 640 --samples 12

Input    models/lidar_closeup_A.glb (phone LiDAR scanner), models/photo_mesh_A.glb (193 phone photos)
Output   out/render/scan_comparison/lidar_0000.png and photo_0000.png to ..._0209.png, 30 pictures per second
Time     finished film (1280 px, 28 samples): 1 s per picture on an Apple M3 Max

The film shows the scan first and then the photo mesh. It needs --model lidar --pictures 0-105 and
--model photo --pictures 82-209; cut_films.py joins them.
The scan ends where the scanning ended. What is missing around it is not an error of the scanner.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

COUNT = 210
MODELS = {"lidar": "lidar_closeup_A.glb", "photo": "photo_mesh_A.glb"}
# from the frame of the photo mesh, which the scan shares, to the frame of the clean model
OFFSET = np.array([-29.015, 20.5, 33.678])


def add_clay_model(name):
    """The bare shape. Blender works out the shading from the triangles, the same way for both models."""
    material = stage.new_material("clay")
    stage.principled(material).inputs["Base Color"].default_value = (0.62, 0.60, 0.57, 1)
    stage.principled(material).inputs["Roughness"].default_value = 0.62
    (piece,) = data.read_glb(data.MODELS / MODELS[name])
    model = stage.add_mesh(name, stage.to_blender(piece.points + OFFSET), piece.triangles, material)
    model.data.polygons.foreach_set("use_smooth", np.ones(len(model.data.polygons), bool))
    model.data.update()
    return model


def main():
    parser = stage.options(__doc__.split("\n")[0], "scan_comparison", width=1280, samples=28)
    parser.add_argument("--model", choices=["both", *MODELS], default="both", help="which model to draw")
    chosen = stage.read_options(parser)
    stage.start(chosen.width, chosen.samples, noise=0.03, bounces=5)
    names = MODELS if chosen.model == "both" else [chosen.model]
    models = {name: add_clay_model(name) for name in names}

    target = (-40, 250, 20)
    stage.add_floor("#1f2227", 0.95, 0.2, 400)
    stage.set_background((0.45, 0.55, 0.8), 0.12)
    stage.add_light((500, 1300, -700), target, 6, 1700, (1, 0.95, 0.88))
    stage.add_light((-1200, 700, 500), target, 7, 1250, (0.62, 0.76, 1))
    stage.add_light((900, 500, 900), target, 5, 420, (1, 0.8, 0.65))
    camera = stage.add_camera()
    middle = np.array([-128, 232, -52.0])

    for picture in data.picture_numbers(chosen.pictures, COUNT):
        x = picture / (COUNT - 1)
        eye = stage.from_angles(middle, 1010 - 40 * x, 250 + 62 * x, 19 - 4 * x)
        stage.aim_camera(camera, eye, middle, lens=42)
        for name in models:
            for other, model in models.items():
                model.hide_render = other != name
            stage.render(chosen.out / f"{name}_{picture:04d}.png")


if __name__ == "__main__":
    main()
