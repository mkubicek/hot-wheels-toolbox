"""Opener film: the typical run on track A at jump 3 as a solid car, among 14 other filmed launches as glass cars.

    blender -b --factory-startup -P code/render/opener.py -- --pictures 0,120,239 --width 640 --samples 8

Input    models/jfd12_track_and_car.glb, data/render/typical_run_A.csv, data/render/launches_at_jump_3.npz
Output   out/render/opener/0000.png to 0419.png, 30 pictures per second, in slow motion
         out/render/opener/bar.json: where the measuring bar lies in each picture, for the label in cut_films.py
Time     finished film (all pictures, 1280 px, 32 samples): 4 s per picture, 28 minutes on an Apple M3 Max

Pictures 300 to 419 are a second shot: the landing of the solid car once more, seen from behind and without glass cars.
From the front it looks as if the car had made it. From behind you see that its rear wheels come down short of the edge.
The white bar shows how short: 8 to 10 mm in the typical run, 8.8 mm on average in the films (docs/RESULTS.md, 1.5).

Every glass car moves with its own speed and fails in its own way. When it starts is NOT real: the cars are spread
out in time on purpose, so that single ones can be told apart and the solid car keeps a free stretch of road.

With --wheel-points nothing is drawn. The script then writes where the wheels of the solid car lie in every
picture, and check_wheels.py uses that to check that the wheels turn the right way in the finished pictures.
"""

import json
import pathlib
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

FIRST_SHOT = 300  # pictures of the first shot
COUNT = 420  # pictures of both shots
CAMERA_STOPS = 239  # picture of the first shot. After it the last glass cars still fail, the camera waits

# Film picture -> real seconds after the start of the launch, with a smooth curve in between.
# The film is slowest between pictures 72 and 140, while the car crosses the gap. It ends when the last glass car stands.
KEY_PICTURES = [0, 72, 140, 190, FIRST_SHOT - 1]
KEY_SECONDS = [0.740, 0.955, 1.060, 1.160, 1.80]
# the same for the second shot. It nearly stands still when the lower rear wheel is as low as the road
KEY_PICTURES_AGAIN = [FIRST_SHOT, 328, 350, 378, COUNT - 1]
KEY_SECONDS_AGAIN = [0.985, 1.055, 1.0935, 1.0985, 1.36]
BAR_PICTURES = (346, 384)  # the measuring bar is seen between these pictures
LANDING_EDGE = np.array([-160.25, 235.0, -49.0])  # where the landing begins ahead of that wheel, mm in the clean model

SOLID_CAR_AT_EDGE = 0.9565  # seconds, when the nose of the solid car is above the edge of jump 3
# Launch and how many seconds before (-) or after (+) the solid car it passes the edge in this film.
# They show every way of failing, in about the real proportions.
GLASS_CARS = [
    ("2-15", -0.460),
    ("1-08", -0.385),
    ("1-20", -0.315),
    ("2-04", -0.245),
    ("2-06", -0.185),
    ("1-02", -0.125),
    ("2-16", -0.068),
    ("1-06", 0.078),
    ("2-10", 0.135),
    ("1-18", 0.190),
    ("1-19", 0.245),
    ("2-13", 0.295),
    ("1-03", 0.345),
    ("2-17", 0.395),
]
SKIN = "car_clear"  # colour name of the shell; of the glass cars only this and the wheels are drawn


def real_second(picture):
    """Smooth curve through the key pictures (cubic pieces, the slope never overshoots)."""
    if picture < FIRST_SHOT:
        pictures, seconds = KEY_PICTURES, KEY_SECONDS
    else:
        pictures, seconds = KEY_PICTURES_AGAIN, KEY_SECONDS_AGAIN
    lengths = np.diff(pictures)
    slopes = np.diff(seconds) / lengths
    # slope at every key picture: harmonic mean of both sides; at the end the film slows down
    middle = [2 * a * b / (a + b) for a, b in zip(slopes[:-1], slopes[1:])]
    at_key = [slopes[0], *middle, slopes[-1] * 0.35]
    k = min(int(np.searchsorted(pictures, picture, side="right")), len(pictures) - 1) - 1
    x = (picture - pictures[k]) / lengths[k]
    return (
        (2 * x**3 - 3 * x * x + 1) * seconds[k]
        + (x**3 - 2 * x * x + x) * lengths[k] * at_key[k]
        + (-2 * x**3 + 3 * x * x) * seconds[k + 1]
        + (x**3 - x * x) * lengths[k] * at_key[k + 1]
    )


# ---------------------------------------------------------------- glass cars


def glass(edge_power=2.6, edge=0.95, face=0.03, shine=1.15):
    """Nearly clear seen from the front, brighter towards the outline. The object colour (red) fades the whole car."""
    material = stage.new_material("glass")
    tree = material.node_tree
    tree.nodes.clear()

    def node(kind, operation=None, inputs=None):
        made = tree.nodes.new(kind)
        if operation:
            made.operation = operation
        for number, value in (inputs or {}).items():
            made.inputs[number].default_value = value
        return made

    outline = node("ShaderNodeLayerWeight", inputs={0: 0.42})
    power = node("ShaderNodeMath", "POWER", {1: edge_power})
    cover = node("ShaderNodeMath", "MULTIPLY_ADD", {1: edge, 2: face})
    this_car = node("ShaderNodeObjectInfo")
    channels = node("ShaderNodeSeparateColor")
    faded = node("ShaderNodeMath", "MULTIPLY")
    surface = node("ShaderNodeNewGeometry")
    front = node("ShaderNodeMath", "SUBTRACT", {0: 1.0})  # 1 on the front of a surface, 0 on its back
    front_only = node("ShaderNodeMath", "MULTIPLY")
    clear = node("ShaderNodeBsdfTransparent")
    light = node("ShaderNodeEmission", inputs={0: (0.62, 0.80, 1.0, 1), 1: shine})
    mix = node("ShaderNodeMixShader")
    result = node("ShaderNodeOutputMaterial")
    for source, target in (
        (outline.outputs["Facing"], power.inputs[0]),
        (power.outputs[0], cover.inputs[0]),
        (this_car.outputs["Color"], channels.inputs[0]),
        (cover.outputs[0], faded.inputs[0]),
        (channels.outputs[0], faded.inputs[1]),
        (surface.outputs["Backfacing"], front.inputs[1]),
        (faded.outputs[0], front_only.inputs[0]),
        (front.outputs[0], front_only.inputs[1]),
        (front_only.outputs[0], mix.inputs[0]),
        (clear.outputs[0], mix.inputs[1]),
        (light.outputs[0], mix.inputs[2]),
        (mix.outputs[0], result.inputs[0]),
    ):
        tree.links.new(source, target)
    return material


def glass_patterns(pieces):
    """One mesh for the body and one for each wheel; the glass cars are copies of them."""
    merged = {}
    for piece in pieces:
        is_wheel = "wheel" in piece.part
        if not piece.part.startswith("car") or not (is_wheel or piece.colour == SKIN):
            continue
        part = merged.setdefault(piece.part, dict(points=[], normals=[], triangles=[], count=0, pivot=piece.pivot))
        part["points"].append(piece.points)
        part["normals"].append(piece.normals)
        part["triangles"].append(piece.triangles + part["count"])
        part["count"] += len(piece.points)
    material = glass()
    patterns = {}
    for name, part in merged.items():
        pattern = stage.add_mesh(
            f"glass_{name}",
            stage.to_blender(np.vstack(part["points"])),
            np.vstack(part["triangles"]),
            material,
            stage.turn_to_blender(np.vstack(part["normals"])),
        )
        pattern.hide_render = True
        patterns[name] = (pattern, part["pivot"])
    return patterns


class GlassCar:
    """One other filmed launch. Its motion comes from launches_at_jump_3.npz, shifted in time."""

    def __init__(self, launch, offset, table, patterns):
        self.row = table["launch"].tolist().index(launch)
        self.table = table
        self.edge_second = float(table["time_at_edge_s"][self.row])
        self.delay = SOLID_CAR_AT_EDGE + offset - self.edge_second
        self.car = stage.add_object(f"glass car {launch}")
        self.parts = {}
        for name, (pattern, pivot) in patterns.items():
            part = pattern.copy()
            bpy.context.scene.collection.objects.link(part)
            part.hide_render = False
            part.parent = self.car
            part.location = stage.to_blender(pivot)
            part.visible_shadow = False  # glass cars throw no shadow and no light on the track
            part.visible_diffuse = False
            part.visible_volume_scatter = False
            self.parts[name] = part

    def hide(self):
        for part in self.parts.values():
            part.hide_render = True

    def move(self, second):
        own_second = second - self.delay
        times = self.table["time_s"]
        step = (own_second - times[0]) * data.ROWS_PER_SECOND
        not_there_yet = step < 0
        step = min(max(step, 0), len(times) - 1.001)
        before, share = int(step), step - int(step)

        def value(key):
            series = self.table[key][self.row]
            return series[before] * (1 - share) + series[before + 1] * share

        visible = 0.0 if not_there_yet else float(value("visible"))
        # a third of a second after the edge the car starts to fade to 45 %, so that later cars stand out
        pictures_after_edge = (own_second - self.edge_second) * 120
        visible *= 1 - 0.55 * float(data.smooth_step((pictures_after_edge - 40) / 30))
        # three of the calculated paths came too close to a wall of the lower road; this keeps them inside
        position = value("position_mm") + value("drawing_shift_mm")
        stage.place_car(self.car, position, value("forward"), value("up"))
        for name, part in self.parts.items():
            part.color = (visible, visible, visible, 1)
            part.hide_render = visible < 0.01
            part.rotation_euler = (0, float(value("wheel_turn_rad")), 0) if "wheel" in name else (0, 0, 0)


# ---------------------------------------------------------------- measuring bar


class MeasuringBar:
    """A white bar on the height of the road, from below the lower rear wheel to the edge of the landing."""

    def __init__(self, wheel):
        white = stage.new_material("white light")
        light = stage.principled(white).inputs
        light["Emission Color"].default_value = (1, 1, 1, 1)
        light["Emission Strength"].default_value = 2.2
        corners = np.array([[x, y, z] for x in (0, 1) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
        sides = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        triangles = [three for a, b, c, d in sides for three in ([a, b, c], [a, c, d])]
        self.wheel = wheel
        self.pieces = [stage.add_mesh(f"bar {i}", corners, triangles, white) for i in range(3)]  # bar and both ends
        self.hide()

    def hide(self):
        for piece in self.pieces:
            piece.hide_render = True

    def move(self, picture, ahead, right):
        """Returns the middle of the bar and how strongly it is seen, or None."""
        first, last = BAR_PICTURES
        strength = float(data.smooth_step(min(picture - first, last - picture) / 6))
        if strength <= 0:
            self.hide()
            return None
        bpy.context.view_layer.update()
        wheel = np.array(self.wheel.matrix_world.translation) * 100  # Blender's frame -> mm of the model
        below = np.array([wheel[0], LANDING_EDGE[1], -wheel[1]])
        beside = right * 4.5  # outside of the wheel, where the camera sees it
        begin, end = below + beside, below + ahead * ((LANDING_EDGE - below) @ ahead) + beside
        up = np.array([0, 1.0, 0])
        thick = 0.9 * strength
        boxes = [(begin, end - begin, thick, thick)]
        boxes += [(place - ahead * thick / 2, ahead * thick, 6 * strength, thick) for place in (begin, end)]
        for piece, (place, along, tall, wide) in zip(self.pieces, boxes):
            axes = np.stack([along, up * tall, right * wide], 1)
            matrix = np.eye(4)
            matrix[:3, :3] = stage.turn_to_blender(axes.T).T / 100
            matrix[:3, 3] = stage.to_blender(place)
            piece.matrix_world = Matrix(matrix.tolist())
            piece.hide_render = False
        return (begin + end) / 2, strength


# ---------------------------------------------------------------- light and camera


def light_the_stage():
    target = (-120, 240, -50)
    stage.add_floor("#23262c", 0.35, 0.205)
    stage.set_background((0.35, 0.45, 0.7), 0.035)
    stage.add_light((150, 820, -250), target, 2.6, 620, (1, 0.93, 0.84))
    stage.add_light((-650, 420, 350), target, 4, 420, (0.55, 0.72, 1))
    stage.add_light((420, 260, 420), target, 3, 160, (1, 0.62, 0.42))


def directions(run):
    """Level directions at jump 3: ahead and to the right"""
    ahead = data.moment(run, 0.95).forward * [1, 0, 1]
    ahead /= np.linalg.norm(ahead)
    return ahead, np.cross(ahead, [0, 1, 0])


def aim(camera, picture, ahead, right, focus):
    """The camera flies slowly along jump 3 and comes closer, in the second shot behind the car. Its angles are counted
    from the driving direction."""
    if picture < FIRST_SHOT:
        share = float(data.smooth_step(min(picture / CAMERA_STOPS, 1)))
        target = (1 - share) * np.array([-118, 250, -64.0]) + share * np.array([-168, 240, -34.0])
        turn, height = np.radians(44 - 30 * share), np.radians(25 - 3 * share)
        distance, lens, f_stop = 292 - 42 * share, 36 + 2 * share, 0.6
    else:
        share = float(data.smooth_step((picture - FIRST_SHOT) / (COUNT - 1 - FIRST_SHOT)))
        target = (1 - share) * np.array([-138, 246, -50.0]) + share * np.array([-158, 240, -38.0])
        turn, height = np.radians(120 + 10 * share), np.radians(30)
        distance, lens, f_stop = 215 - 25 * share, 40, 1.4
    direction = (ahead * np.cos(turn) + right * np.sin(turn)) * np.cos(height) + np.array([0, np.sin(height), 0])
    stage.aim_camera(camera, target + direction * distance, target, lens=lens, focus=focus, f_stop=f_stop)


def main():
    parser = stage.options(__doc__.split("\n")[0], "opener", width=1280, samples=32)
    parser.add_argument("--wheel-points", action="store_true", help="only write wheel_points.json, draw nothing")
    chosen = stage.read_options(parser)

    scene = stage.start(chosen.width, chosen.samples, noise=0.04, bounces=5)
    scene.cycles.transparent_max_bounces = 96  # a ray passes many glass cars
    pieces = data.clean_model()
    stage.add_track(pieces)
    car, wheels = stage.add_car(pieces)
    light_the_stage()
    camera = stage.add_camera()
    run = data.typical_run("A")
    table = dict(np.load(data.DATA / "render" / "launches_at_jump_3.npz"))
    patterns = glass_patterns(pieces)
    glass_cars = [GlassCar(launch, offset, table, patterns) for launch, offset in GLASS_CARS]
    ahead, right = directions(run)
    bar = MeasuringBar(next(wheel for wheel in wheels if wheel.name == "car_wheelRR"))

    wheel_points, bar_places = [], {}
    for picture in data.picture_numbers(chosen.pictures, COUNT):
        second = real_second(picture)
        now = data.moment(run, second)
        stage.place_car(car, now.position, now.forward, now.up)
        for wheel in wheels:
            wheel.rotation_euler = (0, now.way / data.WHEEL_RADIUS, 0)  # plus = rolling forward
        for other in glass_cars:
            if picture < FIRST_SHOT:
                other.move(second)
            else:
                other.hide()
        seen = bar.move(picture, ahead, right)
        aim(camera, picture, ahead, right, focus=now.position)
        if seen:
            bar_places[picture] = [*stage.in_picture(seen[0]), seen[1]]
        if chosen.wheel_points:
            wheel_points.append(dict(picture=picture, wheels=stage.wheel_rings(car, wheels)))
        else:
            stage.render(chosen.out / f"{picture:04d}.png")
    if chosen.wheel_points:
        stage.write_wheel_points(chosen.out, wheel_points)
    elif bar_places:
        about = dict(width=chosen.width, about="picture: [x, y, how strongly it is seen]", pictures=bar_places)
        (chosen.out / "bar.json").write_text(json.dumps(about))


if __name__ == "__main__":
    main()
