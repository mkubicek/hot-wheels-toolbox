"""Film "forty launches", step 1 of 2: 40 filmed launches on track A at jump 3, one car after the other.

    blender -b --factory-startup -P code/render/forty_launches.py
    uv run code/render/forty_launches_text.py

Input    models/jfd12_track_and_car.glb, data/route.csv, data/launches.csv, data/render/forty_launches.npz
Output   square pictures in out/render/forty_launches/, step 2 puts them together:
         0000.png to 0275.png   the toy and the cars that are on the way, 30 pictures per second
         cover/0000.png ...     only the shape of these cars: they hide those that got stuck before them
         stuck/1-12.png ...     each of the 17 cars that got stuck, where it stands at the end, cut out
         outline/1-12.png ...   only the shape of its shell and wheels, twice as large, for its white outline
Time     finished film (all pictures, 1080 px, 32 samples): 17 minutes on an Apple M3 Max

MEASURED on film: how each launch ended, how fast its car comes to the edge, and how each of the 23 cars falls into the
gap, from 0.07 s after the edge until measured_until_s in the data file. One camera cannot see the way sideways.
CALCULATED: the rest of each fall, at most 0.11 s of it is seen. The 17 cars that stay all follow the middle path of
the launches that ended like this, each at its own speed. Where they stand is measured for 9 of them and estimated from
the pictures for the other 8.
MADE UP: the order and the starts. In reality 4 to 14 seconds lie between two launches. The film starts three times
slower than reality and gets up to twice as fast. No two solid cars touch.
Shown are the first ten launches of each combination of car and batteries. Both cars are drawn alike.
"""

import pathlib
import sys

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

LIT_ROAD = (2074, 2734)  # mm of way: from the upper bend over jump 3 to the lower bend
STEP_BACK = ("orange", "orange_shade", "copper")  # colours of the toy that would compete with the cars
SHUTTER = 0.5  # share of a picture during which the shutter is open
ON_THE_WAY = 5  # never are more cars on the way at the same time
FADE = 0.06  # seconds in which a car goes out, or makes room for the see-through copy of it that step 2 draws
DARK_BEGINS, DARK_ENDS = 60, 120  # mm below the edge of the ramp: there a falling car leaves the light


# ---------------------------------------------------------------- the toy


def dim_the_toy(pieces):
    """Only the road at jump 3 stays in full light. What is further away gets dark, so that the cars catch the eye."""
    route = data.read_numbers("route.csv")
    road = route[(route[:, 0] >= LIT_ROAD[0]) & (route[:, 0] <= LIT_ROAD[1])][::4, 1:4]
    for piece in pieces:
        if not piece.part.startswith("car"):
            away = (piece.points + piece.pivot)[:, None] - road
            away[..., 1] *= np.where(away[..., 1] < 0, 1.35, 1)  # what is below the road counts as further away
            # full light up to 28 mm from the road, 7 % of it from 50 mm on
            light = 1 - 0.93 * data.smooth_step((np.linalg.norm(away, axis=2).min(1) - 28) / 22)
            mesh = bpy.data.objects[f"{piece.part}_{piece.colour}"].data
            mesh.attributes.new("light", "FLOAT", "POINT").data.foreach_set("value", light.astype(np.float32))
    for material in bpy.data.materials:  # only those of the toy, the cars are not there yet
        nodes, links = material.node_tree.nodes, material.node_tree.links
        values = stage.principled(material).inputs
        light = nodes.new("ShaderNodeAttribute")
        light.attribute_name = "light"
        colour = nodes.new("ShaderNodeVectorMath")
        colour.operation = "SCALE"
        share = 0.35 if material.name in STEP_BACK else 1
        colour.inputs[0].default_value = share * np.array(values["Base Color"].default_value[:3])
        links.new(light.outputs["Fac"], colour.inputs["Scale"])
        links.new(colour.outputs["Vector"], values["Base Color"])
        for name in ("Coat Weight", "Specular IOR Level"):
            shine = nodes.new("ShaderNodeMath")
            shine.operation = "MULTIPLY"
            shine.inputs[1].default_value = values[name].default_value
            links.new(light.outputs["Fac"], shine.inputs[0])
            links.new(shine.outputs[0], values[name])


def light_the_stage():
    target = (-120, 240, -50)
    stage.add_floor("#101318", 0.6, 0.205)
    stage.set_background((0.35, 0.45, 0.7), 0.035)
    stage.add_light((150, 820, -250), target, 2.6, 620, (1, 0.93, 0.84))
    stage.add_light((-650, 420, 350), target, 4, 420, (0.55, 0.72, 1))
    stage.add_light((420, 260, 420), target, 3, 160, (1, 0.62, 0.42))


def set_up_camera():
    """It stands still behind the gap, on the right side of the road, and looks back at the ramp."""
    target = data.EDGE_3 + 70 * data.FORWARD_3 - [0, 10, 0]
    focus = data.EDGE_3 + 60 * data.FORWARD_3 - [0, 20, 0]
    eye = stage.from_angles(target, distance=228, turn=200.31, height=34)
    stage.aim_camera(stage.add_camera(), eye, target, lens=32, focus=focus, f_stop=2.4)


# ---------------------------------------------------------------- the cars


def let_fade(material):
    """The object colour changes how a car looks: red fades it out, green takes its light away."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    surface = nodes["Material Output"].inputs["Surface"]
    this_car = nodes.new("ShaderNodeObjectInfo")
    channels = nodes.new("ShaderNodeSeparateColor")
    black = nodes.new("ShaderNodeEmission")
    black.inputs["Strength"].default_value = 0
    clear = nodes.new("ShaderNodeBsdfTransparent")
    lit = nodes.new("ShaderNodeMixShader")
    faded = nodes.new("ShaderNodeMixShader")
    links.new(this_car.outputs["Color"], channels.inputs[0])
    links.new(channels.outputs["Green"], lit.inputs[0])
    links.new(black.outputs[0], lit.inputs[1])
    links.new(surface.links[0].from_socket, lit.inputs[2])
    links.new(channels.outputs["Red"], faded.inputs[0])
    links.new(clear.outputs[0], faded.inputs[1])
    links.new(lit.outputs[0], faded.inputs[2])
    links.new(faded.outputs[0], surface)
    return material


def move_steadily(thing):
    """Same speed all the way from key to key. Without this Blender starts and stops softly."""
    for curve in thing.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"


class Cars:
    """The 40 launches in the order of the film. Five 3D cars are enough, they are used again and again."""

    def __init__(self, pieces):
        self.table = dict(np.load(data.DATA / "render" / "forty_launches.npz"))
        self.clock = self.table["clock_s"]
        # all cars share their materials, so only the first one changes them
        self.cars = [stage.add_car(pieces, let_fade), *(stage.add_car(pieces) for _ in range(ON_THE_WAY - 1))]
        for car, _ in self.cars:
            car.rotation_mode = "QUATERNION"

    def moment(self, launch, second):
        """Place, forward, up and turn of the wheels at one moment. second: 0 when the nose is at the edge."""
        times = self.table["time_s"]
        row = min(max((second - times[0]) * data.ROWS_PER_SECOND, 0), len(times) - 1.001)
        before, share = int(row), row % 1
        series = (self.table[name][launch] for name in ("position_mm", "forward", "up", "wheel_turn_rad"))
        return [values[before] * (1 - share) + values[before + 1] * share for values in series]

    def look(self, launch, second):
        """How solid a car is and how much light it gets, both from 0 to 1."""
        if second < self.table["time_s"][0]:
            return 0, 0
        solid = 1 - data.smooth_step((second - self.table["solid_until_s"][launch]) / FADE)
        below = data.EDGE_3[1] - self.moment(launch, second)[0][1]
        light = 1 - data.smooth_step((below - DARK_BEGINS) / (DARK_ENDS - DARK_BEGINS))
        return solid * (light > 0), light

    def show(self, number, launch, second, solid=1, light=1):
        """One of the 3D cars shows one moment of a launch."""
        car, wheels = self.cars[number]
        position, forward, up, wheel_turn = self.moment(launch, second)
        stage.place_car(car, position, forward, up)
        for wheel in wheels:
            wheel.rotation_euler = (0, wheel_turn, 0)
        for part in car.children_recursive:
            part.color = (solid, light, 1, 1)
            part.hide_render = False

    def clear(self):
        for car, wheels in self.cars:
            for thing in (car, *wheels):
                thing.animation_data_clear()
            for part in car.children_recursive:
                part.hide_render = True

    def drive(self, picture):
        """All cars that are on the way in one picture of the film, blurred by their own movement."""
        self.clear()
        step = np.gradient(self.clock)[picture]  # real seconds from one picture to the next
        number = 0
        for launch, start in enumerate(self.table["start_s"]):
            second = self.clock[picture] - start
            solid, light = self.look(launch, second)
            if solid < 0.01:
                continue
            car, wheels = self.cars[number]
            before = None
            for side in (-0.5, 0.5):  # keys half a picture before and after, Cycles blurs the way between them
                self.show(number, launch, second + side * step, solid, light)
                turn = car.rotation_quaternion.copy()
                if before is not None:
                    turn.make_compatible(before)  # the same turn has two signs, stay with the one before
                car.rotation_quaternion = before = turn
                car.keyframe_insert("location", frame=picture + side)
                car.keyframe_insert("rotation_quaternion", frame=picture + side)
                for wheel in wheels:
                    wheel.keyframe_insert("rotation_euler", frame=picture + side)
            for thing in (car, *wheels):
                move_steadily(thing)
            number += 1
        bpy.context.scene.frame_set(picture)

    def stand(self, launch):
        """Only one car, where it stands at the end."""
        self.clear()
        self.show(0, launch, self.table["time_s"][-1])


def main():
    parser = stage.options(__doc__.split("\n")[0], "forty_launches", width=1080, samples=32)
    chosen = stage.read_options(parser)
    scene = stage.start(chosen.width, chosen.samples, noise=0.04, bounces=5)
    scene.render.resolution_y = chosen.width
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = SHUTTER
    scene.render.motion_blur_position = "CENTER"
    scene.cycles.transparent_max_bounces = 64  # a ray passes the clear shells of several cars

    pieces = data.clean_model()
    stage.add_track(pieces)
    dim_the_toy(pieces)
    light_the_stage()
    set_up_camera()
    toy = [thing for thing in scene.objects if thing.type == "MESH"]
    cars = Cars(pieces)
    pictures = data.picture_numbers(chosen.pictures, len(cars.clock))
    stayed = {row["launch"] for row in data.read_rows("launches.csv") if row["stayed_on_lower_road"] == "yes"}
    stuck = [(launch, name) for launch, name in enumerate(cars.table["launch"]) if name in stayed]

    for picture in pictures:
        cars.drive(picture)
        stage.render(chosen.out / f"{picture:04d}.png")

    # From here on only the cars are drawn: the toy still hides parts of them, but it is not seen itself.
    for thing in toy:
        thing.is_holdout = True
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    for launch, name in stuck:
        cars.stand(launch)
        stage.render(chosen.out / "stuck" / f"{name}.png")

    # Now only the shape of the cars counts: one plain material for everything.
    bpy.context.view_layer.material_override = let_fade(stage.new_material("shape"))
    scene.cycles.use_denoising = False
    for picture in pictures:
        cars.drive(picture)
        stage.render(chosen.out / "cover" / f"{picture:04d}.png")

    # The white outline goes round the shell and the wheels, not round the parts inside and below.
    car, _ = cars.cars[0]
    for part in car.children_recursive:
        if part.data and part.data.materials[0].name not in ("car_clear", "car_wheel"):
            bpy.data.objects.remove(part)
    scene.render.resolution_percentage = 200
    for launch, name in stuck:
        cars.stand(launch)
        stage.render(chosen.out / "outline" / f"{name}.png")


if __name__ == "__main__":
    main()
