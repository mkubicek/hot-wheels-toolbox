"""Film "one lap with names", step 1 of 2: the car drives a calm lap on track B and leaves a bright line.

    blender -b --factory-startup -P code/render/lap_with_names.py
    uv run code/render/lap_with_names_text.py

Input    models/jfd12_track_and_car.glb, data/route.csv, data/render/typical_run_B.csv
Output   square pictures out/render/lap_with_names/0000.png to 0348.png, 30 per second, still without names
         places.npz in the same folder, for step 2: where the named places lie in every picture, when the car passes
         each millimetre of the way, and how far everything else is dimmed at the end
Time     finished film (all pictures, 1080 px, 32 samples): 12 minutes on an Apple M3 Max

MADE UP: the pace of the car. It is calm, and slow over the jumps, so that there is time to read the names. A lap takes
8 s here. The real car needs about 3 s and is fastest right behind the motor. The car is white, because orange stands
for track A in our pictures.
MEASURED: the road, and the flight over jump 3 as the middle path of the launches that drove on.
CALCULATED: the flights over jumps 1, 2 and 4.
The toy is the clean model. It was measured on track A, track B has nearly the same shape.
"""

import pathlib
import sys

import bpy
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage

RATE = 30  # pictures per second
SHUTTER = 0.5  # share of a picture during which the shutter is open
WAITS, STAYS = 0.5, 2.55  # seconds: the car waits before it starts, and the film goes on after the lap
START, LAP = -215, 4220  # mm of way: the car starts on the lane before the motor (0) and drives until it is back there

# The made-up pace: from this place on (mm of way) the car drives this fast (mm per second)
PACE = [
    (START, 330),  # lane to the motor
    (-5, 560),
    (330, 260),  # jump 1
    (560, 640),
    (760, 1250),  # loop: quick, because its rim hides the car
    (1240, 700),
    (1390, 440),
    (1500, 225),  # jump 2
    (1700, 440),  # upper bend
    (2290, 260),
    (2360, 112),  # jump 3
    (2480, 760),  # lower bend
    (3180, 420),  # jump 4
    (3330, 950),  # back to the motor
]

# The named places: mm of way, and how far off the road the mark lies there (mm along x, y and z of the model).
# A jump is marked in the middle of the flight, the upper bend at its outer rim.
NAMED = {
    "Motor": (20, (0, 8, 0)),
    "Jump 1": (454, (0, 8, 0)),
    "Jump 2": (1590, (0, 8, 0)),
    "Upper bend": (1984, (4, 10, -21)),
    "Jump 3": (2420, (0, 6, 0)),
}
LIT_ROAD = (1652, 2520)  # mm of way: the upper bend, the ramp and jump 3 stay lit at the end
FLIGHTS = [(378, 536), (1530, 1652), (2386, 2452)]  # mm of way over a gap: jumps 1, 2 and 3
DARKER = 0.86  # share of its light that everything else loses

CAR_COLOUR = (1.0, 0.97, 0.90)  # linear light
CAR_PLASTIC = {  # as in stage.CLEAR_PLASTIC, the last number is the glow
    "car_clear": ((1.0, 0.95, 0.86), 0.20, 1.0, 1.25),
    "car_wheel": ((0.95, 0.90, 0.80), 0.45, 0.95, 0.12),
}


def timetable():
    """When the car passes each millimetre of the way from START to LAP, in seconds from the beginning of the film."""
    begins, speeds = zip(*PACE)
    speed = np.repeat(np.array(speeds, float), np.diff([*begins, LAP + 1]))  # one for each millimetre
    bell = np.exp(-0.5 * (np.arange(-160, 161) / 48) ** 2)
    speed = np.convolve(np.pad(speed, 160, mode="edge"), bell / bell.sum(), "valid")  # no sudden changes
    way = np.arange(START, LAP + 1)
    # soft start and stop
    speed *= np.sqrt(np.clip((way - START) / 60 + 0.02, 0, 1) * np.clip((LAP - way) / 160 + 0.01, 0, 1))
    return WAITS + np.append(0, np.cumsum(2 / (speed[1:] + speed[:-1])))


# ---------------------------------------------------------------- what gets darker at the end


def add_numbers(thing, name, values):
    """Gives every corner point of a mesh a number that its material can read."""
    thing.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", values.astype(np.float32))


def add_dimmer(material, number="far"):
    """Prepares a material that gets darker where its number "far" is 1. Returns its light, 1 + far * knob, and the
    knob: 0 = full light, -1 = none."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    far = nodes.new("ShaderNodeAttribute")
    far.attribute_name = number
    knob = nodes.new("ShaderNodeValue")
    light = nodes.new("ShaderNodeMath")
    light.operation = "MULTIPLY_ADD"
    light.inputs[2].default_value = 1
    links.new(far.outputs["Fac"], light.inputs[0])
    links.new(knob.outputs[0], light.inputs[1])
    return light.outputs[0], knob.outputs[0]


def add_dimmers_to_track(pieces, lit_road):
    """Every colour of the track can get darker, but not close to the road that stays lit. Returns the knobs."""
    for piece in pieces:
        if not piece.part.startswith("car"):
            away = (piece.points + piece.pivot)[:, None] - lit_road
            away[..., 1] *= np.where(away[..., 1] < 0, 1.25, 1)  # what is below the road counts as further away
            far = data.smooth_step((np.linalg.norm(away, axis=2).min(1) - 24) / 34)  # 0 up to 24 mm, 1 from 58 mm on
            add_numbers(bpy.data.objects[f"{piece.part}_{piece.colour}"], "far", far)
    knobs = []
    for material in bpy.data.materials:
        nodes, links = material.node_tree.nodes, material.node_tree.links
        values = stage.principled(material).inputs
        light, knob = add_dimmer(material)
        knobs.append(knob)
        colour = nodes.new("ShaderNodeVectorMath")
        colour.operation = "SCALE"
        colour.inputs[0].default_value = values["Base Color"].default_value[:3]
        links.new(light, colour.inputs["Scale"])
        links.new(colour.outputs["Vector"], values["Base Color"])
        for name in ("Coat Weight", "Specular IOR Level"):
            shine = nodes.new("ShaderNodeMath")
            shine.operation = "MULTIPLY"
            shine.inputs[1].default_value = values[name].default_value
            links.new(light, shine.inputs[0])
            links.new(shine.outputs[0], values[name])
    return knobs


def add_line(route):
    """The bright line behind the car: a ribbon along the way, 8 mm wide and 2.2 mm above the road.

    Returns three knobs: up to which place it is seen (mm of way), its dimmer, and one that takes the line out of the
    air over the gaps (-1), so that one sees the holes."""
    way, road, up = route[::2, 0], route[::2, 1:4], route[::2, 4:]
    side = np.cross(np.gradient(road, axis=0), up)
    side *= 4 / np.linalg.norm(side, axis=1, keepdims=True)
    points = np.stack([road + 2.2 * up - side, road + 2.2 * up + side], 1).reshape(-1, 3)
    first = 2 * np.arange(len(way) - 1)
    triangles = (first[:, None, None] + np.array([[0, 1, 3], [0, 3, 2]])).reshape(-1, 3)
    material = stage.new_material("line")
    line = stage.add_mesh("line", stage.to_blender(points), triangles, material)
    line.visible_shadow = False
    lit = data.smooth_step((way - 1630) / 24) * data.smooth_step((2470 - way) / 16)  # upper bend, ramp and flight
    add_numbers(line, "way", np.repeat(way, 2))
    add_numbers(line, "far", np.repeat(1 - lit, 2))
    in_the_air = sum(data.smooth_step((way - a) / 6) * data.smooth_step((b - way) / 6) for a, b in FLIGHTS)
    add_numbers(line, "air", np.repeat(in_the_air, 2))

    nodes, links = material.node_tree.nodes, material.node_tree.links
    light, dimmer = add_dimmer(material)
    on_road, flight_knob = add_dimmer(material, "air")
    here = nodes.new("ShaderNodeAttribute")
    here.attribute_name = "way"
    end = nodes.new("ShaderNodeValue")
    behind = nodes.new("ShaderNodeMath")
    behind.operation = "LESS_THAN"
    seen = nodes.new("ShaderNodeMath")
    seen.operation = "MULTIPLY"
    shine = nodes.new("ShaderNodeEmission")
    shine.inputs["Color"].default_value = (2.2, 2.134, 1.98, 1)
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(here.outputs["Fac"], behind.inputs[0])
    links.new(end.outputs[0], behind.inputs[1])
    links.new(light, shine.inputs["Strength"])
    links.new(behind.outputs[0], seen.inputs[0])
    links.new(on_road, seen.inputs[1])
    links.new(seen.outputs[0], mix.inputs[0])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(shine.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["Material Output"].inputs["Surface"])
    return end.outputs[0], dimmer, flight_knob


def paint_car(pieces):
    """White plastic for shell and wheels."""
    stage.CLEAR_PLASTIC.update(CAR_PLASTIC)
    for piece in pieces:
        if piece.colour in CAR_PLASTIC:
            piece.look = (CAR_COLOUR, *piece.look[1:])


def calm_loop():
    """No reflection of a lamp on the orange plastic: a white streak on the loop looks like the line of the car."""
    for name in ("orange", "orange_shade"):
        values = stage.principled(bpy.data.materials[name]).inputs
        values["Roughness"].default_value = 0.55
        values["Coat Roughness"].default_value = 0.5


def find_car_knobs():
    """What makes the car darker: colour, glow and mirror of all its materials, each with its value in full light and
    the share of it that is lost at the end."""
    parts = [thing for thing in bpy.data.objects if thing.name.startswith("car_piece")]
    knobs = []
    for material in {part.material_slots[0].material for part in parts}:
        values = stage.principled(material).inputs
        found = [(values["Base Color"], 0.9), (values["Emission Strength"], 0.95)]
        found += [(node.inputs["Color"], 0.92) for node in material.node_tree.nodes if node.type == "BSDF_GLOSSY"]
        knobs += [(knob, np.array(knob.default_value), loss) for knob, loss in found]
    return knobs


def dim_car(knobs, share):
    """The car gets darker like the track. share: 0 = as bright as it was, 1 = at the end."""
    for knob, full, loss in knobs:
        value = full * (1 - loss * share)
        knob.default_value = value if full.ndim == 0 else (*value[:3], 1)


# ---------------------------------------------------------------- light, camera and motion


def light_the_stage():
    target = (-60, 260, -20)
    stage.add_floor("#0e1116", 0.65, 0.205)
    stage.set_background((0.35, 0.45, 0.7), 0.06)
    stage.add_light((150, 1100, -650), target, 3, 1500, (1, 0.95, 0.88))
    stage.add_light((-900, 700, 350), target, 4, 900, (0.7, 0.82, 1))
    stage.add_light((700, 600, 500), target, 4, 600, (1, 0.8, 0.65))


def move_camera(camera, second, lap_ends):
    """The camera walks slowly round the toy. After the lap it moves in on the upper bend and jump 3."""
    share = min(second / (lap_ends + 1.2), 1)
    share = (share + data.smooth_step(share)) / 2
    close = data.smooth_step((second - lap_ends - 0.05) / 1.9)
    target = np.array([-60, 262, 0]) + share * np.array([-2, 0, -20])
    target = target + close * (np.array([-86, 262, -150]) - target)
    eye = stage.from_angles(target, 1900, turn=352 - 42 * share, height=49 + 3 * share)
    stage.aim_camera(camera, eye, target, lens=(66 + 2 * share) * 1.42**close)


def find_marks(camera, route, seconds, lap_ends):
    """Where the named places lie in every picture, as shares of its width and height."""
    marks = [route[place // 2, 1:4] + off_road for place, off_road in NAMED.values()]  # the route has a row every 2 mm
    places = []
    for second in seconds:
        move_camera(camera, second, lap_ends)
        places.append([stage.in_picture(mark) for mark in marks])
    return np.array(places) / bpy.context.scene.render.resolution_x


def animate(pictures, passes, car, wheels, camera):
    """Animation keys where the shutter opens, half way and where it closes, so that Cycles blurs the motion."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    run = data.typical_run("B")
    before = {}
    for frame in sorted({number + side for number in pictures for side in (-SHUTTER / 2, 0, SHUTTER / 2)}):
        second = max(frame, 0) / RATE
        way = np.interp(second, passes, np.arange(START, LAP + 1))
        on_lap = way if way >= 0 else way + LAP  # the lane before the motor is the end of the lap
        now = data.moment(run, np.interp(on_lap, run.way, np.arange(len(run.way))) / data.ROWS_PER_SECOND)
        stage.place_car(car, now.position, now.forward, now.up)
        move_camera(camera, second, passes[-1])
        for thing in (car, camera):
            turn = thing.rotation_quaternion.copy()
            if thing in before:
                turn.make_compatible(before[thing])  # the same turn has two signs, stay with the one before
            before[thing] = thing.rotation_quaternion = turn
            thing.keyframe_insert("location", frame=frame)
            thing.keyframe_insert("rotation_quaternion", frame=frame)
        camera.data.keyframe_insert("lens", frame=frame)
        for wheel in wheels:
            wheel.rotation_euler = (0, way / data.WHEEL_RADIUS, 0)  # plus = rolling forward
            wheel.keyframe_insert("rotation_euler", frame=frame)


def main():
    parser = stage.options(__doc__.split("\n")[0], "lap_with_names", width=1080, samples=32)
    chosen = stage.read_options(parser)
    scene = stage.start(chosen.width, chosen.samples, noise=0.03, bounces=5)
    scene.render.resolution_y = chosen.width
    scene.view_settings.look = "None"
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = SHUTTER
    scene.render.motion_blur_position = "CENTER"

    route = data.read_numbers("route.csv")
    pieces = data.clean_model()
    stage.add_track(pieces)
    lit_road = route[(route[:, 0] >= LIT_ROAD[0]) & (route[:, 0] <= LIT_ROAD[1])]
    knobs = add_dimmers_to_track(pieces, lit_road[::4, 1:4])
    line_end, line_knob, flight_knob = add_line(route)
    knobs.append(line_knob)
    calm_loop()
    paint_car(pieces)
    car, wheels = stage.add_car(pieces)
    car_knobs = find_car_knobs()
    car.rotation_mode = "QUATERNION"
    light_the_stage()
    camera = stage.add_camera()

    passes = timetable()
    seconds = np.arange(round((passes[-1] + STAYS) * RATE)) / RATE  # one for each picture
    way = np.interp(seconds, passes, np.arange(START, LAP + 1))
    dimmed = data.smooth_step((seconds - passes[-1] + 0.1) / 0.7)  # 0 while the car drives, then 1
    places = find_marks(camera, route, seconds, passes[-1])
    table = {"names": list(NAMED), "places": places, "dimmed": dimmed}
    np.savez(chosen.out / "places.npz", **table, passes_mm=np.arange(START, LAP + 1), passes_s=passes)

    pictures = data.picture_numbers(chosen.pictures, len(seconds))
    animate(pictures, passes, car, wheels, camera)
    for number in pictures:
        scene.frame_set(number)
        line_end.default_value = way[number]
        for knob in knobs:
            knob.default_value = -DARKER * dimmed[number]
        flight_knob.default_value = -dimmed[number]
        dim_car(car_knobs, dimmed[number])
        stage.render(chosen.out / f"{number:04d}.png")


if __name__ == "__main__":
    main()
