"""Film: one lap behind the car, like a tiny racing drone.

    blender -b --factory-startup -P code/render/fpv_lap.py -- --pictures 26-208

Input    models/jfd12_track_and_car.glb, data/render/typical_run_B.csv
Output   out/render/fpv_lap/0026.png ..., 30 pictures per second
         with --check instead: path.npz (camera of every picture) and the free room around the camera as text
Time     1280 px, 32 samples: 2.5 to 3 s per picture, about 10 minutes for the film on an Apple M3 Max

The car drives on the measured line, but how fast it goes is made up. Two views: chase (behind the car) and hood (on
its roof). flight.py holds the whole motion.

For the opener of our thread the same flight started inside the picture on the box of the toy. The first 25 pictures are
only for that. They need two files that are not here, because the print on the box belongs to its maker: --start, the
camera of the print, and --shape, the shape that the toy has on the print.
"""

import json
import pathlib
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = pathlib.Path(__file__).resolve().parent
own = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
# stage.py and render_data.py lie beside this script, or in the folder given with --code
sys.path[:0] = [str(HERE), *([own[own.index("--code") + 1]] if "--code" in own else [])]
import flight
import render_data as data
import stage

SHUTTER = 0.5  # share of a picture during which the shutter is open
KEYS = 4  # animation keys per picture; a multiple of 4 has keys where the shutter opens and closes

# The sky from straight up to straight down: height in degrees, colour on the screen
SKY = [
    (90, "#1d68bd"),
    (50, "#2f80d4"),
    (22, "#5aa5e8"),
    (6, "#8cc6f4"),
    (-3, "#9bcff7"),
    (-25, "#82bff2"),
    (-90, "#72b3ec"),
]
FLOOR, FLOOR_RAYS = "#8fc8f5", "#b0dcfb"
FLOOR_HEIGHT = 20.2  # mm, the table top of the model lies at 20.5
MIDDLE = (-60, 330, -40)  # mm, middle of the toy: the lamps point there
# At the top of the loop the road faces down and gets no sun. A soft lamp in the middle of the loop helps while the
# car is there: place in mm, watts, and between which places of the lap (mm of way) it comes on and goes off
LOOP_LAMP, LOOP_LAMP_POWER = (-87, 483, -3), 70
LOOP_LAMP_ON, LOOP_LAMP_OFF = (450, 700), (1340, 1520)
# The road of the loop is plain, so nothing would show the speed there. Soft bands of light lie across it, as bright as
# the glints on the print; they come and go with the lamp.
LOOP_AHEAD, BAND_COLOUR = (0.57, 0.0, 0.82), (1.0, 0.36, 0.045, 1)
BATTERY_BOX = ((-192, 20, 40), (-55, 64, 148))  # mm, two opposite corners of the space with the batteries
# The streaks of light radiate from the printed flash, as on the box: its direction, seen from the camera of the print,
# and the place on the floor below it
FLASH_DIRECTION, FLASH_FLOOR = (-0.97, -0.12, -0.20), (-120, FLOOR_HEIGHT, -60)


# ---------------------------------------------------------------- the world: sky blue with faint streaks of light, as on the box


def streaks(count=170, seed=5):
    """Faint streaks of light like comets that radiate from one point. Returns brightness for (turn, distance)."""
    rng = np.random.default_rng(seed)
    turns, distances = 2880, 1024
    picture = np.zeros((turns, distances), np.float32)
    angle = (np.arange(turns) + 0.5) * 360 / turns
    away = (np.arange(distances) + 0.5) * 180 / distances
    for _ in range(count):
        middle, width = rng.uniform(0, 360), rng.uniform(0.12, 0.75) ** 1.5 + 0.10
        begin = rng.uniform(12, 150)
        end = begin + rng.uniform(10, 46)
        across = np.exp(-0.5 * (((angle - middle + 180) % 360 - 180) / width) ** 2)
        along = np.clip((away - begin) / (end - begin), 0, 1)
        along = along**1.6 * np.clip((end - away) / (0.06 * (end - begin)), 0, 1)
        picture += (rng.uniform(0.05, 0.26) * across[:, None] * along[None]).astype(np.float32)
    # broad, very soft fans of light behind them
    fans = np.zeros(turns)
    for _ in range(26):
        middle, width = rng.uniform(0, 360), rng.uniform(1.5, 6)
        fans += rng.uniform(0.02, 0.07) * np.exp(-0.5 * (((angle - middle + 180) % 360 - 180) / width) ** 2)
    reach = np.interp(away, [0, 20, 60, 120, 160, 180], [0, 0.4, 1, 1, 0.4, 0])
    return picture + (fans[:, None] * reach[None]).astype(np.float32)


def sky_picture(towards, width=4096):
    """The sky as a panorama picture (linear light), with the streaks around the direction given in Blender's frame."""
    height = width // 2
    turn = (0.5 - (np.arange(width) + 0.5) / width) * 2 * np.pi
    rise = ((np.arange(height) + 0.5) / height - 0.5) * np.pi
    steps = np.array([degrees for degrees, _ in SKY[::-1]], float)
    colours = np.array([stage.linear(colour) for _, colour in SKY[::-1]])
    column = np.stack([np.interp(np.degrees(rise), steps, colours[:, c]) for c in range(3)], 1)
    level, upright = np.cos(rise)[:, None], np.repeat(np.sin(rise)[:, None], width, 1)
    direction = np.stack([level * np.cos(turn), level * np.sin(turn), upright], -1)
    towards = np.asarray(towards, float) / np.linalg.norm(towards)
    side = np.cross(towards, [0, 0, 1])
    side /= np.linalg.norm(side)
    over = np.cross(side, towards)
    light = streaks()
    row = (np.arctan2(direction @ over, direction @ side) / (2 * np.pi) % 1) * light.shape[0]
    place = np.arccos(np.clip(direction @ towards, -1, 1)) / np.pi * light.shape[1] - 0.5
    r0, p0 = np.floor(row).astype(int), np.clip(np.floor(place).astype(int), 0, light.shape[1] - 2)
    a, b = (row - r0)[..., None], np.clip(place - p0, 0, 1)[..., None]
    r0, r1 = r0 % light.shape[0], (r0 + 1) % light.shape[0]
    near = light[r0, p0][..., None] * (1 - b) + light[r0, p0 + 1][..., None] * b
    far = light[r1, p0][..., None] * (1 - b) + light[r1, p0 + 1][..., None] * b
    glow = near * (1 - a) + far * a
    picture = column[:, None] * (1 - glow) + np.array([0.93, 0.98, 1.0]) * glow
    return np.concatenate([picture, np.ones((height, width, 1))], -1).astype(np.float32)


def add_sky(towards, light=1.0):
    """Hangs up the sky. It is seen by the camera and lights the scene."""
    pixels = sky_picture(towards)
    picture = bpy.data.images.new("sky", pixels.shape[1], pixels.shape[0], float_buffer=True, is_data=False)
    picture.colorspace_settings.name = "Linear Rec.709"
    picture.pixels.foreach_set(pixels.ravel())
    picture.pack()
    world = stage.set_background((1, 1, 1), 1.0)
    nodes, links = world.node_tree.nodes, world.node_tree.links
    panorama = nodes.new("ShaderNodeTexEnvironment")
    panorama.image = picture
    path = nodes.new("ShaderNodeLightPath")
    strength = nodes.new("ShaderNodeMapRange")
    strength.inputs["To Min"].default_value = light
    strength.inputs["To Max"].default_value = 1.0
    links.new(path.outputs["Is Camera Ray"], strength.inputs["Value"])
    links.new(panorama.outputs["Color"], nodes["Background"].inputs["Color"])
    links.new(strength.outputs["Result"], nodes["Background"].inputs["Strength"])


def add_melting_floor():
    """A light blue floor that becomes clear far away from the toy, so that no horizon is seen."""
    floor = stage.add_floor(FLOOR, 0.35, FLOOR_HEIGHT / 100, size=60)
    material = floor.data.materials[0]
    nodes, links = material.node_tree.nodes, material.node_tree.links
    place = nodes.new("ShaderNodeNewGeometry")
    distance = nodes.new("ShaderNodeVectorMath")
    distance.operation = "DISTANCE"
    distance.inputs[1].default_value = tuple(stage.to_blender([0, FLOOR_HEIGHT, 0]))
    fade = nodes.new("ShaderNodeMapRange")
    fade.interpolation_type = "SMOOTHERSTEP"
    fade.inputs["From Min"].default_value = 7.0
    fade.inputs["From Max"].default_value = 22.0
    # faint broad rays on the floor, so that one sees it rush by
    from_flash = nodes.new("ShaderNodeVectorMath")
    from_flash.operation = "SUBTRACT"
    from_flash.inputs[1].default_value = tuple(stage.to_blender(FLASH_FLOOR))
    direction = nodes.new("ShaderNodeVectorMath")  # not the angle: it would jump somewhere and leave a hard line
    direction.operation = "NORMALIZE"
    rays = nodes.new("ShaderNodeTexNoise")
    rays.inputs["Scale"].default_value = 6.0
    rays.inputs["Detail"].default_value = 1.0
    shade = nodes.new("ShaderNodeMapRange")
    shade.inputs["From Min"].default_value, shade.inputs["From Max"].default_value = 0.36, 0.74
    paint = nodes.new("ShaderNodeMix")
    paint.data_type = "RGBA"
    paint.inputs[6].default_value = (*stage.linear(FLOOR), 1)
    paint.inputs[7].default_value = (*stage.linear(FLOOR_RAYS), 1)
    links.new(place.outputs["Position"], from_flash.inputs[0])
    links.new(from_flash.outputs[0], direction.inputs[0])
    links.new(direction.outputs[0], rays.inputs["Vector"])
    links.new(rays.outputs[0], shade.inputs["Value"])
    links.new(shade.outputs["Result"], paint.inputs[0])
    links.new(paint.outputs[2], stage.principled(material).inputs["Base Color"])
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(place.outputs["Position"], distance.inputs[0])
    links.new(distance.outputs["Value"], fade.inputs["Value"])
    links.new(fade.outputs["Result"], mix.inputs["Fac"])
    links.new(stage.principled(material).outputs["BSDF"], mix.inputs[1])
    links.new(clear.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], nodes["Material Output"].inputs["Surface"])
    stage.principled(material).inputs["Specular IOR Level"].default_value = 0.35
    return floor


def add_sun(direction, strength, colour, angle):
    """Parallel light; direction: where it comes from, in the frame of the model."""
    lamp = bpy.data.lights.new("sun", "SUN")
    lamp.energy, lamp.color, lamp.angle = strength, colour, np.radians(angle)
    sun = stage.add_object("sun", lamp)
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = Vector(stage.turn_to_blender(direction)).to_track_quat("Z", "Y")
    return sun


def light_the_box_art():
    """Sky, floor and lamps, close to the picture on the box."""
    add_sky(stage.turn_to_blender(FLASH_DIRECTION), light=0.8)
    add_melting_floor()
    add_sun((0.75, 1.25, 0.55), 2.7, (1.0, 0.90, 0.76), 7)
    # two large soft lamps, mostly for the highlights on the plastic
    for place, target, size, power, colour in (
        ((-500, 1300, 900), MIDDLE, 7, 900, (1.0, 0.96, 0.90)),
        ((300, 900, -1300), MIDDLE, 6, 500, (0.80, 0.92, 1.0)),
    ):
        lamp = stage.add_light(place, target, size, power, colour)
        lamp.visible_camera = False


def band_the_loop():
    """Soft bands of light across the orange road, evenly round the middle of the loop. Returns the knob, 0 to 1."""
    material = bpy.data.materials["orange"]
    nodes, links = material.node_tree.nodes, material.node_tree.links

    def node(kind, **values):
        thing = nodes.new(kind)
        for name, value in values.items():
            setattr(thing, name, value)
        return thing

    place = node("ShaderNodeNewGeometry")
    arm = node("ShaderNodeVectorMath", operation="SUBTRACT")
    arm.inputs[1].default_value = tuple(stage.to_blender(LOOP_LAMP))
    ahead = node("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    ahead.inputs[1].default_value = tuple(stage.turn_to_blender(LOOP_AHEAD))
    high = node("ShaderNodeSeparateXYZ")
    turn = node("ShaderNodeMath", operation="ARCTAN2")  # 0 at the top of the loop
    noise = node("ShaderNodeTexNoise", noise_dimensions="1D")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 2.6, 0.0
    bright = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    bright.inputs["From Min"].default_value, bright.inputs["From Max"].default_value = 0.42, 0.66
    knob = node("ShaderNodeValue")
    share = node("ShaderNodeMath", operation="MULTIPLY")
    away = node("ShaderNodeVectorMath", operation="LENGTH")  # only on the loop, not on the orange road below it
    near = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    near.inputs["From Min"].default_value, near.inputs["From Max"].default_value = 2.1, 2.6
    near.inputs["To Min"].default_value, near.inputs["To Max"].default_value = 0.85, 0.0
    both = node("ShaderNodeMath", operation="MULTIPLY")
    paint = node("ShaderNodeMix", data_type="RGBA")
    solid = stage.principled(material).inputs["Base Color"]
    paint.inputs[6].default_value = (0.80, 0.108, 0.005, 1)  # the orange of polish()
    paint.inputs[7].default_value = BAND_COLOUR
    links.new(place.outputs["Position"], arm.inputs[0])
    links.new(arm.outputs[0], ahead.inputs[0])
    links.new(arm.outputs[0], high.inputs[0])
    links.new(ahead.outputs["Value"], turn.inputs[0])
    links.new(high.outputs["Z"], turn.inputs[1])
    links.new(turn.outputs[0], noise.inputs["W"])
    links.new(noise.outputs[0], bright.inputs["Value"])
    links.new(bright.outputs["Result"], share.inputs[0])
    links.new(knob.outputs[0], share.inputs[1])
    links.new(arm.outputs[0], away.inputs[0])
    links.new(away.outputs["Value"], near.inputs["Value"])
    links.new(share.outputs[0], both.inputs[0])
    links.new(near.outputs["Result"], both.inputs[1])
    links.new(both.outputs[0], paint.inputs[0])
    links.new(paint.outputs[2], solid)
    return knob.outputs[0]


def light_the_loop(film, pictures, power):
    """Fades a soft lamp in the middle of the loop in and out with the car. Pictures outside the loop stay the same."""
    lamp = bpy.data.lights.new("loop lamp", "POINT")
    lamp.shadow_soft_size, lamp.color = 0.6, (1.0, 0.94, 0.86)
    light = stage.add_object("loop lamp", lamp)
    light.location = stage.to_blender(LOOP_LAMP)
    light.visible_camera = False
    bands = band_the_loop()
    begin, end = LOOP_LAMP_ON, LOOP_LAMP_OFF
    for picture in sorted({n + k for n in pictures for k in (-1, 0, 1)}):
        way = film.way[(picture + 4) * flight.STEPS]
        share = flight.soft_step((way - begin[0]) / (begin[1] - begin[0]))
        share *= 1 - flight.soft_step((way - end[0]) / (end[1] - end[0]))
        lamp.energy = power * float(share)
        lamp.keyframe_insert("energy", frame=picture)
        bands.default_value = float(share)
        bands.keyframe_insert("default_value", frame=picture)


def polish():
    """The plastic of the toy a bit shinier than in the dark films, and the orange as orange as on the box.

    The dark films use another conversion to screen colours (AgX), which moves the red orange of the model to orange.
    Here the colours themselves do it. The clear car gets more of its own colour and less glow."""
    for material in bpy.data.materials:
        if material.name in ("orange", "blue", "green", "navy", "orange_shade"):
            values = stage.principled(material).inputs
            values["Roughness"].default_value = 0.30
            values["Coat Weight"].default_value = 0.7
            values["Coat Roughness"].default_value = 0.06
            if material.name == "orange":
                values["Base Color"].default_value = (0.80, 0.108, 0.005, 1)
        elif material.name == "car_clear":
            stage.principled(material).inputs["Emission Strength"].default_value = 0.45
            for name in ("Base Color", "Emission Color"):
                stage.principled(material).inputs[name].default_value = (0.92, 0.23, 0.006, 1)
            straight = stage.CLEAR_PLASTIC["car_clear"][1]  # share of the solid colour if one looks straight at it
            for node in material.node_tree.nodes:
                if node.type == "MAP_RANGE" and abs(node.inputs["To Min"].default_value - straight) < 1e-6:
                    node.inputs["To Min"].default_value = 0.34


# ---------------------------------------------------------------- motion


def take_out_batteries(pieces):
    """The model shows the battery box open. Without batteries it is a plain blue tray, as calm as on the print."""
    low, high = np.array(BATTERY_BOX)
    for piece in pieces:
        if piece.part == "track" and piece.colour in ("black", "copper", "silver"):
            middle = (piece.points + piece.pivot)[piece.triangles].mean(1)
            piece.triangles = piece.triangles[~((middle > low) & (middle < high)).all(1)]


class PrintShape:
    """The shape in which the toy is drawn on the box, from print_shape.npz: every point and the road are moved."""

    def __init__(self, path, pieces, run):
        table = np.load(path)
        ends = np.cumsum(table["count"])
        track = [piece for piece in pieces if not piece.part.startswith("car")]
        if [len(piece.points) for piece in track] != list(table["count"]):
            sys.exit(f"{path} does not belong to this model")
        self.offsets = {id(piece): o for piece, o in zip(track, np.split(table["offset"].astype(float), ends[:-1]))}
        self.way, self.way_offset, self.length = table["way"], table["way_offset"], float(run.way[-1])
        self.forms = []

    def road(self, way):
        """How far the road is moved at a place of the lap."""
        return np.array([np.interp(way % self.length, self.way, column) for column in self.way_offset.T])

    def add_to(self, piece, thing):
        """Gives an object of the track the second shape."""
        thing.shape_key_add(name="true", from_mix=False)
        form = thing.shape_key_add(name="print", from_mix=False)
        moved = stage.to_blender(piece.points + piece.pivot + self.offsets[id(piece)])
        form.data.foreach_set("co", moved.astype(np.float32).ravel())
        thing.cycles.use_deform_motion = False
        self.forms.append(form)

    def forget(self):
        """From now on the toy has its true shape."""
        for form in self.forms:
            form.id_data.animation_data_clear()
            form.value = 0
        self.forms = []


def animate(film, pictures, camera, car, wheels, motors, shape=None):
    """Writes animation keys for camera, car and wheels around the wanted pictures, so that Cycles can blur them."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    reach = int(np.ceil(SHUTTER / 2 * KEYS))
    wanted = sorted({round(n * KEYS + k) for n in pictures for k in range(-reach, reach + 1)})
    last = {}

    def turn(thing, matrix):
        """A rotation as a quaternion that stays on the same side as the one before."""
        q = matrix.to_quaternion()
        if thing.name in last and last[thing.name].dot(q) < 0:
            q.negate()
        last[thing.name] = q.copy()
        thing.rotation_mode = "QUATERNION"
        thing.rotation_quaternion = q

    for step in wanted:
        moment = step / KEYS
        row = int(round((moment - film.picture[0]) * flight.STEPS))
        axes = stage.turn_to_blender(film.rows[row]).T  # columns: right, up, backward
        camera.location = stage.to_blender(film.eye[row])
        turn(camera, Matrix(axes.tolist()))
        camera.data.angle = float(np.radians(film.angle[row]))
        bent = float(flight.share_of_print_shape(moment)) if shape else 0.0
        place, nose = film.car.position[row], film.car.forward[row]
        if bent:  # both axles stand on the bent road, so the car tilts with it
            front, rear = (shape.road(film.way[row] + side) for side in (flight.HALF_AXLES, -flight.HALF_AXLES))
            place = place + bent * (front + rear) / 2
            nose = nose + bent * (front - rear) / (2 * flight.HALF_AXLES)
        stage.place_car(car, place, nose, film.car.up[row])
        matrix = car.matrix_world.copy()
        car.location = matrix.translation
        turn(car, matrix.to_3x3())
        for thing in (camera, car):
            thing.keyframe_insert("location", frame=moment)
            thing.keyframe_insert("rotation_quaternion", frame=moment)
        camera.data.shift_x, camera.data.shift_y = film.shift[row]
        for name in ("lens", "shift_x", "shift_y"):
            camera.data.keyframe_insert(name, frame=moment)
        for wheel in wheels:
            wheel.rotation_euler = (0, film.way[row] / data.WHEEL_RADIUS, 0)  # plus = rolling forward
            wheel.keyframe_insert("rotation_euler", frame=moment)
        for motor, sense, place, moved in motors:
            motor.rotation_euler = (0, 0, sense * moment * 1.3)
            motor.location = stage.to_blender(place + bent * moved)
            motor.keyframe_insert("rotation_euler", frame=moment)
            motor.keyframe_insert("location", frame=moment)
        for form in shape.forms if shape else ():
            form.value = bent
            form.keyframe_insert("value", frame=moment)


def add_motors(pieces, shape=None):
    """The two foam wheels of the launcher as things that can turn. They are taken out of the track before."""
    motors = []
    for piece in pieces:
        points = piece.points + piece.pivot
        middle = (points.min(0) + points.max(0)) / 2
        motor = stage.add_object(piece.part)
        motor.location = stage.to_blender(middle)
        colour = stage.plastic(piece.colour, piece.look)
        normals = stage.turn_to_blender(piece.normals)
        stage.add_mesh(piece.part + " foam", stage.to_blender(points - middle), piece.triangles, colour, normals, motor)
        moved = shape.offsets[id(piece)].mean(0) if shape else np.zeros(3)
        motors.append((motor, -1 if piece.part.endswith("L") else 1, middle, moved))
    return motors


# ---------------------------------------------------------------- how close the camera comes to the track


def check(film, pieces, out, shape=None):
    """Prints the free room around the camera for every picture and between pictures; writes path.npz."""
    track = [piece for piece in pieces if not piece.part.startswith("car")]
    ends = np.cumsum([0] + [len(piece.points) for piece in track])
    points = np.vstack([piece.points + piece.pivot for piece in track])
    triangles = np.vstack([piece.triangles + first for piece, first in zip(track, ends)]).tolist()
    colours = np.repeat([piece.colour for piece in track], [len(piece.triangles) for piece in track])
    offsets = np.vstack([shape.offsets[id(piece)] for piece in track]) if shape else None
    tree, now = None, None
    room, nearest = [], []
    for moment, eye in zip(film.picture, film.eye):
        bent = float(flight.share_of_print_shape(np.round(moment))) if shape else 0.0
        if tree is None or bent != now:
            now = bent
            tree = BVHTree.FromPolygons((points + bent * offsets if bent else points).tolist(), triangles)
        _, _, face, distance = tree.find_nearest(Vector(eye))
        floor = eye[1] - FLOOR_HEIGHT
        room.append(min(distance, floor))
        nearest.append(colours[face] if distance < floor else "floor")
    room = np.array(room)
    table = flight.per_picture(film)
    at = (np.arange(film.count) + 4) * flight.STEPS
    half = flight.STEPS // 2
    table["room"] = np.array([room[i - half : i + half + 1].min() for i in at])  # also half a picture before and after
    rows = np.stack([table["right"], table["up"], -table["forward"]], 1)
    between = np.einsum("nij,nkj->nik", rows[1:], rows[:-1])
    table["turn"] = np.r_[0, np.degrees(np.arccos(np.clip((np.trace(between, axis1=1, axis2=2) - 1) / 2, -1, 1)))]
    np.savez(out / "path.npz", **table)
    print("pictures", film.count, " smallest room", table["room"].min().round(1), "mm")
    for n in np.argsort(table["room"])[:12]:
        print(f"   picture {n:3d}  way {table['way'][n]:6.0f}  room {table['room'][n]:5.1f} mm to {nearest[at[n]]}")
    print("largest turn per picture", table["turn"].max().round(1), "degrees in picture", table["turn"].argmax())
    jump = np.abs(np.diff(table["turn"]))
    print("largest change of that", jump.max().round(1), "degrees in picture", jump.argmax() + 1)


# ---------------------------------------------------------------- main


def main():
    parser = stage.options(__doc__.split("\n")[0], "fpv_lap", width=1280, samples=32)
    parser.add_argument("--view", choices=sorted(flight.VIEWS), default="chase")
    parser.add_argument(
        "--start", type=pathlib.Path, help="camera.json: the camera of the print (not in this repository)"
    )
    parser.add_argument(
        "--shape", type=pathlib.Path, help="print_shape.npz: the shape of the toy on the print (not here)"
    )
    parser.add_argument("--code", type=pathlib.Path, help="folder with stage.py and render_data.py")
    parser.add_argument("--check", action="store_true", help="only measure the room around the camera, draw nothing")
    parser.add_argument(
        "--margin", type=float, default=0.0, help="extra picture on all four sides, in widths; same middle"
    )
    parser.add_argument("--look", default="Khronos PBR Neutral", help="view transform of Blender, or transform:look")
    parser.add_argument("--still", action="store_true", help="no motion blur")
    parser.add_argument("--loop-lamp", type=float, default=LOOP_LAMP_POWER, help="watts of the lamp in the loop")
    chosen = stage.read_options(parser)

    run = data.typical_run("B")
    start = flight.read_start(chosen.start)
    film = flight.flight(run, chosen.view, start)
    pieces = data.clean_model()
    shape = PrintShape(chosen.shape, pieces, run) if chosen.shape else None
    if chosen.check:
        check(film, pieces, chosen.out, shape)
        (chosen.out / "screen.json").write_text(json.dumps(start.screen))
        return
    scene = stage.start(chosen.width, chosen.samples, noise=0.03, bounces=5)
    transform, _, look = chosen.look.partition(":")
    scene.view_settings.look = "None"
    scene.view_settings.view_transform = transform
    scene.view_settings.look = look or "None"
    scene.render.fps = 30
    if chosen.margin:
        extra = 2 * round(chosen.margin * chosen.width)
        scene.render.resolution_x += extra
        scene.render.resolution_y += extra
        film.angle = np.degrees(2 * np.arctan(np.tan(np.radians(film.angle / 2)) * (1 + extra / chosen.width)))
        film.shift = film.shift / (1 + extra / chosen.width)
    scene.render.use_motion_blur = not chosen.still
    scene.render.motion_blur_shutter = SHUTTER
    scene.render.motion_blur_position = "CENTER"
    take_out_batteries(pieces)
    track = [piece for piece in pieces if piece.part == "track"]
    stage.add_track(track)
    pictures = [n for n in data.picture_numbers(chosen.pictures, film.count) if n < film.count]
    if shape and min(pictures) < flight.UNBEND[1]:
        for piece in track:
            shape.add_to(piece, bpy.data.objects[f"{piece.part}_{piece.colour}"])
    motors = add_motors([piece for piece in pieces if piece.part.startswith("motor")], shape)
    car, wheels = stage.add_car(pieces)
    light_the_box_art()
    if chosen.loop_lamp:
        light_the_loop(film, pictures, chosen.loop_lamp)
    polish()
    camera = stage.add_camera()
    animate(film, pictures, camera, car, wheels, motors, shape)
    times = []
    for picture in pictures:
        begin = time.time()
        if shape and shape.forms and picture >= flight.UNBEND[1] + 1:
            shape.forget()
        scene.frame_set(picture)
        stage.render(chosen.out / f"{picture:04d}.png")
        times.append(time.time() - begin)
    rest = np.mean(times[1:] or times)
    print(f"{len(times)} pictures, {np.mean(times):.2f} s per picture, without the first {rest:.2f} s")


if __name__ == "__main__":
    main()
