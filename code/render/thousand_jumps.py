"""Film "1,000 simulated jumps", step 1 of 2: two jumps close up, then all 1,000, sorted from slow to fast.

    blender -b --factory-startup -P code/render/thousand_jumps.py
    uv run code/render/thousand_jumps_text.py

Input    data/simulated_1000_jumps.npz, data/render/simulation_blocks.json, models/jfd12_track_and_car.glb
Output   out/render/thousand_jumps/0000.png to 0248.png, square, 30 pictures per second, still without words
         out/render/thousand_jumps/field.json for step 2: where the field stands in the last picture
Time     finished film (all pictures, 1080 px, 24 samples): about 12 minutes on an Apple M3 Max, 2 to 5 s per picture

A track is blue until the result of its jump shows. Then it turns light green if the car got past, else grey. Only in
the first scene the ramps have the green of the toy.

SIMULATED: how every car jumps, with its own speed and its own small launch errors. No car in here was filmed. Ramp and
landing are the plain blocks of the simulation.
CALCULATED here: the last centimetres on the ramp, with constant speed, and the end of a fall, which the data leave out.
MADE UP: when a car starts, the order within a column, the posts, and the last 260 mm of the landing. The first two cars
move 5 times slower than in reality, all others 6 times.
"""

import json
import math
import pathlib
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_data as data
import stage
import style

RATE, COUNT = 30, 249  # pictures per second, number of pictures. Step 2 lets the last one stay

# Pairs of times are seconds of the film: from, to.
# Places are mm: x in driving direction from the edge of the ramp, y up, z towards the camera.

# The first scene: two jumps of the table, shown in advance on the two front tracks of a column
FIRST_TWO = 9, 830  # rows of the table, counted from 0: 0.802 m/s falls down, 0.999 m/s gets past
FIRST_COLUMN = 4
BLUE_AGAIN = 2.70, 2.98  # these two tracks turn blue again, and their cars vanish

# The field
BORDER = 910  # mm/s: lies between two columns. On film car C2 never got past below it and always above it
COLUMNS = 7, 8  # below the border and above it
STEP, DEPTH = 700, 5280  # from one column to the next, and from the front to the back
RAMP, LANDING_END = -160, 520  # where a track begins and ends. In the simulation the landing ends at 260
GROUND = -190  # height of the floor. Cars that fall vanish in it
MIRROR = np.array([1, 1, -1])  # the simulation has the tall wall on the right, the toy on the left
COME_UP = 2.70, 4.45  # the tracks come up, the nearest first
STARTS = 4.05, 6.05  # the cars start by chance, few at first, then more and more

# The camera
FLIGHT = 2.60, 4.95  # from the first two cars to a place straight above the field
# At first and when it flies off: x, y, z that it looks at (from the second track), distance, turn, height, lens
NEAR = np.array([(6, 238, 36, 400, 108, 24, 42), (38, 222, 40, 410, 102, 23, 42)])
LEFT, RIGHT, BOTTOM = 154, 952, 570  # where the field stands in the last picture, in pixels of 1080

SIMULATION = json.loads((data.DATA / "render" / "simulation_blocks.json").read_text())
MASS_AHEAD = SIMULATION["centre_of_mass_ahead_of_rear_axle_mm"]
MASS_ABOVE = SIMULATION["centre_of_mass_above_road_mm"]
LANDING, ROAD = SIMULATION["blocks"]["landing"]["points_mm"][0][:2]  # x of its edge, y of its road


def share_of(second, begin, end):
    """0 before begin, 1 after end, evenly in between."""
    return np.clip((second - begin) / (end - begin), 0, 1)


def flown(second):
    """0: the camera is still close to the first two cars, 1: it stands above the field."""
    return data.smooth_step(share_of(second, *FLIGHT))


def directions(quaternions):
    """Where nose and roof of a car point; the quaternions are (w, x, y, z)."""
    w, x, y, z = np.moveaxis(quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True), -1, 0)
    nose = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    roof = np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return nose, roof


class Jumps:
    """What every car does, where and when. All arrays have 1,002 rows: the jumps of the field, slow to fast, and at the
    end the two of the first scene once more."""

    def __init__(self):
        table = data.simulated_jumps()
        self.number = np.append(np.arange(len(table["speed_mm_s"])), FIRST_TWO)
        self.pose = table["pose"][self.number].astype(float)  # centre of mass (mm) and turn as a quaternion
        self.speed = table["speed_mm_s"][self.number].astype(float)
        self.got_past = table["got_past"][self.number]
        self.step = table["time_s"][1]  # seconds from one pose to the next
        self.fall_on()
        self.wheel_turn = self.wheel_turns()
        self.sort_into_field()
        self.set_the_clock()

    # ---------------------------------------------------------------- the jumps

    def fall_on(self):
        """The data of a falling car end in the air. It goes on for 0.3 s in free fall, with its last speed and spin."""
        more, gravity = round(0.3 / self.step), np.array([0, -9810, 0])
        self.pose = np.concatenate([self.pose, np.repeat(self.pose[:, -1:], more, 1)], 1)
        for car in np.flatnonzero(self.pose[:, -1, 1] < ROAD - 5):
            pose = self.pose[car]
            last = np.flatnonzero((pose[1:] != pose[:-1]).any(1))[-1]  # the pose after it can come too early
            speed = (pose[last, :3] - pose[last - 4, :3]) / (4 * self.step) + gravity * 2 * self.step
            time = self.step * np.arange(1, len(pose) - last)[:, None]
            pose[last + 1 :, :3] = pose[last, :3] + speed * time + gravity * time**2 / 2
            turn = Quaternion(pose[last, 3:])
            axis, angle = (turn @ Quaternion(pose[last - 4, 3:]).inverted()).to_axis_angle()
            for row in range(last + 1, len(pose)):
                turn = Quaternion(axis, angle / 4) @ turn
                pose[row, 3:] = turn

    def wheel_turns(self):
        """Way driven along the car's own nose / wheel radius, so the wheels of a stuck car stand still."""
        nose, _ = directions(self.pose[..., 3:])
        speed = (np.gradient(self.pose[..., :3], self.step, axis=1) * nose).sum(-1)
        way = np.cumsum((speed[:, 1:] + speed[:, :-1]) / 2 * self.step, 1)
        turns = np.concatenate([np.zeros((len(way), 1)), way], 1) / data.WHEEL_RADIUS
        return turns + self.number[:, None] * 0.7  # not all wheels start at the same angle

    def results(self):
        """When the result of a jump shows, in real seconds. Got past: the rear axle is 20 mm behind the edge of the
        landing. Missed: the car is slower than 0.25 m/s after it has landed, at the latest after 0.275 s."""
        time = self.step * np.arange(self.pose.shape[1])
        nose, roof = directions(self.pose[..., 3:])
        rear_axle = self.pose[..., 0] - MASS_AHEAD * nose[..., 0] + (data.WHEEL_RADIUS - MASS_ABOVE) * roof[..., 0]
        slow = (time > 0.12) & (np.gradient(self.pose[..., 0], self.step, axis=1) < 250) | (time > 0.274)
        return time[np.where(self.got_past[:, None], rear_axle > LANDING + 20, slow).argmax(1)]

    # ---------------------------------------------------------------- the field and the clock

    def sort_into_field(self):
        """Columns by speed, the slowest on the left. The order within a column means nothing. There the exceptions are
        spread evenly, because pure chance makes clusters that look like a second reason."""
        dice = np.random.default_rng(4)
        speed = self.speed[:-2]
        slow, fast = np.flatnonzero(speed < BORDER), np.flatnonzero(speed >= BORDER)
        columns = [*np.array_split(slow, COLUMNS[0]), *np.array_split(fast, COLUMNS[1])]
        self.place = np.zeros((len(self.speed), 3))
        for number, cars in enumerate(columns):
            by_result = [dice.permutation(cars[self.got_past[cars] == past]) for past in (True, False)]
            few, many = sorted(by_result, key=len)
            rows, taken = np.arange(len(cars)), np.zeros(len(cars), bool)
            wanted = np.arange(len(few)) + 0.5 + dice.uniform(-0.4, 0.4, len(few))
            for row in wanted * len(cars) / max(len(few), 1):
                taken[np.where(taken, np.inf, np.abs(rows + 0.5 - row)).argmin()] = True  # the nearest free row
            cars[taken], cars[~taken] = few, many  # now sorted from the front to the back
            self.place[cars, 0] = number * STEP
            self.place[cars, 2] = DEPTH / 2 - (rows + 0.5) * DEPTH / len(cars)
        self.twins = columns[FIRST_COLUMN][:2]  # the tracks of the field that stand where the first scene plays
        self.place[-2:] = self.place[self.twins]

    def set_the_clock(self):
        """Film seconds at which every track comes up, its car begins the simulated motion, and its result shows."""
        first = np.arange(len(self.number)) >= len(self.number) - 2
        self.slower = np.where(first, 5, 6)
        rolls = np.where(first, 78, 45) / self.speed  # real seconds on the ramp before the simulated motion
        self.waits = np.where(first, np.inf, rolls)  # the first two are already rolling when the film begins
        chance = np.random.default_rng(3).uniform(0, 1, len(first))
        self.begins = np.where(first, 0, STARTS[0] + (STARTS[1] - STARTS[0]) * np.sqrt(chance)) + rolls * self.slower
        results = self.results()
        results[-2] = 0.33  # the first car that falls: when it has almost left the picture
        self.shows = self.begins + results * self.slower
        self.changes = np.where(first, 0.2, 0.1)  # seconds in which the colour changes
        way = np.linalg.norm(self.place - self.place[-1], axis=1)
        self.comes = COME_UP[0] + (COME_UP[1] - COME_UP[0]) * (way / way.max()) ** 0.62
        self.comes[self.twins] = BLUE_AGAIN[1]

    def own_time(self, second):
        """Real seconds since each car began its simulated motion. Below zero it still waits or rolls on the ramp."""
        return np.maximum((second - self.begins) / self.slower, -self.waits)

    def read(self, table, own_time):
        """A table with one row per car and one column per time step: its values for every car at its own time."""
        place = np.clip(own_time / self.step, 0, table.shape[1] - 1.001)
        cars, before = np.arange(len(place)), place.astype(int)
        share = (place - before).reshape(-1, *[1] * (table.ndim - 2))
        return table[cars, before] * (1 - share) + table[cars, before + 1] * share

    def wheels(self, own_time):
        """How far the wheels of every car have turned."""
        return self.read(self.wheel_turn, own_time) + np.minimum(own_time, 0) * self.speed / data.WHEEL_RADIUS

    def poses(self, own_time):
        """Centre of mass, nose and roof of every car, mirrored to the toy."""
        pose = self.read(self.pose, own_time)
        nose, roof = directions(pose[:, 3:])
        centre = pose[:, :3] + (np.minimum(own_time, 0) * self.speed)[:, None] * nose
        return centre * MIRROR, nose * MIRROR, roof * MIRROR

    def looks(self, second):
        """How far each track and each car has come up, and the other three numbers for can_change; all from 0 to 1."""
        again = share_of(second, *BLUE_AGAIN)
        cars = share_of(second, self.comes, self.comes + 0.27)
        tracks = cars.copy()
        tracks[-2:], tracks[self.twins] = again < 1, again == 1  # same place, and at this moment the same look
        cars[-2:] = 1 - again
        shown = data.smooth_step((second - self.shows) / self.changes)
        shown[-2:] *= 1 - data.smooth_step(again)
        own_ramp = np.zeros(len(shown))
        own_ramp[-2:] = 1 - data.smooth_step(again)
        return tracks, cars, np.where(self.got_past, 1, 1 - shown), np.where(self.got_past, shown, 0), own_ramp

    # ---------------------------------------------------------------- the camera

    def last_view(self):
        """Pixels per mm and the camera of the last picture, straight above the field."""
        end = (sum(COLUMNS) - 1) * STEP + LANDING_END
        scale = (RIGHT - LEFT) / (end - RAMP)
        target = RAMP + (540 - LEFT) / scale, ROAD, DEPTH / 2 - (BOTTOM - 540) / scale
        return scale, np.array([*target, 1080 / scale * 60 / 36, 90, 90, 60])

    def view(self, second):
        """The camera: x, y, z that it looks at, distance, turn, height, lens."""
        near = NEAR[0] + (NEAR[1] - NEAR[0]) * data.smooth_step(second / FLIGHT[0])
        near[:3] += self.place[-1]
        _, far = self.last_view()
        view = near + (far - near) * flown(second)
        view[3] = near[3] * (far[3] / near[3]) ** flown(second)
        way = (view[3] - near[3]) / (far[3] - near[3])  # so the first track runs evenly to its place in the field
        view[:3] = near[:3] + (far[:3] - near[:3]) * way
        # On its way the camera looks to the right and up, so that one sees more of the fast side and of the depth
        turn, height = np.radians(view[4:6])
        right = np.array([np.sin(turn), 0, -np.cos(turn)])
        up = np.array([-np.sin(height) * np.cos(turn), np.cos(height), -np.sin(height) * np.sin(turn)])
        width = view[3] * 36 / view[6]  # of what is seen, mm
        view[:3] += np.sin(np.pi * flown(second)) ** 2 * width * (0.17 * right + 0.18 * up)
        return view

    def marks(self):
        """For step 2: speed and pixel column of the left end, the border and the right end of the field, the pixel row
        of its upper edge, and the speeds of the first two cars. Pixels of a picture of 1080 x 1080."""
        scale, _ = self.last_view()
        border = COLUMNS[0] * STEP + (LANDING_END - STEP + RAMP) / 2  # middle of the gap between two columns
        return dict(
            speeds_mm_s=[self.speed[0], BORDER, self.speed[-3]],
            columns_px=[LEFT, LEFT + (border - RAMP) * scale, RIGHT],
            top_px=BOTTOM - DEPTH * scale,
            first_two_mm_s=self.speed[-2:].tolist(),
        )


# ---------------------------------------------------------------- colours


def mixed(tree, share, first, second):
    """A node that goes from the first colour (share 0) to the second (share 1). Colours are numbers or sockets."""
    node = tree.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    sockets = [socket for socket in node.inputs if socket.enabled]
    for value, socket in zip((share, first, second), sockets):
        if isinstance(value, tuple):
            socket.default_value = value
        else:
            tree.links.new(value, socket)
    return next(socket for socket in node.outputs if socket.enabled)


def see_instead(tree, share, other, output):
    """What goes into the output gives way to the other shader, as far as the share says."""
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(share, mix.inputs[0])
    tree.links.new(output.inputs["Surface"].links[0].from_socket, mix.inputs[1])
    tree.links.new(other.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs["Surface"])


def can_change(material, track=False, instead=None):
    """The object colour now steers the look of a track or a car:
    red     1 = its own colours, 0 = grey
    green   1 = not to be seen, 0 = it has come up
    blue    tracks only: 1 = light green
    alpha   ramps only: 1 = the green of the toy, 0 = the colour given as instead"""
    tree = material.node_tree
    values = stage.principled(material).inputs
    this_object, channels = (tree.nodes.new("ShaderNode" + kind) for kind in ("ObjectInfo", "SeparateColor"))
    tree.links.new(this_object.outputs["Color"], channels.inputs[0])
    coloured, missing, got_past = channels.outputs
    light_green = (*stage.linear("#8fe36b"), 1)
    # grey = least + factor * brightness of the colour. Clear plastic stays lighter, so that one still sees the car
    tints = [node.inputs["Color"] for node in tree.nodes if node.type == "BSDF_TRANSPARENT"]
    if tints:
        places = [(values["Base Color"], 0.24, 0.40), (values["Emission Color"], 0, 0.6)]
        places += [(tint, 0.35, 0.75) for tint in tints]
    else:
        places = [(values["Base Color"], *((0.10, 0.29) if track else (0.05, 0.25)))]
    for place, least, factor in places:
        colour = tuple(place.default_value)
        grey = least + factor * (0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2])
        if instead:
            colour = mixed(tree, this_object.outputs["Alpha"], instead, colour)
        result = mixed(tree, coloured, (grey, grey * 0.98, grey * 0.96, 1), colour)
        tree.links.new(mixed(tree, got_past, result, light_green) if track else result, place)
    if track:  # light green shines a little
        shine = tree.nodes.new("ShaderNodeMath")
        shine.operation = "MULTIPLY"
        shine.inputs[1].default_value = 0.16
        values["Emission Color"].default_value = light_green
        tree.links.new(got_past, shine.inputs[0])
        tree.links.new(shine.outputs[0], values["Emission Strength"])
    see_instead(tree, missing, tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes["Material Output"])
    return material


# ---------------------------------------------------------------- shapes


def box(x, y, z):
    """Corner points and triangles of a box; x, y, z are pairs (from, to)."""
    points = np.array([[a, b, c] for a in x for b in y for c in z], float)
    triangles = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
    triangles += [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return points, np.array(triangles)


def add_block(name, points, triangles, material):
    """A block with slightly rounded edges (0.7 mm)."""
    block = stage.add_mesh(name, stage.to_blender(points), triangles, material)
    rounding = block.modifiers.new("rounding", "BEVEL")
    rounding.width = 0.007
    rounding.segments = 2
    rounding.limit_method = "ANGLE"
    rounded = bpy.data.meshes.new_from_object(block.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    block.modifiers.clear()
    block.data = rounded
    return block


def joined(objects):
    """One mesh out of several objects. All cars then share one mesh for the body and one for each wheel."""
    choice = dict(active_object=objects[0], object=objects[0])
    choice.update(selected_objects=objects, selected_editable_objects=objects)
    with bpy.context.temp_override(**choice):
        bpy.ops.object.join()
    mesh = objects[0].data
    bpy.data.objects.remove(objects[0])
    return mesh


def whole_walls(blocks):
    """The blocks as {name: (points, triangles)}. A side wall that comes in pieces (wall_1, wall_2 and so on) becomes
    one shape without the faces between its pieces, otherwise the film would show the joints."""
    shapes = {}
    for name, block in blocks.items():
        points, triangles = np.array(block["points_mm"]), np.array(block["triangles"])
        wall = name.rstrip("0123456789").rstrip("_")
        if wall in shapes:
            before = shapes[wall]
            points, triangles = np.vstack([before[0], points]), np.vstack([before[1], triangles + len(before[0])])
        shapes[wall] = points, triangles
    for name, (points, triangles) in shapes.items():
        points, same = np.unique(points, axis=0, return_inverse=True)
        triangles = same.reshape(-1)[triangles]
        x = points[triangles][:, :, 0]
        between = (np.ptp(x, axis=1) == 0) & (x[:, 0] > points[:, 0].min()) & (x[:, 0] < points[:, 0].max())
        shapes[name] = points, triangles[~between]
    return shapes


def track_mesh(looks):
    """Ramp, landing and posts as one mesh. looks: the look of every plastic of the toy, by the name of its colour."""
    post = stage.plastic("post", (stage.linear("#30343b"), 0, 0.6))
    ramp, landing = (stage.plastic(name, looks[name]) for name in ("green", "blue"))
    blue = tuple(stage.principled(landing).inputs["Base Color"].default_value)
    can_change(ramp, track=True, instead=blue)
    can_change(landing, track=True)
    can_change(post)
    pieces = []
    for name, (points, triangles) in whole_walls(SIMULATION["blocks"]).items():
        points[points[:, 0] == 260, 0] = LANDING_END
        triangles = triangles[:, ::-1]  # mirrored, so the outside must be turned round too
        pieces.append(add_block(name, points * MIRROR, triangles, ramp if name.startswith("ramp") else landing))
    for x, top in ((-110, 262), (150, 230), (380, 230)):
        pieces.append(add_block("post", *box((x, x + 15), (GROUND, top), (-6, 6)), post))
    return joined(pieces)


def car_meshes(model):
    """The body of the car and its wheels, each as one mesh around its own origin, and where the wheels sit."""
    car, wheels = stage.add_car(model, change=can_change)
    places = [wheel.location.copy() for wheel in wheels]
    pieces = {thing: [] for thing in (car, *wheels)}
    for piece in [piece for piece in bpy.data.objects if piece.name.startswith("car_piece")]:
        pieces[piece.parent].append(piece)
        piece.parent = None
        piece.matrix_world = Matrix.Identity(4)
    return joined(pieces[car]), [joined(pieces[wheel]) for wheel in wheels], places


class Field:
    """All tracks and cars."""

    def __init__(self, jumps):
        model = data.clean_model()
        track = track_mesh({piece.colour: piece.look for piece in model})
        body, wheels, wheel_places = car_meshes(model)
        self.jumps = jumps
        self.tracks = [stage.add_object("track", track) for _ in jumps.number]
        self.cars = [stage.add_object("car", body) for _ in jumps.number]
        self.wheels = [[stage.add_object("wheel", wheel, car) for wheel in wheels] for car in self.cars]
        for wheels in self.wheels:
            for wheel, place in zip(wheels, wheel_places):
                wheel.location = place

    def show(self, second):
        """Puts all tracks, cars and wheels where they are at this moment, and colours them."""
        jumps = self.jumps
        tracks, cars, coloured, got_past, own_ramp = jumps.looks(second)
        place = jumps.place - np.outer((1 - tracks) ** 3, [0, 45, 0])  # they come from 45 mm below
        own_time = jumps.own_time(second)
        centre, nose, roof = jumps.poses(own_time)
        # from the centre of mass to the car's origin on the road, half way between the axles (22 mm from each)
        origin = place + centre + (22 - MASS_AHEAD) * nose - MASS_ABOVE * roof
        turn = jumps.wheels(own_time)
        for j, (track, car, wheels) in enumerate(zip(self.tracks, self.cars, self.wheels)):
            for things, come_up in (((track,), tracks[j]), ((car, *wheels), cars[j])):
                for thing in things:
                    thing.hide_render = bool(come_up <= 0)
                    thing.color = coloured[j], 1 - data.smooth_step(come_up), got_past[j], own_ramp[j]
            track.location = stage.to_blender(place[j])
            stage.place_car(car, origin[j], nose[j], roof[j])
            for wheel in wheels:
                wheel.rotation_euler = (0, turn[j], 0)
        self.smear_wheels(own_time)

    def smear_wheels(self, own_time):
        """The wheels of the first two cars are drawn while they turn by 72 degrees, if they roll. Their star has five
        points, so no pattern is left. Drawn sharp they would seem to roll backwards."""
        half = math.radians(36) * data.WHEEL_RADIUS / self.jumps.speed  # real seconds
        for frame, side in ((9.5, -1), (10.5, 1)):
            turn = self.jumps.wheels(own_time + side * half)
            for wheels, angle in zip(self.wheels[-2:], turn[-2:]):
                for wheel in wheels:
                    wheel.rotation_euler = (0, angle, 0)
                    wheel.keyframe_insert("rotation_euler", index=1, frame=frame)


# ---------------------------------------------------------------- light and camera


def light_the_stage():
    """Two lamps, a floor and a dark room. Returns the node that lets the floor fade into the dark, see aim."""
    middle = 5080, 200, 0
    warm = stage.add_light((-1430, 10830, 9780), middle, 94, 271000, (1, 0.95, 0.88))
    cold = stage.add_light((17710, 7860, -7230), middle, 111, 163000, (0.66, 0.8, 1))
    warm.visible_camera = cold.visible_camera = False
    stage.add_floor("#24272c", 0.9, GROUND / 100, 900)
    floor = bpy.data.materials["floor"].node_tree
    fade, away, dark = (floor.nodes.new("ShaderNode" + kind) for kind in ("MapRange", "CameraData", "Emission"))
    fade.interpolation_type = "SMOOTHSTEP"
    dark.inputs["Color"].default_value = (*stage.linear(style.BACKGROUND), 1)
    floor.links.new(away.outputs["View Distance"], fade.inputs["Value"])
    see_instead(floor, fade.outputs["Result"], dark, floor.nodes["Material Output"])
    room = stage.set_background((0.6, 0.7, 1), 0.10).node_tree  # its light stays, but the camera sees a dark room
    ray, dark = (room.nodes.new("ShaderNode" + kind) for kind in ("LightPath", "Background"))
    dark.inputs["Color"].default_value = (*stage.linear(style.BACKGROUND), 1)
    see_instead(room, ray.outputs["Is Camera Ray"], dark, room.nodes["World Output"])
    return fade


def aim(camera, fade, jumps, second):
    """Two key frames for frame 10, because the shutter is open from 9.5 to 10.5. This smears the flight of the camera.
    Drawn sharp, tracks would jump by more than half the way to their neighbour, and that flickers."""
    exposure = np.interp(second, (2.6, 2.7, 2.9, 3.4), (0, 0.5, 0.5, 1.6)) / RATE  # the first scene stays sharp
    for frame, moment in ((9.5, second - exposure / 2), (10.5, second + exposure / 2)):
        x, y, z, distance, turn, height, lens = jumps.view(moment)
        camera.location = stage.to_blender(stage.from_angles((x, y, z), distance, turn, height))
        camera.rotation_euler = math.radians(90 - height), 0, math.radians(90 - turn)
        camera.data.lens = lens
        for thing, name in ((camera, "location"), (camera, "rotation_euler"), (camera.data, "lens")):
            thing.keyframe_insert(name, frame=frame)
    # at first only the far floor is dark, in the last picture all of it
    for name, near, far in (("From Min", 1.3, 0.45), ("From Max", 7.0, 0.95)):
        fade.inputs[name].default_value = (near + (far - near) * flown(second)) * jumps.view(second)[3] / 100


def main():
    parser = stage.options(__doc__.split("\n")[0], "thousand_jumps", width=1080, samples=24)
    chosen = stage.read_options(parser)
    jumps = Jumps()
    (chosen.out / "field.json").write_text(json.dumps(jumps.marks()))
    scene = stage.start(chosen.width, chosen.samples, noise=0.05, bounces=4)
    scene.render.resolution_y = chosen.width
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 1
    scene.cycles.transparent_max_bounces = 24  # a ray passes the clear shells of several cars
    field = Field(jumps)
    fade = light_the_stage()
    camera = stage.add_camera()
    camera.rotation_mode = "XYZ"
    camera.data.clip_end = 3000

    for picture in data.picture_numbers(chosen.pictures, COUNT):
        field.show(picture / RATE)
        aim(camera, fade, jumps, picture / RATE)
        scene.frame_set(10)
        stage.render(chosen.out / f"{picture:04d}.png")


if __name__ == "__main__":
    main()
