"""The way of the car and of the camera in the film "one lap on the box art". NumPy only.

Not a script of its own, fpv_lap.py imports it.

The film has three parts:
    print    the camera stands where the picture on the box was taken from and pushes in slowly
    swoop    it dives to the launcher and comes in behind the car
    lap      it follows the car once around the track, up to the bend before the launcher

The car drives on the measured line (typical run on track B). Its speed is made up: it is an animation.
All places are millimetres in the frame of the clean 3D model, y points up. Time is counted in pictures.
"""

import json
from types import SimpleNamespace

import numpy as np

STEPS = 8  # steps per picture in which the flight is calculated; motion blur needs the places between the pictures

PUSH_ENDS = 12  # up to this picture the print dissolves and the camera only pushes in
LAUNCH = 35  # picture in which the car is in the middle of the launcher
START_WAY = -205  # where the car is in picture 0: at the place of the blue car on the print, 205 mm before the launch
EXTRA = 10  # pictures after the lap, for the cut
# The toy is not drawn true to scale on the box. In these pictures it glides from the drawn shape into its true shape.
UNBEND = (4, 25)

# Time that the lap costs: every mm of road and every degree of turn cost a bit, so tight bends get more pictures
MM_PER_PICTURE = 56.0
DEGREES_PER_PICTURE = 15.0
# The loop, and how far the camera slides sideways there
LOOP, LOOP_DRIFT = (620, 1420), -24.0  # mm of way; mm to the right
# The four jumps, from the edge to the landing in mm of way, and how many extra pictures each of them gets
JUMPS = [(387, 560, 3.0), (1417, 1600, 3.0), (2387, 2520, 4.5), (3244, 3380, 3.5)]

# From the last bend to the ramp the measured line lies a little above the road of the model, so the car would hover:
# (way, height of the line above the road), both in mm. The car is put down by that much.
ABOVE_ROAD = [
    (-175, 0.0),
    (-140, 1.2),
    (-110, 2.0),
    (-85, 3.2),
    (-60, 3.9),
    (-35, 4.3),
    (50, 4.3),
    (80, 3.3),
    (120, 3.0),
    (185, 3.5),
    (214, 2.4),
    (246, 1.5),
    (279, 0.4),
    (312, 0.0),
]
HALF_AXLES = 22  # mm from the middle of the car to each axle

# Numbers of the two views, in mm: how far behind the middle of the car, how high above the road, where it looks at
VIEWS = {
    "chase": SimpleNamespace(back=80, height=37, ahead=60, look_height=20, lean=1.4, angle=104),
    "hood": SimpleNamespace(back=4, height=28, ahead=95, look_height=15, lean=0.9, angle=106),
}
# Where the car may lie in the chase view, in degrees from the middle of the picture: (middle, how far to each side)
CAR_ACROSS = (0, 13)
CAR_BELOW = (-9.5, 3.0)


# ---------------------------------------------------------------- small helpers


def unit(v):
    """Vectors of length 1."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def share_of_print_shape(picture):
    """1 = the toy has the shape in which it is drawn on the box, 0 = its true shape."""
    return 1 - soft_step((picture - UNBEND[0]) / (UNBEND[1] - UNBEND[0]))


def soft_step(x):
    """0 below 0, 1 above 1; speed and acceleration are zero at both ends."""
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x * x)


def smooth(rows, sigma):
    """Moving average with a bell curve; sigma in rows. The ends are continued as a straight line."""
    rows = np.asarray(rows, float)
    flat = rows.reshape(len(rows), -1)
    reach = int(4 * sigma) + 1
    offsets = np.arange(-reach, reach + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    before = 2 * flat[0] - flat[reach:0:-1]
    after = 2 * flat[-1] - flat[-2 : -reach - 2 : -1]
    long = np.concatenate([before, flat, after])
    return np.stack([np.convolve(column, weights, "valid") for column in long.T], 1).reshape(rows.shape)


def turn_about(vectors, axes, angles):
    """Turns every vector about its unit axis by its angle (radians)."""
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    along = (vectors * axes).sum(1, keepdims=True)
    return vectors * c + np.cross(axes, vectors) * s + axes * along * (1 - c)


def frames(forward, up):
    """Rows (right, up, backward) of a camera that looks along forward: a rotation matrix for every row."""
    back = -unit(forward)
    right = unit(np.cross(up, back))
    return np.stack([right, np.cross(back, right), back], 1)


def blend_frames(first, second, share):
    """The shortest turn from one rotation to another; share 0 = first, 1 = second."""
    between = np.einsum("nji,njk->nik", first, second)  # second = first @ between, both as rows
    cosine = np.clip((np.trace(between, axis1=1, axis2=2) - 1) / 2, -1, 1)
    angle = np.arccos(cosine)
    axis = np.stack(
        [between[:, 2, 1] - between[:, 1, 2], between[:, 0, 2] - between[:, 2, 0], between[:, 1, 0] - between[:, 0, 1]],
        1,
    )
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    # rows of first, turned about the axis (given in the frame of the model) by a part of the angle
    return np.stack([turn_about(first[:, i], axis, -angle * share) for i in range(3)], 1)


# ---------------------------------------------------------------- the road


class Road:
    """The measured lap as a closed line, one row per mm: from 900 mm before the launch to 900 mm after the lap."""

    MARGIN = 900

    def __init__(self, run):
        self.length = float(run.way[-1])
        way = np.arange(0, self.length, 1.0)
        position, forward, up = (
            np.stack([np.interp(way, run.way, column) for column in part.T], 1)
            for part in (run.position, run.forward, run.up)
        )
        # the end of the lap lies a few mm beside its beginning: shift the last 200 mm a little, so that both meet
        gap = run.position[0] - run.position[-1]
        position = position + soft_step((way - self.length + 200) / 200)[:, None] * gap
        rows = np.arange(-self.MARGIN, int(self.length) + self.MARGIN)
        around = np.mod(rows, len(way))
        self.way = rows * self.length / len(way)
        self.position, self.forward, self.up = position[around], unit(smooth(forward[around], 4)), unit(up[around])
        # calm copies for the camera
        self.calm_position = smooth(self.position, 14)
        self.calm_up = unit(smooth(self.up, 30))
        self.heading = unit(smooth(np.gradient(self.calm_position, axis=0), 22))
        turn = np.arccos(np.clip((self.heading[1:] * self.heading[:-1]).sum(1), -1, 1))
        self.turn = np.degrees(np.append(turn, 0))  # degrees per mm

    def at(self, name, way):
        values = getattr(self, name)
        if values.ndim == 1:
            return np.interp(way, self.way, values)
        return np.stack([np.interp(way, self.way, v) for v in values.T], 1)


# ---------------------------------------------------------------- time


def way_of_car(road):
    """Way of the car for every step. Returns (picture, way): slow while the print comes alive, then the launch."""
    cost = 1 / MM_PER_PICTURE + road.turn / DEGREES_PER_PICTURE
    for begin, end, extra in JUMPS:
        cost = cost + extra / (end - begin) * ((road.way > begin) & (road.way < end))
    fast = 1 / smooth(cost, 45)
    slow = np.interp(road.way, [START_WAY - 200, START_WAY, -110, -35, 20], [2.4, 2.9, 7.0, 11.0, 13.0])
    kick = soft_step((road.way + 15) / 150)  # the launcher throws the car
    for _ in range(4):  # until the car needs exactly the wanted number of pictures from its first place to the launcher
        speed = np.where(road.way < 700, slow * (1 - kick) + fast * kick, fast)
        speed = smooth(speed, 10)
        picture = np.concatenate([[0], np.cumsum(2 / (speed[1:] + speed[:-1]) * np.diff(road.way))])
        slow = slow * (np.interp(0, road.way, picture) - np.interp(START_WAY, road.way, picture)) / LAUNCH
    picture += LAUNCH - np.interp(0, road.way, picture)
    last = int(np.ceil(np.interp(road.length - 190, road.way, picture))) + EXTRA
    pictures = np.arange(-4 * STEPS, (last + 4) * STEPS + 1) / STEPS
    return pictures, np.interp(pictures, picture, road.way), last + 1


# ---------------------------------------------------------------- the camera


def way_behind(road, way, distance, height):
    """How far back on the road the camera has to be, so that it keeps this distance to the car in bends, too."""
    car = road.at("calm_position", way) + road.at("calm_up", way) * 10
    steps = np.arange(20, 220, 4.0)
    far = [
        np.linalg.norm(road.at("calm_position", way - b) + road.at("calm_up", way - b) * height - car, axis=1)
        for b in steps
    ]
    far = np.maximum.accumulate(np.array(far), axis=0)
    return np.array([np.interp(wanted, column, steps) for wanted, column in zip(distance, far.T)])


def drift(road, way, view):
    """In the loop the drone slides a little to the side, so that more than the road is seen."""
    if view != "chase":
        return 0.0
    share = soft_step((way - LOOP[0]) / 230) * (1 - soft_step((way - LOOP[1] + 230) / 230))
    right = np.cross(road.at("heading", way), road.at("calm_up", way))
    return right * (LOOP_DRIFT * share)[:, None]


def follow(road, pictures, way, view):
    """The camera that follows the car: place, rows (right, up, backward) and opening angle for every step."""
    v = VIEWS[view]
    if view == "chase":
        # the launcher throws the car forward, the camera needs a moment to catch up
        catch_up = 34 * soft_step((pictures - LAUNCH) / 6) * (1 - soft_step((pictures - LAUNCH - 8) / 22))
        back = way_behind(road, way, np.hypot(v.back + catch_up, v.height - 10), v.height)
    else:
        back = np.full(len(way), float(v.back))
    eye = road.at("calm_position", way - back) + road.at("calm_up", way - back) * v.height
    eye += drift(road, way, view)
    goal = road.at("calm_position", way + v.ahead) + road.at("calm_up", way + v.ahead) * v.look_height
    forward = unit(goal - eye)
    up = road.at("calm_up", way - back * 0.4)
    if view == "chase":
        car = road.at("calm_position", way) + road.at("calm_up", way) * 10
        forward = keep_in_view(forward, up, unit(car - eye))
    eye = smooth(eye, 0.9 * STEPS)
    forward = unit(smooth(forward, 1.6 * STEPS))
    up = unit(smooth(up, 2.4 * STEPS))
    kick = 6 * soft_step((pictures - LAUNCH) / 5) * (1 - soft_step((pictures - LAUNCH - 10) / 25))
    return eye, frames(forward, up), v.angle + kick


def keep_in_view(forward, up, to_car):
    """Turns the camera so far that the car stays inside a window of the picture. Soft limits, so nothing jerks."""

    def soft_limit(value, middle, reach):
        return middle + reach * np.tanh((value - middle) / reach)

    rows = frames(forward, up)
    x, y, z = (np.einsum("nj,nj->n", to_car, axis) for axis in (rows[:, 0], rows[:, 1], -rows[:, 2]))
    across, below = np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(y, np.hypot(x, z)))
    turn = across - soft_limit(across, *CAR_ACROSS)
    nod = below - soft_limit(below, *CAR_BELOW)
    forward = turn_about(forward, rows[:, 1], -np.radians(turn))
    right = turn_about(rows[:, 0], rows[:, 1], -np.radians(turn))
    return turn_about(forward, right, np.radians(nod))


def lean(rows, share, amount):
    """Rolls the camera into every bend, like a small aircraft. share: 0 = not at all, 1 = fully."""
    forward, up = -rows[:, 2], rows[:, 1]
    rate = np.gradient(forward, 1 / STEPS, axis=0)
    sideways = np.degrees((np.cross(forward, up) * rate).sum(1))  # degrees per picture to the right
    roll = np.radians(np.clip(smooth(sideways, 3.5 * STEPS) * amount, -20, 20)) * share
    return frames(forward, turn_about(up, forward, roll))


def read_start(path=None):
    """The camera of the print from camera.json: place in mm, rows right / up / forward, focal length in widths of the
    front. Without a file: an estimate by eye.

    If the axis of the lens does not meet the middle of the print, the lens is shifted. shift: how far, in widths of
    the picture, to the right and up. The front of the box is a little taller than 16:9, so the picture shows the
    front with a narrow margin. screen: its corners in the picture, 0 to 1 from the upper left."""
    if path is None:
        eye = np.array([830.0, 430.0, 100.0])
        rows = frames(np.array([[-0.971, -0.238, 0.0]]), np.array([[-0.231, 0.944, 0.234]]))[0]
        return SimpleNamespace(eye=eye, rows=rows, angle=63.0, shift=np.zeros(2), screen=None)
    with open(path, encoding="utf8") as file:
        camera = json.load(file)
    right, up, forward = np.array(camera["rotation_rows_right_up_forward"], float)
    middle = np.array([0.5, 0.5 / camera["front_width_by_height"]])
    centre = np.array(camera.get("picture_centre_in_front_widths", middle), float)
    wide = 1.01 * 16 / 9 / camera["front_width_by_height"]  # width of the picture in widths of the front
    x, y = 0.5 / wide, 0.5 / 1.01
    return SimpleNamespace(
        eye=np.array(camera["position_mm"], float),
        rows=frames(forward[None], up[None])[0],
        angle=float(np.degrees(2 * np.arctan(0.5 * wide / camera["focal_length_in_front_widths"]))),
        shift=(middle - centre) * [1, -1] / wide,
        screen=[[0.5 - x, 0.5 - y], [0.5 + x, 0.5 - y], [0.5 + x, 0.5 + y], [0.5 - x, 0.5 + y]],
    )


def put_down(road, way, pose):
    """Sets both axles of the car on the road where the measured line lies above it. The camera does not notice."""
    places, heights = np.array(ABOVE_ROAD).T
    front, rear = (
        np.interp(np.mod(way + side + 400, road.length) - 400, places, heights) for side in (HALF_AXLES, -HALF_AXLES)
    )
    up = pose["up"]
    pose["position"] = pose["position"] - up * ((front + rear) / 2)[:, None]
    pose["forward"] = unit(pose["forward"] - up * ((front - rear) / (2 * HALF_AXLES))[:, None])


def flight(run, view="chase", start=None):
    """The whole film. Arrays with one row per step: picture, way, eye, rows (right, up, backward), angle, car pose."""
    road = Road(run)
    pictures, way, count = way_of_car(road)
    eye, rows, angle = follow(road, pictures, way, view)
    shift = np.zeros((len(pictures), 2))
    if start is not None:
        ahead = -start.rows[2]
        push = 45 * np.clip(pictures / PUSH_ENDS, 0, None) ** 2 / (1 + 0.15 * np.clip(pictures / PUSH_ENDS, 0, None))
        first = start.eye + ahead * push[:, None]
        begin, end = PUSH_ENDS - 6, LAUNCH + (6 if view == "chase" else -5)
        across = soft_step((pictures - begin) / (end - begin))[:, None]
        down = soft_step((pictures - begin) / (end - 4 - begin))[:, None]
        share = np.concatenate([across, down, across], 1)  # sinks faster than it comes closer
        eye = first * (1 - share) + eye * share
        turn = soft_step((pictures - begin - 1) / (end - begin - 2))
        rows = blend_frames(np.repeat(start.rows[None], len(pictures), 0), rows, turn)
        wide = soft_step((pictures - begin) / (end - 2 - begin))
        tangent = np.tan(np.radians(start.angle / 2)) * (1 - wide) + np.tan(np.radians(angle / 2)) * wide
        angle = np.degrees(2 * np.arctan(tangent))
        shift = start.shift * (1 - turn[:, None])
    rows = lean(rows, soft_step((pictures - PUSH_ENDS) / 16) if start is not None else 1.0, VIEWS[view].lean)
    pose = {name: road.at(name, way) for name in ("position", "forward", "up")}
    put_down(road, way, pose)
    return SimpleNamespace(
        picture=pictures,
        way=way,
        eye=eye,
        rows=rows,
        angle=angle,
        shift=shift,
        count=count,
        road=road,
        car=SimpleNamespace(**pose),
    )


def per_picture(film):
    """Only the rows that lie exactly on a picture, for path.npz and for the checks."""
    first = 4 * STEPS
    pick = np.arange(first, first + film.count * STEPS, STEPS)
    return dict(
        picture=film.picture[pick].round().astype(int),
        eye=film.eye[pick],
        right=film.rows[pick, 0],
        up=film.rows[pick, 1],
        forward=-film.rows[pick, 2],
        angle=film.angle[pick],
        shift=film.shift[pick],
        way=film.way[pick],
    )
