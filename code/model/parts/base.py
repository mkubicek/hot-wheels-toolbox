"""The orange road near the table: launch ramp, return road with its banked bend, the lanes beside it, clips and feet.

Numbers from  data/base_road.json    foot lines of the return road, direction of the straight lane
              data/base_launch.json  middle line of the launch ramp
Started by    build.py

Most shapes here were measured one by one in the photos, so there are many small tables. All places are (x, y, z) in mm,
y is the height, the table top is at about 20.5. Outlines seen from above are (x, z).
"""

import math

import numpy as np
import shapes
from shapes import unit

UP = np.array([0, 1.0, 0])
FLOOR, WALL = 2.0, 1.8  # thickness of the road and of its walls
FOOT = 20.65  # height at which the feet end, just above the table


# ---------------------------------------------------------------- lines


def soft_step(x):
    """from 0 to 1 with a soft start and a soft end"""
    x = np.clip(x, 0, 1)
    return x**2 * (3 - 2 * x)


def even_points(line, count):
    """the same line with evenly spaced points"""
    line = np.asarray(line, float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    places = np.linspace(0, length[-1], count)
    return np.c_[[np.interp(places, length, column) for column in line.T]].T


def smooth_curve(points, count):
    """A smooth curve through a few points (Catmull-Rom, centripetal), as evenly spaced points."""
    points = np.asarray(points, float)
    points = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    pieces = []
    for i in range(1, len(points) - 2):
        a, b, c, d = points[i - 1 : i + 3]
        steps = [max(np.linalg.norm(step), 1e-6) ** 0.5 for step in (b - a, c - b, d - c)]
        t0, t1, t2, t3 = np.cumsum([0] + steps)
        t = np.linspace(t1, t2, 14, endpoint=False)[:, None]
        ab = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b
        bc = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        cd = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        abc = (t2 - t) / (t2 - t0) * ab + (t - t0) / (t2 - t0) * bc
        bcd = (t3 - t) / (t3 - t1) * bc + (t - t1) / (t3 - t1) * cd
        pieces.append((t2 - t) / (t2 - t1) * abc + (t - t1) / (t2 - t1) * bcd)
    return even_points(np.vstack(pieces + [points[-2:-1]]), count)


def heights(values):
    """one height or many as vectors that point upwards"""
    return np.outer(np.atleast_1d(values), UP)


def beside(line, aside, distance, height=0.0):
    """a line moved sideways and upwards; distance and height are numbers or one per point"""
    distance = np.asarray(distance, float)
    return line + aside * (distance[:, None] if distance.ndim else distance) + heights(height)


def standing(outline, height):
    """points (x, z) seen from above at a height -> (x, y, z)"""
    outline = np.asarray(outline, float)
    return np.c_[outline[:, 0], np.broadcast_to(height, len(outline)), outline[:, 1]]


def across(left, right):
    """level direction from the left to the right line"""
    return unit((np.asarray(right) - np.asarray(left)) * [1, 0, 1])


def without_slot_edges(stations, *slots):
    """drops cross-sections that would run along the edge of a slot (from, to)"""
    kept = []
    for i, station in enumerate(stations):
        if i in (0, len(stations) - 1) or all(min(abs(station - a), abs(station - b)) > 1.25 for a, b in slots):
            kept.append(station)
    return np.array(kept)


# ---------------------------------------------------------------- solids


def finish(obj, bevel=0.5):
    shapes.finish(obj, bevel)
    obj.data.set_sharp_from_angle(angle=math.radians(62))
    return shapes.even_light(obj, 80)


def skin(name, rings, colour="orange"):
    return shapes.skin("base_" + name, rings, colour)


def upright(name, outline, low, high):
    """block over an outline [(x, z), ...] between two heights, numbers or one per corner"""
    return skin(name, [standing(outline, low), standing(outline, high)])


def block(name, centre, x_axis, y_axis, outline, low, high):
    """block over an outline [(x, y), ...] in the plane centre + x * x_axis + y * y_axis, from low to high across it"""
    x_axis, y_axis = unit(x_axis), unit(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    return skin(name, [[centre + x * x_axis + y * y_axis + z * z_axis for x, y in outline] for z in (low, high)])


def slot(centre, ahead, up, length, width, depth=12):
    """cutter for a slot across the road"""
    ahead, up = unit(ahead), unit(up)
    return shapes.box("cutter", centre, (length, width, depth), "orange", (ahead, np.cross(ahead, up), up))


def cup(name, centre, ahead, up, length, width):
    """closed pocket with a dark bottom below a slot of the same size"""
    ahead, up = unit(ahead), unit(up)
    size, axes = (length + 2.6, width + 2.6, 2.5), (ahead, np.cross(ahead, up), up)
    obj = shapes.box("base_" + name, centre - up * 2.95, size, "orange_shade", axes)
    finish(shapes.cut(obj, slot(centre, ahead, up, length + 0.3, width + 0.3, 6.2)), 0.3)


def wall(name, line, low, high, thickness=WALL):
    """upright strip along a line [(x, z), ...]; it lies to the right of the line, or to the left if negative"""
    line = np.asarray(line, float)
    along = unit(np.gradient(line, axis=0))
    other = line + np.c_[-along[:, 1], along[:, 0]] * thickness
    corners = [standing(line, low), standing(line, high), standing(other, high), standing(other, low)]
    return skin(name, np.stack(corners, 1))


def road_with_walls(name, left, right, left_wall, right_wall, lean=(0.0, 0.0), floor=FLOOR, middle=None):
    """Road between two foot lines with walls of the given heights (0 = no wall).

    lean: how far the walls lean outwards at a height of 16 mm (left, right). floor: thickness. middle: a third line on
    the surface. All sizes are numbers or one per point."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    count = len(left)
    left_wall = np.broadcast_to(left_wall, count).astype(float)
    right_wall = np.broadcast_to(right_wall, count).astype(float)
    floor = np.broadcast_to(floor, count)[:, None]
    side = across(left, right)
    ahead = unit(np.gradient((left + right) / 2, axis=0))
    up = unit(np.cross(unit(right - left), ahead))
    up *= np.sign(up[:, 1:2])
    left_lean, right_lean = side * (lean[0] * left_wall / 16)[:, None], side * (lean[1] * right_wall / 16)[:, None]
    corners = [left] + ([] if middle is None else [middle])
    corners += [
        right,
        right + heights(right_wall) + right_lean,
        right + heights(right_wall) + right_lean + WALL * side,
        right - floor * up + WALL * side,
        left - floor * up - WALL * side,
        left + heights(left_wall) - left_lean - WALL * side,
        left + heights(left_wall) - left_lean,
    ]
    return skin(name, np.stack(corners, 1))


def rounded_rectangle(x0, x1, y0, y1, radii, steps=5):
    """radii: one number, or four for the corners x0y0, x1y0, x1y1, x0y1"""
    outline = []
    corners = ((x0, y0, 180), (x1, y0, 270), (x1, y1, 0), (x0, y1, 90))
    for (x, y, start), radius in zip(corners, np.broadcast_to(radii, 4)):
        if radius <= 0:
            outline.append((x, y))
            continue
        centre = x + (radius if x == x0 else -radius), y + (radius if y == y0 else -radius)
        for k in range(steps + 1):
            angle = math.radians(start + 90 * k / steps)
            outline.append((centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle)))
    return outline


def groove(outline, place, half_width=0.42, depth=0.4):
    """Cutter for a groove along a closed outline [(x, y), ...]. place(x, y, height) puts a point on the road."""
    outline = np.array(outline, float)
    edges = unit(np.roll(outline, -1, 0) - outline)
    normals = np.c_[-edges[:, 1], edges[:, 0]]
    before = np.roll(normals, 1, 0)
    offset = (normals + before) / (1 + (normals * before).sum(1))[:, None] * half_width
    rings = []
    for point, move in zip(outline, offset):
        inner, outer = point - move, point + move
        rings.append([place(*inner, -depth), place(*inner, 3), place(*outer, 3), place(*outer, -depth)])
    return shapes.skin("cutter", rings, "orange", closed_row=True)


# ---------------------------------------------------------------- return road


class ReturnRoad:
    """The road that brings the car back to the motor. A station is a length along it, from the catch end at 91."""

    def __init__(self, data):
        self.stations, self.left, self.right = (np.array(data[name]) for name in ("station", "left", "right"))
        fine = np.arange(91, 760, 0.5)
        self.fine_left, self.fine_right = self.left_at(fine), self.right_at(fine)

    def left_at(self, stations):
        return np.c_[[np.interp(stations, self.stations, column) for column in self.left.T]].T

    def right_at(self, stations):
        return np.c_[[np.interp(stations, self.stations, column) for column in self.right.T]].T

    def right_wall(self, stations):
        """foot of the right wall and the level direction away from the road"""
        right = self.right_at(stations)
        return right, across(self.left_at(stations), right)

    def between(self, first, last):
        return self.stations[(self.stations > first) & (self.stations < last)]

    def frame(self, station):
        """middle of the road, direction ahead, up and right"""
        near = [station - 2, station, station + 2]
        left, right = self.left_at(near), self.right_at(near)
        middle = (left + right) / 2
        ahead = unit(middle[2] - middle[0])
        up = unit(np.cross(unit(right[1] - left[1]), ahead))
        up = up * np.sign(up[1])
        return middle[1], ahead, up, np.cross(ahead, up)

    def height_at(self, points):
        """height of the road surface at points (x, z)"""
        result = []
        for point in np.atleast_2d(points):
            step = (self.fine_right - self.fine_left)[:, [0, 2]]
            offset = np.array(point) - self.fine_left[:, [0, 2]]
            share = np.clip((offset * step).sum(1) / (step * step).sum(1), 0, 1)
            i = int(np.argmin(np.linalg.norm(offset - share[:, None] * step, axis=1)))
            result.append(self.fine_left[i, 1] + share[i] * (self.fine_right[i, 1] - self.fine_left[i, 1]))
        return np.array(result)

    # ---------------------------- the three pieces

    def slot(self, station, length, width=13.6):
        middle, ahead, up, _ = self.frame(station)
        return slot(middle, ahead, up, length, width)

    def recess(self, first, last, half_width=6.6, depth=0.4):
        """shallow step beside a slot, round at its upstream end"""
        middle, ahead, _, right = self.frame((first + last) / 2)
        half = (last - first) / 2
        outline = rounded_rectangle(-half, half, -half_width, half_width, (1.8, 0.1, 0.1, 1.8))
        return block("cutter", middle, ahead, right, outline, -depth, depth)

    def build(self):
        # fmt: off
        # first piece: here the car lands after the blue bend
        s = np.r_[
            91, 92.6, 94.4, 97, 99, 100.8, 102.6, 105, 107.6, 109.6, 112, self.between(113.5, 327.5),
            329.7, 331, 331.7, 332.8]
        s = without_slot_edges(s, (312.6, 314.8), (328.4, 333))
        left, right = self.left_at(s), self.right_at(s)
        left_wall = np.interp(
            s, [91, 92.6, 99, 100.8, 102.6, 105, 200, 250, 294, 305, 319, 329.7, 331, 331.7, 332.8],
            [5.4, 7.9, 15.5, 17.0, 17.6, 17.8, 17.7, 18.1, 18.9, 19.3, 19.9, 20.3, 20.1, 19.6, 17.6])
        right_wall = np.interp(
            s, [91, 107.6, 109.6, 112, 160, 250, 330, 331.7, 332.8],
            [0.4, 9.7, 10.8, 11.3, 11.4, 11.0, 11.4, 11.1, 10.0])
        floor = np.interp(s, [260, 300], [FLOOR, 1.2])
        # fmt: on
        obj = road_with_walls("catch", left, right, left_wall, right_wall, floor=floor, middle=(left + right) / 2)
        shapes.finish(shapes.cut(obj, self.slot(313.7, 2.2), self.slot(330.7, 4.6)), 0.5)
        finish(shapes.cut(obj, self.recess(309.7, 312.7)), 0)

        # fmt: off
        # second piece: the banked bend. Its left wall is missing where the green guard stands, its right side has a bay
        s = np.r_[
            333.2, self.between(335, 542), 543.2, 544.6, 546.2, 548.4, self.between(550, 719.4), 722, 723, 724.2, 724.8]
        s = without_slot_edges(s, (705.6, 708.5), (720.7, 725.7))
        left, right = self.left_at(s), self.right_at(s)
        left_wall = np.interp(
            s, [333, 360, 440, 549, 551, 651, 654, 700, 722, 723, 724.2, 724.8],
            [17.6, 18, 17.4, 15.9, 0, 0, 17, 17.4, 17.5, 17.3, 16.6, 15.6])
        right_wall = np.interp(s, [333, 360, 500, 722, 723.4, 724.8], [11.4, 11.3, 12, 11.4, 11.2, 10.0])
        bay = np.interp(
            s, [543.2, 544.6, 546.2, 548.4, 551, 555, 559, 563, 567, 571, 574],
            [0, 2.6, 4.2, 4.8, 4.9, 4.6, 3.8, 2.7, 1.6, 0.6, 0])
        floor = np.interp(s, [333, 380], [1.2, 1.8])
        # fmt: on
        outer = right + across(left, right) * bay[:, None]
        obj = road_with_walls("bend", left, outer, left_wall, right_wall, floor=floor, middle=(left + right) / 2)
        inside, inside_width = np.array([545.6, 547.4, 550, 553, 556.4]), np.array([3.0, 4.1, 4.5, 4.45, 4.1])
        outside, outside_width = np.array([544.6, 547.4, 550, 553, 557.6]), np.array([3.4, 5.6, 6.0, 6.0, 5.4])
        opening = self.bay_block("cutter", inside, 1.2, inside_width, -9, 4)
        shapes.finish(shapes.cut(obj, opening, self.slot(707.1, 2.9), self.slot(723.2, 5)), 0.5)
        finish(shapes.cut(obj, self.recess(702.9, 705.7)), 0)
        bay_floor = self.bay_block("bay_floor", outside, 2.6, outside_width, -6.6, -1.6)
        finish(shapes.cut(bay_floor, self.bay_block("cutter", inside, 1.2, inside_width, -5.3, 4)), 0.3)

        # third piece, up to the motor
        s = np.r_[725.2, self.between(727, 950)]
        left_wall = np.interp(s, [725, 800, 826, 834, 836], [17.05, 16.6, 16, 9.3, 0])
        right_wall = np.interp(s, [725, 940, 968], [11.4, 12, 15])
        finish(road_with_walls("bend_out", self.left_at(s), self.right_at(s), left_wall, right_wall))

        self.build_joint_a()
        self.build_joint_b()
        self.build_feet()

    def bay_block(self, name, stations, inwards, outwards, low, high):
        """block along the foot of the right wall, for the small bay on the inside of the bend"""
        foot, aside = self.right_wall(stations)
        low, high = np.full(5, low), np.full(5, high)
        corners = [
            beside(foot, aside, -inwards, high),
            beside(foot, aside, outwards, high),
            beside(foot, aside, outwards, low),
            beside(foot, aside, -inwards, low),
        ]
        return skin(name, np.stack(corners, 1))

    # ---------------------------- joints: flaps round the end of the piece before, hollow boxes under the slots

    def left_flap(self, name, stations, height, sag, below):
        """the left wall of the next piece reaches round the last piece as an open flap"""
        foot = self.left_at(stations)
        aside = -across(foot, self.right_at(stations))
        count = len(stations)
        inner = np.r_[np.full(count - 3, 3.3), np.full(3, WALL - 0.5)]
        outer = np.r_[np.full(count - 1, 4.4), 2.1]
        top, low = height + np.array(sag, float), np.full(count, -below)
        corners = [beside(foot, aside, distance, top) for distance in (inner, outer)]
        corners += [beside(foot, aside, distance, low) for distance in (outer, inner)]
        finish(skin(name, np.stack(corners, 1)), 0.4)

    def joint_box(self, station):
        """makes boxes across the road from a side view given as (ahead, up) in mm from the middle of the road there"""
        middle, ahead, up, right = self.frame(station)

        def box(name, side_view, half_width):
            return skin(
                name,
                [
                    [middle + ahead * x + right * side + up * y for x, y in side_view]
                    for side in (-half_width, half_width)
                ],
            )

        return box, (middle, ahead, up, right)

    def joint_plate(self, name, station, depth, hole):
        """thin plate under the joint"""
        stations = np.linspace(station - 5, station + 2.2, 5)
        left, right = self.left_at(stations), self.right_at(stations)
        aside = across(left, right)
        top, low = np.full(5, -depth), np.full(5, -2.9)
        corners = [
            beside(left, aside, -3.6, top),
            beside(right, aside, 1.4, top),
            beside(right, aside, 1.4, low),
            beside(left, aside, -3.6, low),
        ]
        finish(shapes.cut(skin(name, np.stack(corners, 1)), hole), 0.25)

    def build_joint_a(self):
        station = 332.8
        # fmt: off
        self.left_flap(
            "flap_al", [319, 319.6, 321, 323, 326.5, 330, 333.4, 333.5, 335.4, 336.6], 17.45,
            [-3.2, -1.3, -0.15, 0, 0, 0, 0, 0, 0, 0], 2.6)
        box, (middle, ahead, up, right) = self.joint_box(station - 12.3)
        self.joint_plate("under_a", station, 1.2, box("cutter", [(-12, 4), (13.1, 4), (13.1, -14), (-12, -14)], 7.6))
        hanger = box(
            "hanger_a",
            [(-19.4, -4.1), (-11.6, -4.1), (-11.6, -0.9), (14.4, -0.9), (9.3, -13.0), (-9.3, -13.0), (-10.9, -5.7),
             (-19.2, -5.7)],
            8.1)
        # fmt: on
        hollow = box("cutter", [(-10.4, 0), (12.9, 0), (8.2, -11.4), (-8.2, -11.4)], 6.8)
        window_at = middle - right * 8.1 - ahead * 1.6 - up * 8.6
        window = shapes.box("cutter", window_at, (2.4, 1.6, 6), "orange", (ahead, right, up))
        finish(shapes.cut(hanger, hollow, window), 0.45)

    def build_joint_b(self):
        station = 724.8
        # fmt: off
        self.left_flap(
            "flap_bl", [718.8, 719.2, 720.2, 721.6, 723.4, 725.3, 725.4, 726.4, 727.2], 16.9,
            [-2.6, -1.1, -0.15, 0, 0, 0, 0, 0, 0], 3.9)
        # fmt: on
        foot, aside = self.right_wall(np.array([station + x for x in (-7.9, -7.3, -6, -3, 0, 2.1)]))
        top, low = 12.2 + np.array([-1.6, -0.5, 0, 0, 0, 0]), np.full(6, -3.2)
        inner, outer = WALL - 0.4, WALL + 1.5
        corners = [beside(foot, aside, *place) for place in ((inner, top), (outer, top), (outer, low), (inner, low))]
        finish(skin("flap_br", np.stack(corners, 1)), 0.45)

        # fmt: off
        box, (middle, ahead, up, right) = self.joint_box(station - 10.3)
        self.joint_plate("under_b", station, 1.6, box("cutter", [(-12, 4), (14.0, 4), (14.0, -14), (-12, -14)], 7.6))
        hanger = box(
            "hanger_b",
            [(-13.4, -1.4), (15.8, -1.4), (11.1, -13.0), (-4.5, -13.0), (-7.6, -4.6), (-9.4, -4.2), (-10.4, -2.9),
             (-13.0, -2.9)],
            8.1)
        # fmt: on
        window_at = middle - right * 8.1 - ahead * -0.6 - up * 8.6
        shapes.cut(
            hanger,
            box("cutter", [(-6.4, 0), (14.3, 0), (10.0, -11.5), (-3.4, -11.5)], 6.8),
            box("cutter", [(-9.4, 0), (-8.0, 0), (-8.0, -3.5), (-9.4, -3.5)], 6.8),
            box("cutter", [(-9, 0), (-5.5, 0), (-5.5, -7), (-9, -7)], 6.8),
            shapes.box("cutter", window_at, (2.4, 1.6, 6), "orange", (ahead, right, up)),
        )
        finish(hanger, 0.45)

        # two crossed fins below it, down to the table
        top = middle - up * 12.6 + ahead * 2.7

        def fin(name, along, corners):
            aside = np.cross(along, UP)
            rings = [[top + along * x + aside * side + UP * (y - top[1]) for x, y in corners] for side in (-0.8, 0.8)]
            finish(skin(name, rings), 0.4)

        high = top[1] + 1
        fin("peg_b", unit(ahead * [1, 0, 1]), [(-3.4, high), (4.2, high), (1.0, FOOT), (-1.2, FOOT)])
        fin("peg_c", unit(right * [1, 0, 1]), [(-4, high), (4, high), (2.4, FOOT + 2.6), (-2.4, FOOT + 2.6)])

    # ---------------------------- feet

    def build_feet(self):
        stations = np.linspace(397, 419, 6)
        left, right = self.left_at(stations), self.right_at(stations)
        aside = across(left, right)
        finish(wall("foot_l", (left - aside * 1.6)[:, [0, 2]], FOOT, left[:, 1] - 1.6, 2.2), 0.6)
        finish(wall("foot_r", (right + aside * 1.6)[:, [0, 2]], FOOT, right[:, 1] - 1.6, -2.2), 0.6)
        share = np.linspace(0, 1, 5)[:, None]
        web = left[0] - aside[0] * 1.2 + share * (right[0] - left[0] + aside[0] * 2.4)
        finish(wall("foot_web", web[:, [0, 2]], FOOT, web[:, 1] - 1.9, -2.2), 0.6)
        finish(wall("foot_l2", [(307.6, 148.9), (310.6, 153.2), (313.4, 158.6)], FOOT, 56, 2.2), 0.6)
        finish(wall("foot_l3", [(312.7, 158.2), (308.2, 160.9), (303.6, 163.6)], FOOT, 54.4, 2.0), 0.5)
        right, aside = self.right_wall(np.linspace(546, 562, 5))
        line = (right - aside * 6.0)[:, [0, 2]]
        finish(wall("foot_r2", line, FOOT, self.height_at(line) - 1.6, -2.2), 0.6)
        # fmt: off
        line = np.array([
            [-40.4, -132.8], [-41.4, -131.2], [-43.6, -127.7], [-50.0, -117.7], [-58.0, -105.2],
            [-66.5, -91.9], [-70.8, -85.2], [-72.8, -77.4], [-74.6, -69.2]])
        # fmt: on
        low = np.array([121.4, 118.8, 116.8, 114.0, 110.8, 108.3, 107.6, 107.6, 107.7])
        finish(wall("fin", line, low, np.r_[self.height_at(line[:7]) - 1.45, 115.4, 116.0], 1.9), 0.45)


# ---------------------------------------------------------------- straight lane


class StraightLane:
    """The straight lane that leads into the motor. along: outwards, across: from its west edge, both in mm."""

    def __init__(self, data):
        self.corner, self.width = np.array(data["lane_corner"]), data["lane_width"]
        self.along_2d, self.across_2d = np.array(data["lane_along"]), np.array(data["lane_across"])
        self.along = np.array([self.along_2d[0], 0, self.along_2d[1]])
        self.across = np.array([self.across_2d[0], 0, self.across_2d[1]])

    @staticmethod
    def floor_height(along):
        return 30.6 + 4.2 * soft_step((np.asarray(along, float) + 200) / 190)

    def place(self, along, across, above=0.0, height=None):
        """point near the lane, so much above its floor, or at a fixed height"""
        numbers = (np.asarray(value, float) for value in (along, across, above))
        along, across, above = np.broadcast_arrays(*numbers)
        flat = self.corner + along[..., None] * self.along_2d + across[..., None] * self.across_2d
        y = self.floor_height(along) + above if height is None else np.broadcast_to(height, along.shape)
        return np.stack([flat[..., 0], y, flat[..., 1]], -1)

    def seen_from_above(self, along, across):
        return self.place(along, across, height=0.0)[..., [0, 2]]

    def build(self, road):
        """road: the return road, which ends in this lane"""
        # fmt: off
        a = np.r_[
            -216.6, -213, -205.5, -193, -189, -185, -181, -177, -173, -169.5, -166.1, -165.9,
            np.linspace(-161, 58, 44), 61]
        west_wall = np.interp(
            a, [-216.6, -213, -190, -167, -165.9, -46, -44, 57, 61], [11, 14.6, 13.4, 12.2, 0, 0, 9.3, 9.3, 7.5])
        east_wall = np.interp(a, [-13, -7, 57, 61], [0, 9, 9, 7.6])
        # fmt: on
        end = road.right[road.stations > 930][::-1]  # the return road joins from the east
        end_flat = end[:, [0, 2]] - self.corner
        end_along, end_across = end_flat @ self.along_2d, end_flat @ self.across_2d
        joined = a < -166
        width = np.where(joined, np.interp(a, [-215, *end_along], [32.8, *end_across]), self.width)
        east = self.place(a, width)
        east_height = np.interp(a, [-200, *end_along], [30.6, *np.maximum(end[:, 1], 30.6)])
        east[:, 1] = np.where(joined, east_height, east[:, 1])
        middle = self.place(a, np.minimum(self.width - 0.3, width - 1.5))
        obj = road_with_walls("strip", east, self.place(a, 0), west_wall, east_wall, middle=middle)

        def arrow(tip, middle, outline):
            return groove(outline, lambda x, y, height: self.place(tip + x, middle + y, height))

        large = [(0, 0), (6.4, 8.5), (11.4, 7.8), (5.3, 0), (11.4, -7.8), (6.4, -8.5)]
        small = [(0, 0), (5.4, 7), (8.2, 7), (3, 0), (8.2, -7), (5.4, -7)]
        cutters = [arrow(-194.3, 14.8, large), arrow(-174.8, 14.8, large), arrow(51.6, 17.4, small)]
        cup("strip_cup", self.place(-199.3, 14.8), self.along, UP, 4.8, 19.5)
        cutters.append(slot(self.place(-199.3, 14.8), self.along, UP, 4.8, 19.5))
        cutters.append(slot(self.place(-216.6, 14.2), self.along, UP, 3.6, 20))
        finish(shapes.cut(obj, *cutters))
        self.build_tongue()

    def build_tongue(self):
        """lower plate at the free end, with a flower-shaped hole, and the flared tips of the walls"""
        # fmt: off
        outline = [
            (56, 2.5), (62, 7), (81.5, 7), (83.6, 7.9), (84.5, 10), (84.5, 25), (83.6, 27.1), (81.5, 28), (62, 28),
            (56, 32)]
        # fmt: on
        obj = block("tongue", self.place(0, 0, height=35.0), self.along, self.across, outline, -8, -0.4)
        flower = []
        for angle in np.linspace(0, 2 * np.pi, 42, endpoint=False):
            radius = 4.7 + 1.25 * math.cos(6 * angle)
            flower.append((radius * math.sin(angle), radius * math.cos(angle)))
        hole = block("cutter", self.place(74.6, 17.5, height=35.0), self.along, self.across, flower, -20, 20)
        axes = (self.along, UP, self.across)
        notches = [
            shapes.box("cutter", self.place(84.5, side, height=29.5), (3, 6, 1.2), "orange", axes)
            for side in (11.6, 23.4)
        ]
        finish(shapes.cut(obj, hole, *notches), 0.4)
        a = np.array([56.0, 59, 61, 63.5, 66, 68.5, 70.8, 72.4])
        flare = np.interp(a, [59, 63.5, 68.5, 72.4], [0, 0.5, 1.9, 4])
        rise = np.interp(a, [56, 61, 66, 70.8, 72.4], [7.6, 7.4, 7.2, 6.0, 4.4])
        for name, edge, side in (("w", -0.1, -1), ("e", self.width + 0.1, 1)):
            line = self.place(a, edge + side * flare)[:, [0, 2]]
            floor = self.floor_height(a)
            finish(wall("tip_" + name, line, floor - 4.2, floor + rise, 1.6 * side * -1), 0.5)


def rising_lane(lane):
    """lane that rises on the left of the straight lane, with two see-through arrows"""
    # fmt: off
    west = smooth_curve([
        lane.place(-216.6, -0.9), lane.place(-200, -1.6), lane.place(-184, -2.6), lane.place(-170, -3.7),
        (57.6, 31.9, 258), (61, 33.1, 271.2), (64.3, 34.6, 285.2), (70.2, 38.4, 312.1),
        (75.5, 44.6, 338.9), (81.7, 52.2, 365.1), (88.2, 60.1, 392), (99.0, 71.4, 431)], 90)
    east = smooth_curve([
        lane.place(-216.6, 1.2), lane.place(-200, 1.2), lane.place(-171, 1.2), lane.place(-145, 1.2),
        (84.6, 32, 288.2), (90.4, 33.8, 299), (97, 37.6, 311), (104, 42.2, 324), (110.2, 46.4, 335),
        (119.7, 53.7, 358.1), (126.2, 58.9, 374.7), (133.9, 64.9, 395), (142.8, 72, 419.6)], 400)
    # fmt: on
    # the point of the east edge opposite of every point of the west edge
    share = np.interp(np.linspace(0, 1, 90), [0, 0.4, 1], [0, 0.375, 1])
    opposite = smooth_curve(east, 400)[np.round(share * 399).astype(int)]
    opposite[:, 1] -= np.interp(opposite[:, 2], [290, 300], [0.25, 0])
    west[:, 1] -= np.interp(west[:, 2], [280, 300], [0.25, 0])
    # fmt: off
    west_wall = np.interp(
        west[:, 2], [205, 208, 222, 245, 257, 284, 312, 326, 366, 392, 424, 429, 431],
        [15, 18.2, 18.4, 18.0, 16.2, 13.8, 12.2, 10.8, 9, 9.4, 9.8, 8.8, 6.4])
    east_wall = np.interp(opposite[:, 2], [345, 353, 392, 416, 418.4, 419.6], [0, 7.6, 7.6, 7.4, 6.4, 4.4])
    # fmt: on
    obj = road_with_walls("rise", opposite, west, east_wall, west_wall)
    ahead = unit([0.334, 0.39, 0.943])
    aside = unit(np.cross(ahead, UP))
    arrow = [(0, 0), (7.5, 6), (7.5, 10.4), (0, 4.4), (-7.5, 10.4), (-7.5, 6)]
    centres = (np.array([113.6, 61.2, 391.9]), np.array([117.0, 65.3, 405.8]))
    finish(shapes.cut(obj, *[block("cutter", centre, aside, ahead, arrow, -9, 9) for centre in centres]))

    # slanted plate between its east edge and the straight lane
    z = np.linspace(302, 398, 24)
    upper = np.c_[[np.interp(z, east[:, 2], column) for column in east.T]].T
    lower = lane.place(np.linspace(-107, 4.6, 24), 0.4)
    down = unit(np.cross(lower[-1] - upper[-1], lane.along))
    down = down * np.sign(-down[1]) * 1.8
    corners = [upper + heights(-0.4), lower + heights(-0.4), lower + down + heights(-0.6), upper + down + heights(-1.2)]
    finish(skin("rise_side", np.stack(corners, 1)))


# ---------------------------------------------------------------- lane straight on behind the guard


class DeadEnd:
    """The lane that goes straight on where the return road bends: it twists level and ends in a lying tray.
    A place near its end is (along, sideways) in mm from a point on the lane, and a height."""

    ALONG, ORIGIN = np.array([0.5375, 0, 0.843]), np.array([381.4, 0, 295.6])
    ASIDE = np.array([ALONG[2], 0, -ALONG[0]])
    # fmt: off
    # along, then foot of the west wall (sideways, height) and foot of the east wall (sideways, height)
    END = np.array([
        (-46, -17.2, 46.0, 13.7, 47.9), (-40, -17.5, 44.9, 13.9, 47.2), (-25, -17.6, 42.6, 14.4, 45.1),
        (-10, -17.6, 40.3, 15.1, 42.7), (0, -17.5, 38.5, 15.7, 40.6), (5, -17.4, 37.5, 16.1, 39.3),
        (10, -17.3, 36.5, 16.5, 37.7), (15, -17.2, 35.7, 16.9, 36.3), (20, -17.1, 35.35, 17.1, 35.5),
        (26, -17.1, 35.3, 17.1, 35.3), (33, -17.1, 35.3, 17.1, 35.3), (47, -17.1, 35.3, 17.1, 35.3)])
    # (z, height) of the east edge before that
    EAST_EDGE = np.array([
        (195.4, 54.8), (206.9, 54), (218.9, 52.6), (232.6, 51), (242.5, 49.6),
        (252.3, 48.4), (262, 47), (272.3, 45.8), (282.8, 44.7), (288, 44)])
    # fmt: on

    def __init__(self):
        self.end = smooth_curve(self.END, 500)

    def at_end(self, along, column):
        return np.interp(along, self.end[:, 0], self.end[:, column])

    def place(self, along, sideways, height):
        point = self.ORIGIN + np.multiply.outer(np.asarray(along, float), self.ALONG)
        point = point + np.multiply.outer(np.asarray(sideways, float), self.ASIDE)
        return point + np.multiply.outer(np.asarray(height, float), UP)

    def upright(self, name, outline, low, high):
        """block over an outline [(along, sideways), ...] between two heights"""
        return skin(name, [[self.place(a, b, height) for a, b in outline] for height in (low, high)])

    def east_edge(self, z):
        parabola = np.polyfit(self.EAST_EDGE[:, 0] - 240, self.EAST_EDGE[:, 1], 2)
        return np.c_[332.6 + (z - 195.4) * 0.655, np.polyval(parabola, z - 240), z]

    def build(self):
        # fmt: off
        near = self.east_edge(np.array([188.0, 200, 215, 230, 243]))
        near[:, 1] -= np.interp(near[:, 2], [215, 255], [0, 0.9])
        east = np.vstack([
            [(307.2, 57.6, 151.6), (309.2, 57.4, 154.6), (312.5, 57, 161.0), (316.8, 56.6, 170.8), (321.6, 56, 179.0)],
            near, self.place(-40, 13.9, 47.2)[None]])
        west = np.vstack([
            [(303.4, 57.5, 153.2), (307.6, 56.8, 158.2), (315, 55.4, 172), (319.6, 54.4, 181.5), (325.4, 52.6, 202),
             (328.4, 50.6, 225), (328.9, 49.6, 240), (331.4, 48.9, 249.4), (335.9, 48.4, 253.6)],
            self.place([-50, -40], [-16.9, -17.5], [46.9, 44.9])])
        # fmt: on
        count = 52  # cross-sections before the measured end
        a = np.r_[np.arange(-38, 17, 2.75), 18.6, 21.5, 23.7, 24.5, 26.6, 30, 33, 46]
        east = np.vstack([smooth_curve(east, count), self.place(a, self.at_end(a, 3), self.at_end(a, 4))])
        west = np.vstack([smooth_curve(west, count), self.place(a, self.at_end(a, 1), self.at_end(a, 2))])
        before = np.arange(len(east)) < count
        a = np.r_[np.full(count, -99.0), a]
        # fmt: off
        east_wall = np.where(
            before, np.interp(east[:, 2], [150, 172, 230, 254], [15.4, 14.8, 14.3, 14.2]),
            np.interp(
                a, [-40, -25, -10, 5, 18.6, 23.7, 26.6, 30, 33], [14.2, 14.2, 14.4, 15.5, 16.9, 9.2, 8.6, 4.8, 0]))
        west_wall = np.where(
            before, np.interp(west[:, 2], [250, 253.5, 262, 271], [0, 20, 19.6, 19.3]),
            np.interp(
                a, [-40, -25, -10, 5, 10, 18.6, 24.5, 26.6, 30, 33],
                [19.3, 18.7, 18, 17.4, 17.6, 17, 9.6, 9.2, 4.9, 0]))
        lean = (
            np.interp(a, [-40, -10, 0, 5, 10, 16], [2.3, 2.4, 1.8, 1.5, 1.1, 0.7]),
            np.interp(a, [-25, -10, 5, 18], [1.45, 1.35, 1.0, 0.7]))
        floor = np.where(
            before, np.interp(east[:, 2], [190, 254], [FLOOR, 2.9]),
            np.interp(a, [0, 15, 23.7, 24.5], [2.9, 2.2, 2.2, 10.2]))
        obj = road_with_walls("dead", east, west, east_wall, west_wall, lean, floor)

        tongue = [
            (15.5, -11.1), (12.8, -10.3), (11.0, -8), (9.8, -5.3), (9.5, -3.5), (9.5, 3.5), (9.8, 5.3), (11.0, 8),
            (12.8, 10.1), (15.5, 10.8), (60, 10.8), (60, -11.1)]
        tip = [(32.4, 30), (32.4, 17.6), (43, 1), (32.4, -17.4), (32.4, -30), (60, -30), (60, 30)]
        finish(shapes.cut(obj, self.upright("cutter", tongue, 10, 90), self.upright("cutter", tip, 10, 90)), 0.4)

        # the tray below, with its hollow, a hole and a slot
        outline = [
            (33.5, -12.9), (15.0, -12.9), (11.6, -11.6), (9.6, -9), (8, -5.6), (8, 5.6), (9.6, 9),
            (11.6, 11.4), (15.0, 12.6), (33.5, 12.6), (35.5, 12.6), (42.7, 1), (35.3, -12.9)]
        hollow = [
            (15.6, -10.75), (13, -10), (11.3, -7.8), (10.1, -5.2), (9.85, -3.4), (9.85, 3.4), (10.1, 5.2),
            (11.3, 7.8), (13, 9.8), (15.6, 10.45), (60, 10.45), (60, -10.75)]
        hole = [
            (11.8, -4.3), (11.8, 4.3), (17.4, 6.4), (18.8, 6.2), (20.6, 3.9), (20.6, -3.9), (18.8, -6.2), (17.4, -6.4)]
        hook = [
            (27, 27.5), (27, 30.4), (25, 32.7), (22.6, 33.9), (20.6, 33.9), (19.7, 33), (20.5, 31.9), (22.4, 31.2),
            (23.7, 29.6), (23.7, 27.5)]
        # fmt: on
        top = []  # its rim touches the underside of the road
        for a, b in outline:
            west, east = self.at_end(a, 2), self.at_end(a, 4)
            top.append(min(float(west + (east - west) * (b + 17.1) / 34.2) - 0.8, 60))
        low = [self.place(a, b, 25.3) for a, b in outline]
        obj = skin("dead_tray", [low, [self.place(a, b, height) for (a, b), height in zip(outline, top)]])
        shapes.cut(
            obj,
            self.upright("cutter", hollow, 28.4, 90),
            self.upright("cutter", hole, 10, 40),
            self.upright("cutter", rounded_rectangle(27.4, 33, -6, 6, (1.2, 2.7, 2.7, 1.2)), 10, 40),
        )
        finish(obj, 0.4)
        finish(skin("dead_hook", [[self.place(a, side, height) for a, height in hook] for side in (-3.2, 3.2)]), 0.4)


# ---------------------------------------------------------------- green guard


def guard(road):
    """green guard on the outside of the banked bend, with its post, and the orange housing next to it"""

    def line(points):
        return smooth_curve(np.array([(x, 0, z) for x, z in points]), 60)

    # fmt: off
    inner = line([
        (304.6, 153.4), (308.7, 163.3), (313.7, 173.7), (317.8, 185.8), (320.5, 198.3), (322, 210), (322.3, 220),
        (321.8, 231.7), (320.6, 243.3), (319.0, 257.6)])
    outer = line([
        (307.2, 152.6), (310.6, 159.4), (315.7, 170), (320.3, 180), (324, 190.8), (326.7, 201.7), (328.7, 213.3),
        (329.8, 225), (330.3, 236.7), (330.2, 246.7), (330.2, 256.1)])
    # outer face from the top down: (outwards, below the top), with two raised bands
    face = [
        (0, 0), (0, -2.2), (-1.3, -2.9), (-1.3, -6.2), (0, -6.8), (0, -8.2), (-1.3, -8.9), (-1.3, -12), (0, -12.6),
        (0, -14), (-1.3, -14.7)]
    # fmt: on
    outwards = unit(outer - inner)
    foot = road.left_at(np.linspace(556, 646, 60))
    rings = []
    for i, top in enumerate(np.linspace(72.8, 70.2, 60)):
        height = top - (foot[i, 1] - 3.2)
        edge = outer[i] - outwards[i] * 0.2
        ring = [(inner[i], 0)]
        ring += [(edge + outwards[i] * out, down) for out, down in [*face, (-1.3, -height)]]
        ring += [(foot[i] * [1, 0, 1] + outwards[i] * 0.15, -height)]
        rings.append([point + UP * (top + down) for point, down in ring])
    finish(skin("guard", rings, "green"), 0.5)
    axes = (DeadEnd.ALONG, UP, DeadEnd.ASIDE)
    finish(shapes.box("base_guard_post", (332.4, 50.5, 250.6), (4, 9, 4), "green", axes))
    # fmt: off
    corner = [
        (318.9, 259.9), (324.8, 259.9), (330.6, 257.2), (333.4, 253.4), (335.2, 254.7), (331.9, 259.2), (325.2, 262.2),
        (320.4, 263.0), (319.4, 267.4), (317.9, 267.2)]
    low = [49.6, 48.6, 46.8, 45.4, 45.4, 46.8, 48.6, 49.6, 49.6, 49.6]
    high = [70.2, 70.1, 69.2, 68.2, 68.2, 69.2, 70.1, 70.1, 70.0, 70.0]
    finish(upright("corner", corner, low, high))
    housing = [
        (299.6, 0, 144.4), (302.6, 0, 148.3), (304.4, 0, 148.7), (306.6, 0, 148.2), (308.9, 0, 149.6),
        (310.6, 0, 152.6), (312.2, 0, 155.9)]
    # fmt: on
    housing = smooth_curve(np.array(housing), 22)[:, [0, 2]]
    finish(wall("housing", housing, 54.8, np.linspace(73.7, 72.7, 22), WALL + 0.25))


# ---------------------------------------------------------------- launch ramp


class LaunchRamp:
    """Ramp from the motor into the loop: a flat floor that turns into a gutter, with an ear on each side.
    A place on it is (station, sideways, height), all in mm."""

    def __init__(self, data):
        self.stations, self.middle, self.up = (np.array(data[name]) for name in ("station", "road", "up"))
        self.ahead = unit(np.gradient(self.middle, axis=0))
        self.right = np.cross(self.ahead, self.up)

    def at(self, table, station):
        return np.array([np.interp(station, self.stations, column) for column in table.T])

    def place(self, station, sideways, height):
        point = self.at(self.middle, station)
        return point + sideways * self.at(self.right, station) + height * self.at(self.up, station)

    def outline(self, station):
        """cross-section (sideways, height): surface from the right to the left rim, then the underside back"""

        def table(places, values):
            return float(np.interp(station, places, values))

        # fmt: off
        rim = table(
            [0, 10, 25, 45, 70, 90, 113, 134, 154, 180, 210, 227, 248, 268, 285, 293.2, 296.2],
            [11.4, 9.6, 8.3, 7.1, 6.7, 7, 8, 9, 10.6, 11.8, 12.8, 13.3, 15, 15.2, 14.6, 11.6, 8.2])
        gutter = 2.85 * float(soft_step((station - 118) / 75))  # how far the floor is hollowed out
        foot = max(gutter, table([118, 134, 155, 176, 190, 206, 240, 297], [0, 1.0, 2.3, 2.8, 3.6, 4.4, 5.2, 6]))
        half_width = table([0, 100, 206, 290], [15.7, 14.6, 14.4, 14.6])
        low_edge = table([0, 126, 146, 176, 206, 226, 296], [-9, -8, -7, -5, -3.6, -2.8, -0.4])
        top = [
            (18.5, rim), (16.8, rim), (half_width, foot), (10.4, gutter), (7.2, gutter * 0.48), (3.6, gutter * 0.12),
            (0, 0)]
        below = [
            (0, -2.1), (3.6, gutter * 0.12 - 2.1), (7.4, gutter * 0.48 - 2.1), (11.2, gutter - 2.3),
            (half_width - 0.2, foot - 2.6), (16.7, low_edge), (18.5, low_edge)]
        # fmt: on
        if station > 297:  # the last millimetres are a tongue without walls
            top = [(11.1, gutter + 0.4)] * 3 + top[3:]
            below = below[:3] + [(10.8, gutter - 1.9)] * 2 + [(11.1, gutter - 1.7)] * 2
        outline = top + [(-x, y) for x, y in top[-2::-1]]
        return outline + [(-x, y) for x, y in below[::-1]] + below[1:]

    def build(self):
        end = self.stations[-1]
        slots = ((-6, 4.6, 8), (16.6, 22.4, 8), (221, 228.4, 7.6), (235.6, 243.4, 7.6))  # from, to, half width
        stations = np.r_[self.stations[self.stations < 291], 293.2, 296.2, 297.4, end]
        rings = []
        for station in without_slot_edges(stations, (4.6, 4.6), *[(first, last) for first, last, _ in slots[1:]]):
            tables = (self.middle, self.up, self.right, self.ahead)
            middle, up, right, ahead = (self.at(table, station) for table in tables)
            ring = []
            for x, y in self.outline(station):
                round_tip = ahead * 2.2 * (x / 11) ** 2 if station == end else 0
                ring.append(middle + x * right + y * up + round_tip)
            rings.append(ring)
        obj = skin("launch", rings)

        def up_at(station):
            return self.place(station, 0, 1) - self.place(station, 0, 0)

        ahead = self.place(21.5, 0, 0) - self.place(17.5, 0, 0)
        cup("launch_cup", self.place(19.5, 0, 0), ahead, up_at(19.5), 5.8, 16)
        cutters = []
        for first, last, half_width in slots:
            middle = (first + last) / 2
            start = max(middle, 0)
            centre, ahead = self.place(start, 0, 0), self.ahead[0]
            if middle < 0:
                centre = centre + ahead * middle
            if middle > 2:
                ahead = self.place(middle + 2, 0, 0) - self.place(max(middle - 2, 0), 0, 0)
            cutters.append(slot(centre, ahead, up_at(start), last - first, 2 * half_width, 14))
        finish(shapes.cut(obj, *cutters))
        self.build_ears()
        self.build_arrows()

    def build_ears(self):
        stations = np.array([268.2, 270, 276, 282, 287, 290])
        reach = np.interp(stations, [268, 270, 290], [26.6, 27.6, 18.7])
        height = np.interp(stations, [268, 285, 293.2, 296.2], [15.0, 14.4, 11.4, 8.0])
        for name, side in (("l", -1), ("r", 1)):
            rings = []
            for s, x, y in zip(stations, reach, height):
                corners = ((17.6, y), (x, y + 0.3), (x, y - 1.5), (17.6, y - 1.9))
                rings.append([self.place(s, side * a, b) for a, b in corners])
            finish(skin("launch_ear_" + name, rings), 0.5)

    def build_arrows(self):
        """four fine raised arrows at the upper end"""
        sideways = np.array([-8.4, -6, -3, 0, 3, 6, 8.4])
        for i, tip in enumerate((259.5, 268.5, 278, 286.5)):
            places = list(zip(tip - np.abs(sideways) * 1.2, sideways))
            line = np.array([self.place(s, x, 2.85 * (x / 10.4) ** 2) for s, x in places])
            normals = unit([self.place(s, -x * 0.3, 1) - self.place(s, 0, 0) for s, x in places])
            side = np.cross(unit(np.gradient(line, axis=0)), normals) * 0.9 / 2
            foot, crest = 0.5 * normals, 0.2 * normals
            corners = [line - side - foot, line - side + crest, line + side + crest, line + side - foot]
            finish(skin(f"launch_arrow{i}", np.stack(corners, 1)), 0.2)


# ---------------------------------------------------------------- clips, arm and bracket


def motor_clips(lane):
    """the two clips that hold the straight lane at the motor"""
    # fmt: off
    # west: a hook over the wall, open below, on two ribs that run down the wall; (across, height)
    hook = [
        (-17.4, 50.2), (-17.3, 54.8), (-15.8, 58.3), (-10.2, 58.3), (-4.4, 48.9), (-4.4, 46.4), (-10.9, 56.6),
        (-15.0, 56.6), (-15.7, 54.4), (-15.7, 50.2)]
    rib = [
        (-17.0, 46.6), (-17.0, 54.4), (-15.5, 57.8), (-10.5, 57.8), (-4.3, 48.4), (-4.3, 29.4), (-6.2, 29.4),
        (-13.4, 41.6), (-15.4, 42.6)]
    ends = ([29, 48.9, 58.3], [-185.6, -187.0, -184.3]), ([29, 48.9, 58.3], [-172.2, -171.5, -174.6])
    # fmt: on

    def ring(end, outline, inwards=0.0):
        """outline at one end of the hook; the ends are not quite upright"""
        return [lane.place(np.interp(y, *end) + inwards, b, height=y) for b, y in outline]

    obj = skin("clip_w", [ring(end, hook) for end in ends])
    ribs = [skin("rib", [ring(ends[0], rib, x) for x in (0.25, 2.0)])]
    ribs.append(skin("rib", [ring(ends[1], rib, x) for x in (-2.0, -0.25)]))
    finish(shapes.join(obj, *ribs), 0.45)

    # east: a plate beside the lane with a window, two webs, a floor and two ribs
    def edge(along):
        return 50.2 + (np.asarray(along, float) + 175.5) * 0.2

    a = np.array([-174.9, -173.6, -171, -160, -149.6, -147.6, -146.6])
    low, high = np.interp(a, [-175, -146], [30.4, 32.6]), [55.6, 57.2, 57.8, 58.4, 59.0, 58.6, 57.0]
    obj = wall("clip_e", lane.seen_from_above(a, edge(a)), low, high, 2.0)
    window = ((-3, 54.4), (-1.1, 54.4), (-1.1, 64), (-3, 64))
    rings = [[lane.place(a, edge(a) + out, height=y) for out, y in window] for a in (-166.6, -159.6)]
    finish(shapes.cut(obj, skin("cutter", rings)), 0.5)
    webs = ((-174.2, 38.2, 46.6, 53.4, -1.8), (-147.2, 46.4, 44.6, 45.4, 1.8))
    for i, (a, first, y0, y1, thickness) in enumerate(webs):
        line = lane.seen_from_above(np.full(3, a), np.array([first, first + 2.5, edge(a) - 0.6]))
        finish(wall(f"clip_e_web{i}", line, 32, [y0 - 1.6, y0, y1], thickness), 0.4)
    outline = [(-174, 38.2), (-174, edge(-174) - 0.6), (-147.4, edge(-147.4) - 0.6), (-147.4, 46.2)]
    hole = [(-169, 42.6), (-169, 47.2), (-156, 49.8), (-156, 45.6)]
    outline, hole = (lane.seen_from_above(*np.array(corners).T) for corners in (outline, hole))
    finish(shapes.cut(upright("clip_e_floor", outline, 39.5, 41.7), upright("cutter", hole, 30, 50)), 0.4)
    for i, a in enumerate((-168.4, -152.4)):
        corners = ((-1, 31.4 + i), (-1, 57.4 + i * 0.8), (1, 57.5 + i * 0.8), (1, 31.5 + i))
        rings = [[lane.place(a + x, edge(a) + out, height=y) for x, y in corners] for out in (-0.6, 1.3)]
        finish(skin(f"clip_e_rib{i}", rings), 0.4)


def between(a, b, share):
    return a + (b - a) * share


def arm(road):
    """Arm from the return road to the motor, on which it rests, with engraved lines on its top and an open pocket."""

    def on_motor(along, across):
        """point (x, z) in the frame of the motor, see motor.py"""
        return (
            np.array([21.6252, 167.1925]) + along * np.array([-0.5515, -0.8342]) + across * np.array([0.8342, -0.5515])
        )

    motor_a, motor_b = on_motor(30.8, 80.2), on_motor(55.2, 80.2)  # its end at the motor
    foot, aside = road.right_wall(np.array([363.0, 355, 346, 337, 328, 318]))
    at_road = (foot + aside * 0.9)[:, [0, 2]]  # its end at the wall of the road
    at_road_top = np.minimum(np.r_[71.3, foot[1:, 1] + 11.3 - 0.4], 78.4)
    share = np.linspace(0, 1, len(at_road))
    at_motor = motor_a + share[:, None] * (motor_b - motor_a)
    at_motor_top = 71.3 - 0.3 * share

    def line(step, height):
        """line that runs along the arm's sides, step = 0 at the motor to 1 at the road"""
        return standing(between(at_motor, at_road, step), height)

    corners = [
        standing(at_motor, 61.0),
        standing(at_motor, at_motor_top),
        line(0.5, at_motor_top * 0.5 + at_road_top * 0.5),
        standing(at_road, at_road_top),
        standing(at_road, 61.0),
    ]
    obj = skin("arm", np.stack(corners, 1))
    corners = [
        line(0.05, 50.0),
        line(0.05, 69.2),
        line(0.5, at_road_top * 0.5 + 33.6),
        line(0.93, at_road_top - 2.2),
        line(0.93, 50.0),
    ]
    shapes.cut(obj, skin("cutter", np.stack(corners, 1)[1:-1]))

    # skirt along its lower edge that goes on under the road
    length = float(np.linalg.norm(at_road[-1] - motor_b))
    ahead = (at_road[-1] - motor_b) / length
    share_out = np.array([0.02, 0.2, 0.39, 0.6, 0.76, 0.87, 1.0, 1.1, 1.26, 1.44, 1.55])
    path = motor_b + (share_out * length)[:, None] * ahead
    low = np.interp(share_out, [0.02, 0.39, 0.76, 0.87, 1.1, 1.44, 1.55], [57.6, 55.3, 52.9, 52.2, 53.8, 58.0, 58.8])
    high = np.r_[np.full(7, 66.0), road.height_at(path[7:]) - 1.0]
    shapes.join(obj, wall("arm_skirt", path, low, high, 2.0))

    foot, aside = road.right_wall(np.array([315.5, 319, 323, 328, 331, 333.9]))
    top, low = np.full(6, 14), np.full(6, -0.8)
    corners = [beside(foot, aside, *place) for place in ((0.5, top), (WALL + 2, top), (WALL + 2, low), (0.5, low))]
    wall_of_road = skin("cutter", np.stack(corners, 1))

    # height of its top at any point, from a fine grid
    fine = np.linspace(0, 1, 161)
    fine_road = np.c_[[np.interp(fine, share, column) for column in at_road.T]].T
    fine_motor = motor_a + fine[:, None] * (motor_b - motor_a)
    grid = []
    for step in fine:
        height = step * np.interp(fine, share, at_road_top) + (1 - step) * (71.3 - 0.3 * fine)
        grid.append(standing(between(fine_motor, fine_road, step), height))
    grid = np.concatenate(grid)

    def on_top(point):
        height = float(grid[np.argmin(((grid[:, [0, 2]] - point) ** 2).sum(1)), 1])
        return np.array([point[0], height, point[1]])

    # engraved lines: one along three of its edges, and the pattern
    corner = np.array([119, 65.1])
    middle = (corner + motor_b) / 2

    def inwards(a, b, distance):
        normal = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        return normal * np.sign(normal @ (middle - (a + b) / 2)) * distance

    side_a, side_b = inwards(motor_a, at_road[0], 1.3), inwards(motor_b, at_road[-1], 1.3)
    along_a, along_b = unit(at_road[0] - motor_a), unit(at_road[-1] - motor_b)
    start_a, start_b = motor_a + along_a * 1.6 + side_a, motor_b + along_b * 1.6 + side_b
    lines = (
        [start_a, at_road[0] + side_a - along_a * 5],
        [start_a, start_b],
        [start_b, at_road[-1] + side_b - along_b * 5],
        [(90.4, 76.4), (87.1, 70.5), (83.9, 64.9), (69.8, 75.5)],
        [(75, 69.3), (71.2, 66.3)],
        [(99.6, 63.8), (95.4, 59.8), (91.8, 54.6)],
        [(89.9, 56), (86.4, 52.3), (83, 49.4)],
        [(103.5, 71.1), (101.1, 68.2)],
        [(75.2, 87.4), (84.2, 81.4)],
    )
    cutters = []
    for points in lines:
        for a, b in zip(points[:-1], points[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            count = max(1, int(np.linalg.norm(b - a) // 9))  # short steps, because the top is curved
            line = np.array([on_top(a + (b - a) * i / count) for i in range(count + 1)])
            line[0] -= unit(line[1] - line[0]) * 0.25
            line[-1] += unit(line[-1] - line[-2]) * 0.25
            aside = unit(np.cross(line[-1] - line[0], UP))
            outline = ((-0.275, -0.35), (0.275, -0.35), (0.275, 1.65), (-0.275, 1.65))
            cutters.append(skin("cutter", [[point + aside * x + UP * y for x, y in outline] for point in line]))
    shapes.tidy(obj, 0.001)
    shapes.finish(obj, 0.4)
    shapes.tidy(shapes.cut(obj, wall_of_road), 0.001, triangles=True)
    finish(shapes.cut(obj, *cutters), 0)

    # the open pocket beside it, with two holes for the pins of the motor
    a, b, c = np.array([37.2, 89.6]), np.array([51.9, 110.8]), np.array([57, 77.2])
    pocket = upright("arm_pocket", [a, b, on_motor(30.7, 81.0), c], [57.4, 57.4, 60.9, 60.9], 71.6)
    x_axis = unit(np.array([b[0] - a[0], 0, b[1] - a[1]]))
    cutters = [upright("cutter", [(40.3, 90.2), (51.9, 107.1), (68.6, 96.0), (56.9, 80.1)], 67.8, 80)]
    for x, z in ((47.4, 97.6), (61.3, 88.9)):
        outline = rounded_rectangle(-6.5, 6.5, -2, 2, 0.8)
        cutters.append(block("cutter", np.array([x, 60, z]), x_axis, -np.cross(x_axis, UP), outline, -9, 9))
    finish(shapes.cut(pocket, *cutters), 0.4)


def ladder(road):
    """ladder-shaped bracket at the start of the return road"""
    foot, aside = road.right_wall(np.array([171.0, 160, 150, 140, 130, 119.5]))
    outline = np.array([(-73.9, -66.3), (-59.4, -42.3), (-30.7, -42.6), *(foot + aside * 1.2)[:, [0, 2]]])
    top = 121.9 - 0.318 * (outline[:, 0] + 73.9) - 0.186 * (outline[:, 1] + 66.3)  # a slanted plane
    low = top - 13.5
    top[-1] += 2.0
    low[-1] -= 1.8
    obj = upright("ladder", outline, low, top)
    windows = (
        [(-61.2, -52.6), (-57.0, -45.6), (-36.6, -46.4), (-44.2, -53.2)],
        [(-66.9, -62.1), (-63.6, -56.6), (-48.3, -57.2), (-54.2, -62.8)],
        [(-71.2, -66.1), (-59.4, -67.4), (-65.6, -72.6)],
    )
    shapes.cut(obj, *[upright("cutter", window, 80, 140) for window in windows])
    finish(shapes.tidy(obj, 0.5), 0.5)


def build():
    data = shapes.read_data("base_road.json")
    road, lane = ReturnRoad(data), StraightLane(data)
    road.build()
    lane.build(road)
    rising_lane(lane)
    DeadEnd().build()
    guard(road)
    LaunchRamp(shapes.read_data("base_launch.json")).build()
    motor_clips(lane)
    arm(road)
    ladder(road)
