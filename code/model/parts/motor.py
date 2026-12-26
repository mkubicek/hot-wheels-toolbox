"""The motor box: two navy housings with battery compartment, disc and switch, the two booster wheels, the hinge, and
the tower on the rear block that carries the launch ramp.

Numbers from  data/motor.json  outlines of the raised tiles, ends of the roads before and behind the box
Started by    build.py

The box has its own frame: along = driving direction (0 at the wheels), right = to the right of the driver (0 = middle
of the lane), height = as everywhere. In the tables below a point is (along, right) seen from above or (along, height)
seen from the side, in mm. Measured in photos that were straightened with the help of the scan.
"""

import math

import bmesh
import numpy as np
import shapes

HEADING = math.radians(-123.47)
AHEAD = np.array([math.cos(HEADING), 0, math.sin(HEADING)])
UP = np.array([0, 1.0, 0])
RIGHT = np.cross(AHEAD, UP)
ORIGIN = np.array([21.6252, 0, 167.1925])

TOP, EDGE, BOTTOM = 66.4, 56.3, 20.1  # top of the tiles, height where the sides start to slope, bottom of the box
BODY = TOP - 0.45  # the tiles stand 0.45 mm proud of the body, the gaps between them are the engraved lines
WHEELS = {"L": -35.6, "R": 34.2}  # right-hand coordinate of the two booster wheels
WHEEL_RADIUS, WHEEL_HEIGHT = 24.4, 45.7
HINGE, EAR_RADIUS = (253.7, 51.8), 9.75  # axis of the hinge (along, height), radius of its ears
CELL_ROWS = (-62.4, -99.7)  # right-hand coordinate of the two rows of battery cells

# fmt: off
# Sides of the lane through the box: (along, right, radius of the corner)
LANE_LEFT = [
    (-36.8, -23.6, 0), (-35.6, -21.3, 0), (-23.4, -21.3, 0), (-22.4, -22.5, 0), (28, -22.5, 0), (33, -21.3, 0),
    (35, -21.3, 0), (36.2, -23.6, 0), (66, -23.6, 0), (67.5, -24.7, 0)]
LANE_RIGHT = [
    (36.2, 22.2, 0), (35, 20.1, 0), (33, 20.1, 0), (28, 21.2, 0), (-22.4, 21.2, 0), (-23.4, 20.1, 0), (-35.6, 20.1, 0),
    (-36.8, 22.2, 0)]
# Outline of the left housing with the block across the lane. The names of its edges are in left_edges() below.
LEFT_HOUSING = [(-61, -88, 5), (-61, -23.6, 0), *LANE_LEFT,
    (170.5, -24.7, 5), (170.5, 22.4, 4), (264, 22.4, 0), (264, -138, 0), (240, -138, 0), (213, -138, 0), (56, -138, 5),
    (56, -88, 6)]
RIGHT_HOUSING = [(-61, 79.6, 5), (67.6, 79.6, 5), (67.6, 22.2, 0), *LANE_RIGHT, (-61, 22.2, 0)]
# fmt: on


# ---------------------------------------------------------------- shapes in the frame of the box


def place(along, right, height):
    return ORIGIN + along * AHEAD + right * RIGHT + height * UP


def in_box(points):
    """places of the toy -> (along, right, height)"""
    points = np.asarray(points, float) - ORIGIN
    return np.c_[points @ AHEAD, points @ RIGHT, points[:, 1]]


def vertex_in_box(vertex):
    x, y, z = vertex.co
    return in_box(np.array([[x, z, -y]]) / shapes.SCALE)[0]


def rounded_corners(corners, inset=None, steps=4):
    """Rounded outline from corners (along, right, radius) or (along, right, radius, height).

    inset: moves the edge from corner i to corner i + 1 inwards by inset[i]. Returns one list of points (along, right,
    height or None) for every corner, and the inward normals of the edges."""
    count = len(corners)
    points = np.array([corner[:2] for corner in corners], float)
    following = [points[(i + 1) % count] for i in range(count)]
    turn = 1 if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, following)) > 0 else -1
    inset = inset or [0] * count
    edges = [(b - a) / np.linalg.norm(b - a) for a, b in zip(points, following)]
    normals = [np.array([-edge[1], edge[0]]) * turn for edge in edges]
    groups = []
    for i, corner in enumerate(corners):
        before, after, point = edges[i - 1], edges[i], points[i]
        normal_before, normal_after = normals[i - 1], normals[i]
        both = np.array([normal_before, normal_after])
        if abs(np.linalg.det(both)) > 0.02:  # where the two moved edges meet
            moved = np.linalg.solve(both, [normal_before @ point + inset[i - 1], normal_after @ point + inset[i]])
        else:
            moved = point + normal_after * inset[i]
        radius = corner[2]
        height = corner[3] if len(corner) > 3 else None
        if radius <= 0:
            groups.append([(moved[0], moved[1], height)])
            continue
        sticks_out = 1 if (before[0] * after[1] - before[1] * after[0]) * turn > 0 else -1
        radius = max(radius - (inset[i - 1] + inset[i]) / 2 * sticks_out, 1.0)
        length = radius * math.tan(math.acos(np.clip(before @ after, -1, 1)) / 2)
        centre = moved - before * length + normal_before * radius * sticks_out
        first, last = moved - before * length - centre, moved + after * length - centre
        start = math.atan2(first[1], first[0])
        angle = (math.atan2(last[1], last[0]) - start + math.pi) % (2 * math.pi) - math.pi
        group = []
        for j in range(steps + 1):
            x = centre[0] + radius * math.cos(start + angle * j / steps)
            group.append((x, centre[1] + radius * math.sin(start + angle * j / steps), height))
        groups.append(group)
    return groups, normals


def rounded(corners, inset=None, steps=4):
    """the same as one list of points"""
    return [point for group in rounded_corners(corners, inset, steps)[0] for point in group]


def flat(points):
    return [point[:2] for point in points]


def arc(centre, radius, start, end, steps):
    """points on a circle, angles in degrees"""
    angles = [math.radians(start + (end - start) * i / steps) for i in range(steps + 1)]
    return [(centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle)) for angle in angles]


def solid(name, rings, colour="navy"):
    """body through rings of points in space"""
    count, corners = len(rings), len(rings[0])
    faces = shapes.side_faces(count, corners)
    faces += [list(range(corners)), [(count - 1) * corners + j for j in range(corners)]]
    return shapes.mesh_object(name, [point for ring in rings for point in ring], faces, colour)


def upright(name, outline, low, high, colour="navy"):
    """outline [(along, right), ...] between two heights"""
    return solid(name, [[place(point[0], point[1], height) for point in outline] for height in (low, high)], colour)


def crosswise(name, side_view, left, right, colour="navy"):
    """side view [(along, height), ...] pulled across the lane. right may be a function of along: a slanted end."""
    end = right if callable(right) else lambda along: right
    return solid(name, [[place(s, left, y) for s, y in side_view], [place(s, end(s), y) for s, y in side_view]], colour)


def lengthwise(name, front_view, first, last, colour="navy"):
    """front view [(right, height), ...] pulled along the lane"""
    return solid(name, [[place(s, t, y) for t, y in front_view] for s in (first, last)], colour)


def box(name, along, right, height, colour="navy"):
    """box, every size as (from, to)"""
    ranges = (along, right, height)
    centre = place(*((first + last) / 2 for first, last in ranges))
    return shapes.box(name, centre, [last - first for first, last in ranges], colour, (AHEAD, RIGHT, UP))


def rectangle(along, right, radius=1.5):
    """outline of a rectangle with round corners"""
    (s0, s1), (t0, t1) = along, right
    return rounded([(s0, t0, radius), (s0, t1, radius), (s1, t1, radius), (s1, t0, radius)], steps=3)


def pin(name, along, right, low, high, radius, colour, corners=24, end_radius=None):
    """upright cylinder"""
    start, end = place(along, right, low), place(along, right, high)
    return shapes.cylinder(name, start, end, radius, colour, corners, end_radius)


def turned(name, profile, colour, steps=60):
    """Body turned about the upright axis through 0. profile: closed outline [(radius, height), ...]."""
    points, rings = [], []
    for radius, height in profile:
        if radius == 0:
            rings.append([len(points)] * steps)
            points.append((0, height, 0))
            continue
        rings.append(list(range(len(points), len(points) + steps)))
        for i in range(steps):
            angle = 2 * math.pi * i / steps
            points.append((radius * math.cos(angle), height, radius * math.sin(angle)))
    faces = []
    for this, following in zip(rings, rings[1:] + rings[:1]):
        for i in range(steps):
            j = (i + 1) % steps
            face = list(dict.fromkeys([this[i], this[j], following[j], following[i]]))  # on the axis two points are one
            if len(face) > 2:
                faces.append(face)
    return shapes.mesh_object(name, points, faces, colour)


# ---------------------------------------------------------------- edges and surfaces


def flat_faces(obj):
    """flat faces keep a flat look next to rounded edges"""
    return shapes.even_light(obj, 100)


def finish(obj, bevel=0.5, segments=2):
    return flat_faces(shapes.finish(obj, bevel, segments))


def round_real_edges(obj, width, segments=2, only_before=None):
    """Rounds only sharp edges longer than 1.2 mm. The short ones left by cuts would switch the rounding off everywhere.
    only_before: leaves out edges that lie completely beyond this place along the lane."""
    shapes.tidy(obj, 0.03, flatten=0.15)
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    layers = mesh.edges.layers.float
    weight = layers.get("bevel_weight_edge") or layers.new("bevel_weight_edge")
    for edge in mesh.edges:
        real = len(edge.link_faces) == 2 and edge.calc_length() > 1.2 * shapes.SCALE
        real = real and edge.calc_face_angle(0) > math.radians(38)
        if real and only_before is not None:
            real = min(vertex_in_box(vertex)[0] for vertex in edge.verts) < only_before
        edge[weight] = 1.0 if real else 0.0
    mesh.to_mesh(obj.data)
    mesh.free()
    modifier = obj.modifiers.new("bevel", "BEVEL")
    modifier.width = width * shapes.SCALE
    modifier.segments = segments
    modifier.limit_method = "WEIGHT"
    modifier.use_clamp_overlap = False
    modifier.miter_outer = "MITER_SHARP"
    shapes.apply_modifiers(obj)
    return obj


# ---------------------------------------------------------------- housings


def left_edges(front=0, side=0, step=0, battery=0, block_front=0, block_side=0):
    """one number for every edge of LEFT_HOUSING, given by the name of the edge"""
    values = [0] * len(LEFT_HOUSING)
    values[0], values[19], values[18] = front, side, step
    values[17] = values[16] = values[15] = battery
    values[12], values[13] = block_front, block_side
    return values


def right_edges(side=0, back=0, front=0):
    """the same for RIGHT_HOUSING"""
    values = [0] * len(RIGHT_HOUSING)
    values[0], values[1], values[-1] = side, back, front
    return values


def on_slope(down, above=0.0):
    """point (along, height) on the sloped top of a hinge ear"""
    return 240 + down * 0.9537 + above * 0.3066, BODY - down * 0.3066 + above * 0.9537


def wheel_pocket(housing, name, wall, side):
    """Hollow for a booster wheel, open to the lane. wall: where the lane begins, side: 1 = left wheel, -1 = right."""

    def disc(radius, limit):
        """circle round the wheel, cut off at limit"""
        points = []
        for angle in np.linspace(0, 2 * math.pi, 40, endpoint=False):
            s, t = radius * math.cos(angle), WHEELS[name] + radius * math.sin(angle)
            points.append((s, min(t, limit) if side > 0 else max(t, limit)))
        return points

    def window(first, last, inwards):
        """box through the wall to the lane"""
        return (first, last), sorted((wall - inwards * side, wall + 4 * side))

    shapes.cut(housing, upright("cutter", disc(26, wall - 2.2 * side), 31.4, 54.9))
    shapes.cut(housing, box("cutter", *window(-20, 23.4, 6), (31.4, 54.2)))
    lining = upright(f"motor_dark{name}", disc(26.6, wall - 2.6 * side), 30.6, 55.6, "black")
    hollow = upright("cutter", disc(25.7, wall + 3 * side), 31.7, 54.6)
    shapes.cut(lining, hollow, box("cutter", *window(-24, 24.6, 9), (31.7, 54.6)))
    shapes.finish(lining, 0)


def left_housing():
    """Left housing with the battery compartment, the block across the lane and the hinge ears, one solid."""
    slope = 0.45 * 0.7  # the sides still slope from the body to the top of the tiles
    # fmt: off
    top = [(-53.7 - slope, -81.1 - slope, 4), (-53.7 - slope, -23.6, 0), *LANE_LEFT,
        (172.4, -24.7, 5), (172.4, 22.2, 3), (264, 22.2, 0), (264, -138, 0), (240, -138, 0), (218, -131 - slope, 0),
        (62.1 - slope, -131 - slope, 4), (62.1 - slope, -81.1 - slope, 6)]
    # fmt: on
    foot = rounded(LEFT_HOUSING, left_edges(-0.6, -1.2, -1.8, -0.4, -2, -1.2))
    edge = [(s, -138, 0, BODY) if s in (264, 240) and t == -138 else (s, t, r) for s, t, r in LEFT_HOUSING]
    rings = [(foot, BOTTOM), (rounded(edge), EDGE), (rounded(top), BODY)]
    body = solid("motor_body", [[place(s, t, y if y else height) for s, t, y in ring] for ring, height in rings])
    round_real_edges(body, 0.7, only_before=263)
    cut_hinge_shape(body)
    shapes.cut(body, lengthwise("cutter", [(-129.5, 34.6), (-134.5, 12), (13.5, 12), (9, 34.6)], 209.5, 236))
    shapes.cut(body, lengthwise("cutter", [(-133, 23.4), (-134.6, 12), (13.6, 12), (11, 23.4)], 176, 212))
    cut_battery_compartment(body)
    wheel_pocket(body, "L", -22.5, 1)
    # hole for the switch
    # fmt: off
    corners = [
        (-46, -60.5, 1.5), (-46, -44.5, 1.5), (-42.8, -41, 1.5), (-37, -41, 1.5), (-33.8, -44.5, 1.5),
        (-33.8, -60.5, 1.5), (-37, -64, 1.5), (-42.8, -64, 1.5)]
    # fmt: on
    shapes.cut(body, upright("cutter", rounded(corners, steps=2), 64.2, 80))
    cut_hinge_slots(body)
    round_real_edges(body, 0.22, 1)
    shapes.finish(body, 0)
    flat_faces(body)

    # dark core of the ears, seen through the slots, and the two metal pins
    core = [(240.5, BODY - 3.2), on_slope(2, -2.8), on_slope(17.6, -2.8)]
    core += arc(HINGE, EAR_RADIUS - 2.8, 72, -76, 12)[1:-1] + [(255, 45), (240.5, 41.5)]
    for name, left, right in (("L", -136.9, -116.4), ("R", -0.3, 21.3)):
        shapes.finish(crosswise("motor_hinge_dark" + name, core, left, right, "black"), 0)
    for name, inner, outer in (("L", -130, -137.8), ("R", 14, 22.2)):
        a, b = place(HINGE[0], inner, HINGE[1]), place(HINGE[0], outer, HINGE[1])
        finish(shapes.cylinder("motor_pin" + name, a, b, 4.7, "silver", 32), 0.5)


def cut_hinge_shape(body):
    """The hinge ears belong to the rear block: cuts away what is below, behind and above them and between them."""
    # fmt: off
    under = [(228.3, 0), (228.3, 33.8), (231, 35.8), (256.2, 42.2), (300, 42.2), (300, 0)]
    above = [(240, 90), (240, BODY), on_slope(17.6), *arc(HINGE, EAR_RADIUS, 72, -76, 14)[1:-1],
        (256.2, 42.2), (256.4, 41), (300, 41), (300, 90)]
    # its lip follows the comb of the navy frame, 1 mm away
    between = [
        (239.6, 80), (239.6, 51), (240.6, 49.3), (241.6, 47.5), (242.3, 44.9), (243.5, 42.4), (245.2, 40), (246.5, 38),
        (246.5, 20), (270, 20), (270, 80)]
    trough = [
        (229.3, BODY + 9), (229.3, BODY - 0.4), (231.3, 62.5), (233.8, 59), (236.6, 55.8), (238.5, 53.3), (239.6, 51),
        (239.9, 50.4), (239.9, BODY + 9)]
    # fmt: on
    shapes.cut(body, crosswise("cutter", under, -150, 40))
    shapes.cut(body, crosswise("cutter", above, -150, 40))
    shapes.cut(body, crosswise("cutter", between, -115.3, -1.4))
    shapes.cut(body, crosswise("cutter", trough, -115.3, lambda along: -8.6 + (along - 229.3) * 0.699))
    shapes.tidy(body, 0.03, flatten=0.15)


def cut_hinge_slots(body):
    """eight slots across the ears, each in three pieces, and the pin holes"""
    out, deep = 1.2, 3.0
    top = [on_slope(2.7, out), on_slope(13.3, out), on_slope(13.3, -deep), on_slope(2.7, -deep)]
    back = [on_slope(15.2, out), *arc(HINGE, EAR_RADIUS + out, 71, 8, 8), *arc(HINGE, EAR_RADIUS - deep, 8, 71, 8)]
    back.append(on_slope(15.2, -deep))
    low = arc(HINGE, EAR_RADIUS + out, -4, -66, 8) + arc(HINGE, EAR_RADIUS - deep, -66, -4, 8)
    for left in (-136.3, -131.15, -125.75, -120.3, 0.8, 6.2, 11.55, 16.95):
        shapes.cut(body, *[crosswise("cutter", side_view, left, left + 3.3) for side_view in (top, back, low)])
    holes = []
    for outer, inner in ((-139, -135.6), (23.5, 20.2)):
        a, b = place(HINGE[0], outer, HINGE[1]), place(HINGE[0], inner, HINGE[1])
        holes.append(shapes.cylinder("cutter", a, b, 5.4, "navy", 32))
    shapes.cut(body, *holes)


def cut_battery_compartment(body):
    """ledge for the cover, flange with the screws, end blocks with pockets for the contacts, and the deep well"""
    # fmt: off
    ledge = [
        (67.8, -122.2, 1.5), (67.8, -39.2, 1.5), (216.7, -39.2, 1.5), (216.7, -122.2, 1.5), (186.5, -122.2, 1.5),
        (186.5, -129.9, 1.5), (98, -129.9, 1.5), (98, -122.2, 1.5)]
    # fmt: on
    shapes.cut(body, upright("cutter", rounded(ledge, steps=3), 63.6, 80))
    shapes.cut(body, upright("cutter", rectangle((72.5, 210.6), (-117.8, -43.4)), 61.2, 80))
    shapes.cut(body, upright("cutter", rectangle((79, 205), (-117.2, -44.8), 1.2), 25.5, 80))
    ends, windows = ((75.2, 80), (204, 208.8)), ((94.5, 118), (166, 190))
    shapes.cut(
        body,
        *[box("cutter", along, (row - 8, row + 8), (30, 80)) for along in ends for row in CELL_ROWS],
        *[box("cutter", along, (-46, -39.4), (53, 80)) for along in windows],
        shapes.cylinder("cutter", place(143.5, -145, 68.8), place(143.5, -126, 68.8), 6.3, "navy", 28),
    )


def right_housing():
    slope = 0.45 * 0.7
    top = [(-53.6 - slope, 72.6 + slope, 4), (61.4 + slope, 72.6 + slope, 4), (61.4 + slope, 22.2, 0)]
    top += [*LANE_RIGHT, (-53.6 - slope, 22.2, 0)]
    foot = rounded(RIGHT_HOUSING, right_edges(-1.6, -0.9, -0.6))
    rings = [(foot, BOTTOM), (rounded(RIGHT_HOUSING), EDGE), (rounded(top), BODY)]
    body = solid("motor_right", [[place(s, t, height) for s, t, _ in ring] for ring, height in rings])
    round_real_edges(body, 0.7)
    wheel_pocket(body, "R", 21.2, -1)
    round_real_edges(body, 0.22, 1)
    shapes.finish(body, 0)
    flat_faces(body)


def foot_strip(name, corners, path, low, high):
    """Raised strip along the foot of a housing. path: places (edge, along or right, height) or (corner, None, height,
    backwards). low, high: how far it stands out at every edge, at the table and 18 mm higher."""
    offsets = (low, high, [-1.4] * len(corners))
    outlines = [rounded_corners(corners, [-value for value in offset]) for offset in offsets]
    normals = outlines[0][1]
    rings = []
    for number, where, height, *backwards in path:
        columns = []
        for (groups, _), offset in zip(outlines, offsets):
            if where is None:  # round a corner
                points = flat(groups[number])
                columns.append(points[::-1] if backwards else points)
            else:  # one place on an edge
                on_edge = np.array(corners[number][:2]) + normals[number] * -offset[number]
                columns.append([(where, on_edge[1]) if abs(normals[number][1]) > 0.5 else (on_edge[0], where)])
        for foot, upper, inner in zip(*columns):
            foot, upper = np.array(foot), np.array(upper)
            outer = foot + (upper - foot) * ((height - BOTTOM) / 18)
            rings.append([place(*foot, BOTTOM), place(*outer, height), place(*inner, height), place(*inner, BOTTOM)])
    finish(shapes.skin(name, rings, "navy"), 0.35)


def foot_strips():
    high, low = 37.8, 30.8
    # fmt: off
    foot_strip(
        "motor_foot1", LEFT_HOUSING,
        [(0, -24.2, high), (0, -65.3, high), (0, -67.3, low), (0, None, low, True),
         (19, -19.2, low), (19, -16.4, high), (19, 16.4, high), (19, 19.2, low), (19, None, low, True),
         (18, -117.2, low), (18, -118.8, 26.9), (18, None, 26.9, True),
         (17, 80.5, 26.9), (17, 83, 37), (17, 116.4, 37), (17, 119.4, 26.9), (17, 180.2, 26.9), (17, 183.4, 37),
         (17, 217, 37), (17, 221.8, 20.6)],
        left_edges(front=1.8, side=2.7, step=3.2, battery=1.8),
        left_edges(front=1.05, side=1.35, step=1.8, battery=0.75))
    foot_strip(
        "motor_foot2", LEFT_HOUSING,
        [(12, -14, 27.3), (13, None, 27.3), (13, 181, 27.3), (13, 183.2, 37.4), (13, 217.4, 37.4), (13, 222, 20.6)],
        left_edges(block_front=2.9, block_side=2.0), left_edges(block_front=1.8, block_side=1.1))
    last = len(RIGHT_HOUSING) - 1
    foot_strip(
        "motor_foot3", RIGHT_HOUSING,
        [(last, 22.8, high), (last, 65, high), (last, 66.8, low), (0, None, low),
         (0, -19.4, low), (0, -16.8, high), (0, 16.4, high), (0, 19, low), (1, None, low), (1, 22.8, 30.4)],
        right_edges(3.0, 1.9, 1.8), right_edges(1.5, 1.1, 1.05))
    # fmt: on


# ---------------------------------------------------------------- top: tiles, disc, switch


def tiles(name, outlines, low, high, bevel=0.16):
    middle = place(0, 0, (low + high) / 2)
    return flat_faces(shapes.plate(name, outlines, middle, AHEAD, RIGHT, high - low, "navy", bevel))


def tops(data):
    tiles("motor_tiles_left", data["tiles_left"], TOP - 1.1, TOP)
    tiles("motor_tiles_right", data["tiles_right"], TOP - 1.1, TOP)
    for along, right in ((63.2, -75.7), (-14.2, 46.3), (207.5, -16)):
        finish(pin("motor_dot", along, right, TOP - 0.6, TOP + 0.4, 1.5, "navy", 16), 0.25)
    disc = pin("motor_disc", 40.8, -56.6, TOP - 1, 76.5, 22.4, "navy", 72, 21.6)
    shapes.finish(disc, 1.7, 3)
    finish(shapes.cut(disc, tiles("cutter", data["disc"], 76.0, 78.5, bevel=0.01)), 0)


def switch():
    """raised frame, slot, green slider with grip ridges"""

    def frame(i):
        """outline of the frame, drawn in by i"""
        # fmt: off
        return flat(rounded([
            (-47.8 + i, -61.6 + i * 0.4, 1.5), (-47.8 + i, -43.4 - i * 0.4, 1.5), (-43.3 + i * 0.4, -38.7 - i, 1.5),
            (-36.6 - i * 0.4, -38.7 - i, 1.5), (-32.2 - i, -43.4 - i * 0.4, 1.5), (-32.2 - i, -61.6 + i * 0.4, 1.5),
            (-36.6 - i * 0.4, -66.3 + i, 1.5), (-43.3 + i * 0.4, -66.3 + i, 1.5)], steps=2))
        # fmt: on

    outlines = [frame(0), frame(1.9)]
    flat_faces(shapes.plate("motor_switch_frame", outlines, place(0, 0, 66.75), AHEAD, RIGHT, 3.3, "navy", 0.4))
    finish(box("motor_switch_slot", (-44.6, -35.8), (-60, -45.4), (62, 64.4), "black"), 0)
    slider = [(-47.3, 63), (-47.7, 70.2), (-53.9, 70.2), (-57.6, 63)]
    finish(lengthwise("motor_switch", slider, -44, -36.4, "green"), 0.5)
    for i, right in enumerate((-49.0, -50.9, -52.8)):
        ridge = box(f"motor_switch_ridge{i}", (-43.4, -37), (right - 0.55, right + 0.55), (69.8, 70.75), "green")
        finish(ridge, 0.25, 1)


# ---------------------------------------------------------------- lane, booster wheels, batteries


def lane_curve(data):
    """Middle of the lane through the box, joined smoothly to the roads on both sides.

    Returns the curve as a function along -> (along, right, height), and where it starts and ends."""
    before, start = in_box(data["lane_in"])
    end, after = in_box(data["lane_out"])
    direction_in = (start - before) / np.linalg.norm(start - before)
    direction_out = (after - end) / np.linalg.norm(after - end)
    length = np.linalg.norm(end - start)

    def curve(along):
        x = np.clip((np.asarray(along, float) - start[0]) / (end[0] - start[0]), 0, 1)[:, None]
        return (
            (2 * x**3 - 3 * x**2 + 1) * start
            + (x**3 - 2 * x**2 + x) * length * direction_in
            + (3 * x**2 - 2 * x**3) * end
            + (x**3 - x**2) * length * direction_out
        )

    return curve, start[0], end[0]


def lane_floor(data):
    """The floor of the lane: a tray with gutters and a tongue at each end that fits into the notch of the orange road.
    It is drawn as cells between lines; cells that are switched off leave room for the ends of the orange road."""
    curve, start, end = lane_curve(data)

    def height_on_curve(along):
        return float(curve([along])[0][2])

    def height(along):
        if along < start:
            slope = (height_on_curve(start + 0.5) - height_on_curve(start)) / 0.5
            return height_on_curve(start) + (along - start) * slope
        if along > end:
            slope = (height_on_curve(end) - height_on_curve(end - 0.5)) / 0.5
            return height_on_curve(end) + (along - end) * slope
        return height_on_curve(along)

    lengthwise_lines = [-40.6, -38.8, *np.linspace(-36, 35, 13).tolist(), 35.5, 36.7, 39, 41.3]
    crosswise_lines = [-24.4, -17.5, -17.1, -16.7, -9.0, -8.3, 6.3, 8.5, 14.6, 15.8, 16.2, 16.6, 23]
    gutter = np.interp(crosswise_lines, [-17.5, -17.1, -16.7, 15.8, 16.2, 16.6], [-1.4, -0.35, 0, 0, -0.35, -1.4])

    def cell_is_on(i, j):
        if not (0 <= i < len(lengthwise_lines) - 1 and 0 <= j < len(crosswise_lines) - 1):
            return False
        along = (lengthwise_lines[i] + lengthwise_lines[i + 1]) / 2
        right = (crosswise_lines[j] + crosswise_lines[j + 1]) / 2
        if along < -38.8:
            return -8.3 < right < 8.5
        if along < 35.5:
            return True
        if along < 36.7:
            return -17.1 < right < 14.6
        return -9 < right < 6.3

    points, faces, numbers = [], [], {}

    def number(corner, below):
        key = (*corner, below)
        if key not in numbers:
            i, j = corner
            numbers[key] = len(points)
            y = 21.8 if below else height(lengthwise_lines[i]) + gutter[j]
            points.append(place(lengthwise_lines[i], crosswise_lines[j], y))
        return numbers[key]

    for i in range(len(lengthwise_lines) - 1):
        for j in range(len(crosswise_lines) - 1):
            if not cell_is_on(i, j):
                continue
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            faces.append([number(corner, 0) for corner in corners])
            faces.append([number(corner, 1) for corner in corners[::-1]])
            neighbours = ((i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j))
            for a, b, neighbour in zip(corners, corners[1:] + corners[:1], neighbours):
                if not cell_is_on(*neighbour):  # side face at the edge of the tray
                    faces.append([number(a, 0), number(a, 1), number(b, 1), number(b, 0)])
    finish(shapes.mesh_object("motor_lane", points, faces, "navy"), 0.2, 1)
    finish(box("motor_sill", (-60.4, 67), (-24.2, 22.8), (BOTTOM + 0.1, 22.3)), 0.4)
    # low plate under both joints, closes them from below
    finish(box("motor_lane_plate", (-43, 43.4), (-13.6, 12.4), (21.6, 28)), 0.3)


def booster_wheels():
    """two green rollers that push the cars: waisted tyre with a lip, a drum with six spokes inside"""
    # fmt: off
    profile = [
        (0, 5.3), (8.6, 5.3), (9.2, 4.6), (16.7, 4.6), (17.6, 3.7), (17.9, -1.5), (21.6, -1.5), (21.9, 7.3),
        (22.6, 8.1), (23.6, 8.1), (24.2, 7.4), (WHEEL_RADIUS, 6.2), (24, 3.8), (23.4, 1.7), (23.15, 0), (23.4, -1.7),
        (24, -3.8), (WHEEL_RADIUS, -6.2), (24.2, -7.4), (23.4, -8.1), (0, -8.1)]
    # fmt: on
    for name, right in WHEELS.items():
        wheel = turned("motor_wheel" + name, profile, "green")
        spokes = []
        for angle in np.arange(6) * math.pi / 3:
            out, aside = (math.cos(angle), 0, math.sin(angle)), (-math.sin(angle), 0, math.cos(angle))
            centre = (19.7 * math.cos(angle), 0.4, 19.7 * math.sin(angle))
            spokes.append(shapes.box("spoke", centre, (4.6, 5.2, 1.5), "green", (out, (0, 1, 0), aside)))
        shapes.finish(shapes.join(wheel, *spokes), 0)
        wheel.location = shapes.to_blender(place(0.0, right, WHEEL_HEIGHT))[0]


def batteries():
    """four D cells with contacts and springs in the open compartment, and the screws of the missing cover"""
    middle = 42.9  # height of the cells
    upper, lower = CELL_ROWS
    cells = ((upper, 80.9, 137.5, -1), (upper, 141.8, 198.5, -1), (lower, 86.5, 143, 1), (lower, 147.2, 203.4, 1))
    for i, (row, first, last, side) in enumerate(cells):
        plus, minus = (first, last) if side < 0 else (last, first)

        def piece(name, start, end, radius, colour, corners, bevel):
            a, b = place(start, row, middle), place(end, row, middle)
            finish(shapes.cylinder(f"motor_cell{i}_{name}", a, b, radius, colour, corners), bevel)

        piece("black", plus - side * 0.4, minus, 16.7, "black", 40, 1.0)
        piece("copper", plus, plus - side * 17.6, 16.9, "copper", 40, 0.9)
        piece("ends", plus + side * 0.35, minus - side * 0.25, 12.6, "silver", 32, 0.2)
        piece("nub", plus, plus + side * 3.4, 4.8, "silver", 24, 0.7)
    finish(crosswise("motor_divider", [(74, 25), (74, 60.6), (208.5, 60.6), (208.5, 25)], -82.3, -79.9), 0.4)
    finish(box("motor_well_floor", (79.4, 204.6), (-116.8, -45.2), (25, 25.9), "dark"), 0)
    for along in ((94.6, 117.9), (166.1, 189.9)):
        finish(box("motor_window", along, (-43.0, -38.6), (52.4, 62), "black"), 0)
    for along in (75.9, 208.1):
        for row in CELL_ROWS:
            contact = box("motor_contact", (along - 0.35, along + 0.35), (row - 7, row + 7), (34, 54), "silver")
            finish(contact, 0.15, 1)
    for first, last, row in ((76.2, 86.2, lower), (207.8, 198.8, upper)):
        points = []
        for share in np.linspace(0, 1, 78):
            angle = share * 11 * math.pi
            out = (6.3 - 2.6 * share) * (math.cos(angle) * RIGHT + math.sin(angle) * UP)
            points.append(place(first + (last - first) * share, row, middle) + out)
        finish(shapes.tube("motor_spring", points, 0.5, "silver", 6), 0)
    for along in (106.5, 178):
        finish(pin("motor_boss", along, -123.9, 63, 64.1, 3.7, "navy", 28), 0.3)
        finish(pin("motor_screw_hole", along, -123.9, 63.5, 64.27, 2.2, "black", 24), 0)
        finish(pin("motor_screw", along, -123.9, 63.8, 64.45, 1.15, "silver", 16), 0.15)


def lip():
    """lip of the box that runs on below the comb of the frame and closes the gap to the table"""
    # fmt: off
    side_view = [
        (243.2, 42.4), (244.6, 40.5), (248, 39.5), (254, 39.7), (260, 41.5), (264.4, 44.8), (264.9, 43.4),
        (260.4, 39.9), (254, 38.1), (247.5, 37.9), (243.2, 39.0)]
    # fmt: on
    finish(crosswise("motor_lip", side_view, -115.8, -1.0), 0.3)


# ---------------------------------------------------------------- tower for the launch ramp


def tower_web():
    """The tapered navy web that carries the launch ramp: a plate with a rim round its outline, ribs and an opening."""
    # fmt: off
    outline = [
        (173.8, 66.56), (226.6, 66.56), (227.3, 75.2), (269.4, 134.2), (277.1, 158.4), (259.3, 170.4), (246.8, 152.6),
        (250.7, 144.6), (234.0, 121.4), (227.9, 128.2), (217.4, 114.9), (211.6, 107), (197.2, 94.6), (179.4, 78.4),
        (173.8, 74.6)]
    # fmt: on
    left, right, web = -9.0, 13.0, 2.0

    def drawn_in(distance):
        return flat(rounded([(s, y, 0) for s, y in outline], [distance] * len(outline)))

    def plate(name, outlines, at, thickness, colour="navy", bevel=0.25):
        obj = shapes.plate("motor_wedge" + name, outlines, place(0, at, 0), AHEAD, UP, thickness, colour, bevel)
        return flat_faces(obj)

    hole = [(222.2, 117), (228.5, 119.4), (233.6, 118.2), (246.6, 123.6), (250.3, 108.6), (222.9, 104.2)]
    opening = [(221.6, 118.4), (246.9, 124.6), (250.6, 107.6), (222.4, 103.2)]
    plates = [
        plate("", [outline, drawn_in(1.5)], (left + right) / 2, right - left, bevel=0.45),
        plate("_web", [drawn_in(0.8)], web + 0.5, 1.4, bevel=0.2),
        plate("_webL", [drawn_in(1.0), hole], web - 1.2, 1.7, bevel=0.2),
        plate("_opening", [opening], web - 0.55, 0.8, "black", 0),  # only on the left side
    ]
    ribs = (
        ((198.6, 92.4), (219.6, 69.6), "LR"),
        ((203.4, 97.2), (249.4, 107.7), "L"),
        ((250.2, 142.6), (254.6, 116.2), "LR"),
        ((248.6, 152.7), (275.2, 158.2), "LR"),
    )
    for i, (a, b, sides) in enumerate(ribs):
        a, b = np.array(a), np.array(b)
        along = (b - a) / np.linalg.norm(b - a)
        half = np.array([-along[1], along[0]]) * 0.6
        for side in sides:
            at = web + (2.0 if side == "R" else -2.9)
            plates.append(plate(f"_rib{i}{side}", [[a + half, a - half, b - half, b + half]], at, 2.6, bevel=0.3))

    for obj in plates:  # the tower gets narrower towards the top
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        everything = mesh.verts[:] + mesh.edges[:] + mesh.faces[:]
        bend_at = (0, 0, 95 * shapes.SCALE)
        bmesh.ops.bisect_plane(mesh, geom=everything, plane_co=bend_at, plane_no=(0, 0, 1), dist=1e-6)
        points = in_box(shapes.from_blender([vertex.co for vertex in mesh.verts]))
        share = (points[:, 1] - left) / (right - left)
        new_left = np.interp(points[:, 2], [66, 96, 160], [-11.0, -9.0, -8.1])
        new_right = np.interp(points[:, 2], [66, 95, 160], [12.6, 7.2, 7.0])
        aside = new_left + share * (new_right - new_left)
        moved = [place(s, t, y) for s, t, y in zip(points[:, 0], aside, points[:, 2])]
        for vertex, point in zip(mesh.verts, shapes.to_blender(moved)):
            vertex.co = point
        mesh.to_mesh(obj.data)
        mesh.free()
        flat_faces(obj)


def tower():
    """The rest of the tower: the orange tab of the ramp in its notch, on the left the cross piece with a round head and
    a screw, the green roller and the finger lever, on the right the arm that holds the start of the return road."""
    tab = [(229.6, 127.6, 0), (234.1, 122.6, 0), (249.6, 144.2, 0), (244.6, 152.6, 0)]
    obj = crosswise("motor_wedge_tab", flat(tab), -12.2, 12.8, "orange")
    shapes.cut(obj, crosswise("cutter", flat(rounded(tab, [1.4, 1.4, 1.4, -4.0])), -10.8, 11.4, "orange"))
    finish(obj, 0.4)
    slope = 0.612 * AHEAD + 0.791 * UP
    across = np.cross(RIGHT, slope)
    centre = place(234.7, 0.3, 143.9) - across * 6.4
    finish(shapes.box("motor_wedge_hook", centre, (11.6, 11.5, 7.4), "navy", (slope, RIGHT, across)), 0.5)

    # fmt: off
    side_view = [(246.4, 139.3), (249.8, 146.2), (246.8, 152.6), (259.3, 170.4), (271.8, 162.0), (270.3, 139.3)]
    hollow = [(251.4, 141.1), (252.2, 146.4), (249.4, 152.4), (259.7, 167.7), (290, 147.3), (290, 141.1)]
    # fmt: on
    obj = crosswise("motor_tower", side_view, -35.5, -8.3)
    finish(shapes.cut(obj, crosswise("cutter", hollow, -33.7, -9.6)), 0.4)
    tower_head()
    tower_roller()
    # fmt: off
    finger = [
        (200.9, 142.9), (201.2, 144.1), (202.1, 145.2), (203.4, 145.9), (203.9, 146.8), (203.5, 148.1), (203.7, 149.4),
        (205.0, 149.8), (206.3, 149.2), (207.6, 149.0), (211.0, 150.7), (214.6, 152.2), (218.0, 153.2), (243.5, 163.0),
        (248.9, 154.0), (219.5, 146.4), (212.0, 143.0), (205.4, 140.2), (203.9, 139.9), (202.3, 140.6), (201.3, 141.7)]
    arm = [
        (219.4, 113.0), (221.4, 116.4), (222.6, 116.8), (246.0, 122.1), (247.6, 121.5), (250.9, 109.3), (250.0, 108.0),
        (223.6, 100.4), (222.3, 101.1)]
    # fmt: on
    finish(crosswise("motor_tower_finger", finger, -36.9, -26.9), 0.45)
    finish(crosswise("motor_tower_arm", arm, 3.2, 47.6), 0.45)

    # raised panel on the slanted top of the arm
    angle = math.atan2(5.3, 23.4)
    along, up = np.array([math.cos(angle), math.sin(angle)]), np.array([-math.sin(angle), math.cos(angle)])
    rings = []
    for height, inset in ((-0.5, 0), (0.22, 0), (0.3, 0.35)):
        ring = []
        for a, right in ((4, 20), (20, 20), (20, 40.5), (4, 40.5)):
            a += inset if a == 4 else -inset
            right += inset if right == 20 else -inset
            s, y = np.array([222.6, 116.8]) + a * along + height * up
            ring.append(place(s, right, y))
        rings.append(ring)
    points = [point for ring in rings for point in ring]
    faces = [[3, 2, 1, 0], [8, 9, 10, 11]] + shapes.side_faces(3, 4)
    finish(shapes.mesh_object("motor_tower_arm_panel", points, faces, "navy"), 0)


def tower_head():
    """round head of the cross piece with an engraved line and a cross-head screw"""
    # fmt: off
    measured = np.array([
        (194.6, 176.2), (194.9, 178.9), (196.2, 181.2), (198.3, 182.6), (201.0, 183.1), (203.8, 182.6), (206.0, 181.0),
        (207.8, 179.2), (209.6, 178.4), (212.0, 178.4), (215.6, 179.3), (219.6, 180.9), (222.8, 182.2), (225.2, 182.5),
        (228.2, 181.7), (239.0, 178.0), (259.1, 170.45), (250.6, 158.4), (242.6, 161.2), (234.0, 165.0), (226.0, 167.0),
        (220.0, 165.8), (216.0, 164.0), (212.0, 163.0), (207.6, 163.1), (204.0, 163.9), (200.5, 166.2), (197.4, 169.3),
        (195.5, 172.5)])
    line = np.array([
        (228.0, 179.9), (225.2, 180.7), (222.9, 180.4), (219.9, 179.1), (216.0, 177.5), (212.2, 176.5), (209.2, 176.5),
        (206.7, 177.6), (205.0, 179.4), (203.2, 180.7), (201.0, 181.1), (198.9, 180.6), (197.4, 179.4), (196.6, 177.8),
        (196.5, 175.8), (197.2, 173.0), (198.9, 170.3), (201.6, 167.7), (204.7, 165.8), (208.3, 164.9), (209.6, 164.5),
        (209.8, 161.0)])
    # fmt: on
    outline = []
    count = len(measured)
    for i in range(count):  # smooth curve through the measured points, but the corner behind the road stays sharp
        a, b, c, d = measured[i - 1], measured[i], measured[(i + 1) % count], measured[(i + 2) % count]
        for x in (0, 0.33, 0.67) if i < 14 or i > 17 else (0,):
            curve = 2 * b + (c - a) * x + (2 * a - 5 * b + 4 * c - d) * x * x + (3 * b - a - 3 * c + d) * x**3
            outline.append(tuple(0.5 * curve))
    obj = crosswise("motor_tower_head", outline, -35.5, -22.2)
    obj.data.update()
    for vertex in obj.data.vertices:  # its flat inner side leans back a little towards the bottom
        along, right, height = vertex_in_box(vertex)
        if right > -30:
            vertex.co = shapes.to_blender(place(along, -22.2 + 0.06 * (height - 183), height))[0]
    direction = np.gradient(line, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    half = np.c_[-direction[:, 1], direction[:, 0]] * 0.32
    round_real_edges(obj, 0.4)
    shapes.cut(obj, shapes.cylinder("cutter", place(201.7, -37, 176.8), place(201.7, -33.9, 176.8), 3.7, "navy", 40))
    groove = [tuple(point) for point in np.vstack([line - half, (line + half)[::-1]])]
    finish(shapes.cut(obj, crosswise("cutter", groove, -36.5, -34.8)), 0)

    start, end = place(201.7, -33.6, 176.8), place(201.7, -34.9, 176.8)
    screw = shapes.cylinder("motor_tower_screw", start, end, 3.05, "silver", 32)
    shapes.finish(screw, 0.45, 2)
    slots = []
    for angle in (0.35, 0.35 + math.pi / 2):
        cos, sin = math.cos(angle), math.sin(angle)
        axes = (cos * AHEAD + sin * UP, -sin * AHEAD + cos * UP, RIGHT)
        slots.append(shapes.box("cutter", end, (3.7, 0.8, 1.5), "silver", axes))
    finish(shapes.cut(screw, *slots), 0)


def tower_roller():
    """small green roller that lies across"""
    # fmt: off
    profile = [
        (0, -0.35), (6.4, -0.35), (7.0, 0), (7.7, -0.25), (7.9, -0.8), (7.9, -1.7), (7.6, -2.3), (6.4, -2.8),
        (5.6, -3.8), (5.3, -5.4), (5.2, -16.5), (0, -16.5)]
    # fmt: on
    obj = turned("motor_tower_roller", profile, "green", 48)
    points = shapes.from_blender([vertex.co for vertex in obj.data.vertices])
    for vertex, (x, y, z) in zip(obj.data.vertices, points):  # its axis turns from upright to across the lane
        vertex.co = shapes.to_blender(place(222.8 + x, -20.8 + y, 161.3 + z))[0]
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
    mesh.to_mesh(obj.data)
    mesh.free()
    finish(obj, 0)


def build():
    data = shapes.read_data("motor.json")
    left_housing()
    right_housing()
    foot_strips()
    tops(data)
    switch()
    lane_floor(data)
    booster_wheels()
    batteries()
    tower_web()
    tower()
    lip()
