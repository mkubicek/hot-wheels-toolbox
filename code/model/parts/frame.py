"""The navy frame that carries the road (A-shaped legs, column with the top box, two struts, strap, base tray) and the
green stepped supports.

Numbers from  data/bends_parts.json  only the corners of the holders in which the struts end
Started by    build.py

The frame stands askew on the table and has its own axes: along = in the plane of the frame, across = square to it
(towards the motor), height = as everywhere, all in mm. The corners in the tables were read off photos that had been
pulled flat onto these planes.
"""

import math

import bmesh
import bpy
import numpy as np
import shapes

ANGLE = math.radians(56.8)
ALONG = np.array([math.sin(ANGLE), 0, -math.cos(ANGLE)])
ACROSS = np.array([math.cos(ANGLE), 0, math.sin(ANGLE)])
UP = np.array([0, 1.0, 0])
ORIGIN = np.array([-190.0, 0, -165.0])


def place(along, across, height):
    return ORIGIN + along * ALONG + across * ACROSS + height * UP


# ---------------------------------------------------------------- outlines


def area(outline):
    x, y = np.asarray(outline, float).T
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def left_turning(outline):
    """the same outline, running anticlockwise"""
    outline = np.asarray(outline, float)
    return outline if area(outline) > 0 else outline[::-1]


def drawn_in(outline, distance):
    """outline moved inwards by one distance, or by one per edge i -> i + 1; negative = outwards"""
    outline = np.asarray(outline, float)
    count = len(outline)
    distance = np.broadcast_to(np.asarray(distance, float), (count,)).copy()
    if area(outline) < 0:
        outline = outline[::-1]
        distance = np.roll(distance[::-1], -1)
    edges = np.roll(outline, -1, 0) - outline
    edges /= np.linalg.norm(edges, axis=1)[:, None]
    inwards = np.c_[-edges[:, 1], edges[:, 0]]
    result = []
    for i, point in enumerate(outline):
        before, after = edges[i - 1], edges[i]
        if abs(before[0] * after[1] - before[1] * after[0]) < 0.03:  # nearly straight
            result.append(point + inwards[i] * (distance[i] + distance[i - 1]) / 2)
            continue
        a, b = point + inwards[i - 1] * distance[i - 1], point + inwards[i] * distance[i]
        step = np.linalg.solve(np.c_[before, -after], b - a)
        result.append(a + before * step[0])
    return np.array(result)


def round_corners(outline, radius=1.2, steps=3):
    """radius: one number, or a dictionary {corner: radius}, then all others get 0.8"""
    outline = np.asarray(outline, float)
    count = len(outline)
    result = []
    for i, corner in enumerate(outline):
        before, after = outline[i - 1] - corner, outline[(i + 1) % count] - corner
        length_before, length_after = np.linalg.norm(before), np.linalg.norm(after)
        before, after = before / length_before, after / length_after
        half_angle = math.acos(np.clip(before @ after, -1, 1)) / 2
        r = radius.get(i, 0.8) if isinstance(radius, dict) else radius
        if r <= 0 or half_angle > math.pi / 2 - 0.12:
            result.append(corner)
            continue
        size = min(r / math.tan(half_angle), 0.45 * length_before, 0.45 * length_after)
        r = size * math.tan(half_angle)
        inwards = before + after
        inwards /= np.linalg.norm(inwards)
        centre = corner + inwards * r / math.sin(half_angle)
        first, last = corner + before * size - centre, corner + after * size - centre
        turn = math.acos(np.clip(first @ last / r / r, -1, 1))
        for k in range(steps + 1):
            share = k / steps
            arc = first * math.sin((1 - share) * turn) + last * math.sin(share * turn)
            result.append(centre + arc / math.sin(turn))
    return np.array(result)


def spline(a, b, c, d, t):
    """point between b and c on a smooth curve (Catmull-Rom), t from 0 to 1"""
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3)


def smooth_line(points, steps=5):
    points = np.asarray(points, float)
    points = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    result = []
    for i in range(1, len(points) - 2):
        result += [spline(*points[i - 1 : i + 3], t) for t in np.arange(steps) / steps]
    return np.array(result + [points[-2]])


def is_inside(point, outline):
    x, y = point
    a, b = outline, np.roll(outline, -1, 0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    rise = np.where(crosses, b[:, 1] - a[:, 1], 1)
    return bool((crosses & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / rise + a[:, 0])).sum() % 2)


def cut_to(start, end, outline, hole):
    """the part of a line, seen from its middle, that lies inside the outline and outside the hole"""
    start, end = np.array(start, float), np.array(end, float)
    points = [start + (end - start) * share for share in np.linspace(0, 1, 101)]
    good = [is_inside(point, outline) and not is_inside(point, hole) for point in points]
    first = last = 50
    while first > 0 and good[first - 1]:
        first -= 1
    while last < 100 and good[last + 1]:
        last += 1
    return start + (end - start) * first / 100, start + (end - start) * last / 100


# ---------------------------------------------------------------- pieces on a plane


class Plane:
    """Flat working plane with the axes x and y and the depth square to it. All pieces of the frame are drawn on such
    planes. Their names do not matter, because merge() melts them into one object."""

    def __init__(self, origin, x_axis, y_axis):
        self.origin = np.array(origin, float)
        self.x = np.array(x_axis, float)
        self.x /= np.linalg.norm(self.x)
        self.y = np.array(y_axis, float)
        self.y -= self.x * (self.y @ self.x)
        self.y /= np.linalg.norm(self.y)
        self.z = np.cross(self.x, self.y)

    def point(self, x, y, depth=0):
        return self.origin + x * self.x + y * self.y + depth * self.z

    def plate(self, outline, holes, near, far, colour, bevel=0.4):
        """flat plate with holes between two depths"""
        outlines = [np.asarray(points) for points in [outline, *holes]]
        middle = self.point(0, 0, (near + far) / 2)
        return shapes.plate("piece", outlines, middle, self.x, self.y, far - near, colour, bevel)

    def rib(self, start, end, near, far, colour, width=1.5):
        """thin straight wall that stands on the plane"""
        start, end = np.array(start, float), np.array(end, float)
        length = np.linalg.norm(end - start)
        direction = (end - start) / length
        along = direction[0] * self.x + direction[1] * self.y
        centre = self.point(*((start + end) / 2), (near + far) / 2)
        axes = (along, np.cross(self.z, along), self.z)
        return shapes.finish(shapes.box("piece", centre, (length, width, far - near), colour, axes), 0.25, 1)

    def block(self, x, y, depth, colour, bevel=0.5):
        """box, every size as (from, to)"""
        ranges = (x, y, depth)
        centre = self.point(*((first + last) / 2 for first, last in ranges))
        size = [last - first for first, last in ranges]
        obj = shapes.box("piece", centre, size, colour, (self.x, self.y, self.z))
        return shapes.finish(obj, bevel) if bevel else obj

    def wall(self, line, near, far, colour, width=1.5):
        """thin wall that follows a line on the plane"""
        line = np.asarray(line, float)
        direction = np.gradient(line, axis=0)
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        aside = np.c_[-direction[:, 1], direction[:, 0]]
        half, soft = width / 2, min(0.3, width / 4)
        # fmt: off
        profile = [
            (-half, near + soft), (-half, far - soft), (-half + soft, far), (half - soft, far), (half, far - soft),
            (half, near + soft), (half - soft, near), (-half + soft, near)]
        # fmt: on
        rings = [[self.point(*(p + a * out), depth) for out, depth in profile] for p, a in zip(line, aside)]
        return shapes.finish(shapes.skin("piece", rings, colour), 0)

    def cylinder(self, x, y, near, far, radius, colour, bevel):
        obj = shapes.cylinder("piece", self.point(x, y, near), self.point(x, y, far), radius, colour, 20)
        return shapes.finish(obj, bevel)

    def panel(self, outline, holes, cells, near, far, colour, web_at=0, web_holes=(), radius=1.2):
        """Plastic part with a rim of full depth round a thin web, as two plates.

        holes go right through. cells: fields (outline, rim width) that are open down to the web. The rim width can be
        one number per edge. web_at: depth of the middle of the web, web_holes: holes only in the web."""
        inner = [round_corners(hole, radius) for hole in holes]
        inner += [round_corners(drawn_in(cell, rim), max(radius - 0.5, 0.5)) for cell, rim in cells]
        rim = self.plate(round_corners(outline, radius), inner, near, far, colour, 0.45)
        through = [drawn_in(left_turning(hole), -0.8) for hole in holes] + [np.asarray(hole) for hole in web_holes]
        web = self.plate(drawn_in(outline, 0.8), through, web_at - 1.0, web_at + 1.0, colour, 0.1)
        return [rim, web]


def merge(name, pieces, reshape=None, cut_at=()):
    """Melts pieces of one colour into one object.

    reshape: function that moves the points, given as rows (along, across, height). cut_at: heights at which large faces
    are split first, so that they can bend there."""
    mesh = bmesh.new()
    material = pieces[0].data.materials[0]
    for piece in pieces:
        mesh.from_mesh(piece.data)
        data = piece.data
        bpy.data.objects.remove(piece)
        bpy.data.meshes.remove(data)
    for height in cut_at:
        everything = mesh.verts[:] + mesh.edges[:] + mesh.faces[:]
        at = (0, 0, height * shapes.SCALE)
        bmesh.ops.bisect_plane(mesh, geom=everything, plane_co=at, plane_no=(0, 0, 1), dist=1e-6)
    open_edges = [edge for edge in mesh.edges if len(edge.link_faces) == 1]
    bmesh.ops.holes_fill(mesh, edges=open_edges, sides=0)  # hair-thin slits left by the cuts
    if reshape is not None:
        points = shapes.from_blender([vertex.co for vertex in mesh.verts]) - ORIGIN
        moved = reshape(np.c_[points @ ALONG, points @ ACROSS, points[:, 1]])
        points = ORIGIN + moved[:, :1] * ALONG + moved[:, 1:2] * ACROSS + moved[:, 2:] * UP
        for vertex, point in zip(mesh.verts, shapes.to_blender(points)):
            vertex.co = point
    data = bpy.data.meshes.new(name)
    mesh.to_mesh(data)
    mesh.free()
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    shapes.smooth_shading(obj)
    return shapes.even_light(obj, 80)


# ---------------------------------------------------------------- struts: planes, seats


def strut_planes():
    """The two struts lean outwards from the column. x runs up along the strut."""
    up_right, aside_right = 0.605 * ALONG + 0.796 * UP, -0.796 * ALONG + 0.605 * UP
    right = Plane(place(0, -0.9, 0), up_right, aside_right)
    up_left, aside_left = -0.756 * ALONG + 0.655 * UP, 0.655 * ALONG + 0.756 * UP
    up_left = up_left + 0.042 * ACROSS
    left = Plane(place(-104, -0.4, 109) - 149.9 * up_left - 14.25 * aside_left, up_left, aside_left)
    return right, left


def holder(bend):
    """frame of the holder of a bend (see bends.py, build_bracket) in which a strut ends: corners, middle, directions"""
    corners = shapes.read_data("bends_parts.json")[bend]["bracket"]
    a, b, c, d = [np.array(corner, float) for corner in corners]
    along_strut = (c - b) / np.linalg.norm(c - b)
    middle = (a + b + c + d) / 4
    to_wall = (a + d) / 2 - (b + c) / 2
    along_wall = (d - a) / np.linalg.norm(d - a)
    up = np.cross(along_wall, to_wall - along_wall * (to_wall @ along_wall))
    up *= np.sign(up[1]) / np.linalg.norm(up)
    along_strut -= up * (along_strut @ up)
    along_strut /= np.linalg.norm(along_strut)
    outwards = np.cross(up, along_strut)
    outwards *= np.sign(outwards @ to_wall)
    outwards /= np.linalg.norm(outwards)

    def on_top(point):
        return point - up * ((point - middle) @ up)

    return (a, b, c, d), on_top, (along_strut, outwards, up)


def space_for_holder(bend):
    """cutter: the space that the holder needs in the strut"""
    (_, b, c, _), on_top, (along, outwards, up) = holder(bend)
    centre = on_top((b + c) / 2) + outwards * (22 - 0.5) + up * (15 - 12.9)
    return shapes.box("cutter", centre, (70, 44, 30), "navy", (along, outwards, up))


def hooks_in_holder(bend):
    """the two hooks of the strut that stand in the pockets of the holder"""
    (a, b, c, d), on_top, axes = holder(bend)
    hooks = []
    for share in (0.335, 0.66):
        point = on_top((a * (1 - share) + d * share) * 0.44 + (b * (1 - share) + c * share) * 0.56)
        hooks.append(shapes.finish(shapes.box("piece", point - axes[2] * 6.9, (2.9, 5.6, 7), "navy", axes), 0.7))
    return hooks


# ---------------------------------------------------------------- main frame

# fmt: off
FRAME = [
    (-63.4, 161), (-91.5, 161), (-129.3, 31.5), (-129.9, 20.6), (-106, 20.6), (-105, 30), (-71.5, 137), (55.3, 137),
    (84.3, 34), (91.4, 22.8), (91.6, 20.6), (115.5, 20.6), (115.2, 31), (55.5, 230), (55.5, 259), (-11, 259),
    (-37.2, 270), (-37.4, 331), (-29.5, 342.5), (20.6, 342.5), (20.8, 380.3), (-35, 380.8), (-64, 340)]
WINDOW = [(-37.2, 161), (48.8, 161), (30.4, 234.6), (-15.5, 234.6), (-37.2, 242.6)]
TOP_BOX = [(-25, 342.5), (20.6, 342.5), (20.8, 380.3), (-25, 380.7)]
FRAME_CELLS = [  # fields between the rims, and the width of the rim at every edge
    ([(-91.5, 161), (-129.3, 31.5), (-129.9, 20.6), (-106, 20.6), (-105, 30), (-71.5, 137), (55.3, 137), (84.3, 34),
      (91.4, 22.8), (91.6, 20.6), (115.5, 20.6), (115.2, 31), (55.5, 230), (55.5, 259), (30.4, 259), (30.4, 234.6),
      (48.8, 161)], [1.9] * 14 + [0.9, 1.9, 1.9]),
    ([(-37.2, 242.6), (-15.5, 234.6), (30.4, 234.6), (30.4, 259), (-11, 259), (-37.2, 270)],
     [1.9, 1.9, 0.9, 1.9, 1.9, 0]),
    ([(-63.4, 161), (-37.2, 161), (-37.4, 331), (-29.5, 342.5), (-25, 342.5), (-25, 380.7), (-35, 380.8), (-64, 340)],
     [1.9, 1.9, 1.9, 1.9, 0, 1.9, 1.9, 1.9])]
SMALL_WINDOWS = [
    [(36.6, 250.6), (49, 250.6), (49, 256.9), (36.6, 256.9)], [(36, 237.4), (48.9, 237.4), (49.2, 246), (36.3, 246)]]
# the two clip windows of a leg, from its lower left corner
CLIP_WINDOW_ABOVE = [(0, 2), (1.2, 1.9), (1.8, 0), (13, 0), (13.5, 1.9), (14.4, 2), (14.4, 7.3), (0, 7.3)]
CLIP_WINDOW_BELOW = [
    (0, 0), (14.4, 0), (14.4, 5.2), (13.2, 5.4), (13.2, 7), (10.7, 7), (10.7, 5.2), (3.3, 5.2), (3.3, 7), (1.5, 7),
    (1.5, 5.2), (0, 5.2)]
FRAME_RIBS = [
    ((-89.5, 157.3), (-72.5, 136.8)), ((-67.5, 137), (-44.5, 158)), ((-32, 157), (-10.5, 137)),
    ((-4.7, 137), (19.5, 158)), ((30.8, 158), (52.5, 137)), ((59, 137), (76, 160.4)), ((-97.5, 134), (-84.8, 140.2)),
    ((-84.8, 140.2), (-76.8, 125.3)), ((61.8, 128.5), (69.5, 139.9)), ((69.5, 139.9), (84.5, 132)),
    ((51.5, 164), (75, 163.7)), ((47.5, 180.2), (72.5, 169)), ((44.5, 187), (63.5, 207)), ((36, 216.7), (60, 210.9)),
    ((33.6, 222.6), (54.5, 238.6)), ((32.4, 234), (32.4, 257.4)), ((-123.5, 45.6), (-110.5, 52.3)),
    ((-110.5, 52.3), (-102.4, 39.5)), ((-115.3, 74.6), (-101.5, 81.8)), ((-101.5, 81.8), (-92.8, 65.8)),
    ((88.4, 38), (96, 52)), ((96, 52), (109.6, 45.5)), ((80.8, 68), (87.6, 81.5)), ((87.6, 81.5), (100.8, 74.6)),
    ((-128, 29.7), (-104.5, 29.7)), ((87, 29.7), (114.5, 29.7)), ((78.2, 101), (72.5, 88.6)),
    ((-94.2, 99.5), (-87.8, 88.5)), ((-114.4, 74.6), (-100, 74.6)), ((85.4, 74.6), (99.8, 74.6)),
    ((-36.8, 245.6), (-10.5, 258)), ((0.5, 258), (29.6, 236.7)), ((-61.8, 178), (-39, 162.5)),
    ((-61.8, 183), (-39, 212)), ((-61.8, 247.6), (-39, 268.8)), ((-61.8, 240.2), (-39, 219.6)),
    ((-61.8, 297), (-39, 275.5)), ((-61.8, 304), (-39, 326)), ((-62, 338.8), (-38.5, 331.5)),
    ((-50, 356.6), (-31, 341.5)), ((-36.2, 377.5), (-29, 343.5)), ((-24.7, 342), (-24.7, 380)),
    ((10.4, 343), (10.4, 379.6))]
# fmt: on


def leaning(points):
    """the whole frame stands 0.6 mm further back and its upper part leans forward a little"""
    along, across, height = points.T
    return np.c_[along, across - 0.6 + 0.0325 * np.maximum(height - 160, 0), height]


def main_frame():
    """legs, bar, post, cross beam and column with the top box, on which the loop is pushed"""
    front = Plane(place(0, 0, 0), ALONG, UP)
    right, left = strut_planes()
    windows = []
    for x in (-114.4, 85.4):
        for y, window in ((66.7, CLIP_WINDOW_ABOVE), (54, CLIP_WINDOW_BELOW)):
            windows.append([(x + dx, y + dy) for dx, dy in window])

    box_hole = drawn_in(TOP_BOX, [1.9, 1.9, 1.9, 0])
    web_holes = [left_turning(hole) for hole in windows + SMALL_WINDOWS]
    navy, dark = [], []
    for plate in front.panel(FRAME, [WINDOW, box_hole], FRAME_CELLS, -10, 10, "navy", web_holes=web_holes):
        ends = [
            right.block((132.9, 200), (-15.6, 11.3), (-14, 14), "navy", 0),
            left.block((139.6, 200), (2.7, 29.5), (-14, 14), "navy", 0),
        ]
        navy.append(shapes.finish(shapes.cut(plate, *ends), 0))
    outline, hole = drawn_in(FRAME, 0.9), drawn_in(left_turning(WINDOW), -0.9)
    navy += [front.rib(*cut_to(start, end, outline, hole), -3.4, 3.4, "navy") for start, end in FRAME_RIBS]
    navy += [front.cylinder(x, y, -1.6, 0.4, 1.8, "navy", 0.3) for x, y in ((55.6, 153), (-50, 276.5))]

    # latches inside the clip windows of the legs
    dark += [front.plate(drawn_in(window, -0.7), [], 1.6, 2.4, "dark", 0) for window in windows + SMALL_WINDOWS]
    navy += [front.plate(drawn_in(window, -1.7), [], 2.6, 3.8, "navy", 0.3) for window in windows]
    for window in windows:
        ring = [drawn_in(left_turning(window), -0.6)]
        navy.append(front.plate(drawn_in(window, -2.6), ring, 0.5, 3.2, "navy", 0.1))
    for x in (-114.4, 85.4):
        navy.append(front.block((x + 3.2, x + 10.8), (68, 71), (-1.2, 1.7), "navy", 0.35))
        navy.append(front.block((x + 3.8, x + 11.6), (71.8, 72.9), (-0.4, 1.7), "navy", 0.25))

    # sockets round the ends of the struts: a U-shaped wall with a closed back
    sockets = (  # plane, start along the strut, its two sides, end of the two sides, which way is back
        (right, 132.85, -15.7, 11.35, 161.8, 160.5, 1),
        (left, 139.5, 2.6, 29.6, 167.8, 166.5, -1),
    )
    for plane, start, side_a, side_b, end_a, end_b, back in sockets:
        line = [(end_a, side_a), (start, side_a), (start, side_b), (end_b, side_b)]
        line = round_corners(line, {1: 1.6, 2: 1.6}, 4)

        def rectangle(first, last, wider):
            x0, x1, y0, y1 = start + first, start + last, side_a - wider, side_b + wider
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        navy.append(plane.wall(line, *sorted((-10.0 * back, 9.2 * back)), "navy", 1.3))
        navy.append(plane.plate(rectangle(-0.3, 24, 0.2), [], *sorted((5.2 * back, 6.6 * back)), "navy", 0.2))
        dark.append(plane.plate(rectangle(5, 22, -3), [], *sorted((2.1 * back, 2.8 * back)), "dark", 0))

    hanging_tab(navy)
    top_box(front, navy, dark)
    outer_steps(navy)
    hook = [(2.1, 262.5), (6.7, 262.5), (6.7, 272.2), (3.2, 276.4), (2.1, 276.4)]
    side = Plane(place(0, 0, 0), ACROSS, UP)
    navy.append(side.plate(hook, [], 2.4, 12.9, "navy", 0.6))  # stands in the first slot of the upper bend

    merge("frame_main", navy, leaning, (160,))
    hooks = [front.block((-9.6, 4.6), y, (13.6, 16.3), "orange", 0.5) for y in ((348.2, 354.4), (365.4, 371.4))]
    merge("frame_hooks", hooks, leaning)
    merge("frame_dark", dark, leaning, (160,))


def hanging_tab(navy):
    """tab below the bar between the legs"""
    plane = Plane(place(0, 1, 0), ALONG, UP)
    # fmt: off
    outline = [
        (-27.5, 138.2), (-27.5, 122.9), (-19.9, 115.3), (-19.9, 105), (5, 105), (5, 115.3), (12.3, 122.9),
        (12.3, 138.2)]
    upper = [(-27.5, 138.2), (-27.5, 122.9), (-19.9, 115.3), (5, 115.3), (12.3, 122.9), (12.3, 138.2)]
    lower = [(-19.9, 115.3), (-19.9, 105), (5, 105), (5, 115.3)]
    # fmt: on
    cells = [
        round_corners(drawn_in(upper, [1.6, 1.6, 0.8, 1.6, 1.6, -0.3]), 0.8),
        round_corners(drawn_in(lower, [1.6, 1.6, 1.6, 0.8]), 0.8),
    ]
    rim = round_corners(outline, {1: 0.8, 2: 0.6, 3: 1.6, 4: 1.6, 5: 0.6, 6: 0.8})
    navy.append(plane.plate(rim, cells, -6.6, 2.5, "navy", 0.4))
    navy.append(plane.plate(drawn_in(outline, 0.7), [], 0.5, 2.3, "navy", 0.1))
    navy += [plane.cylinder(x, 127.6, 0.1, 1, 1.9, "navy", 0.15) for x in (0.8, -15.6)]


def top_box(front, navy, dark):
    """the box at the top of the column: shoulder plate, stub for the foot of the loop, inner walls"""
    outline = [(-24.1, 342.7), (12, 342.7), (12, 380), (-24.1, 380)]
    hole = drawn_in(outline, 1.9)
    windows = [[(-12.5, y), (6.6, y), (6.6, y + 8.2), (-12.5, y + 8.2)] for y in (347.4, 364.4)]
    navy += [
        front.plate(drawn_in(TOP_BOX, 0.7), [left_turning(hole)], -1, 1, "navy", 0.1),
        front.plate(round_corners(outline, 1.4), [round_corners(hole, 1)], -0.6, 30, "navy", 0.4),
        front.plate(drawn_in(outline, 0.8), windows, 14.4, 15.8, "navy", 0.3),
        front.rib((-23.4, 360.4), (11.4, 360.4), 7.5, 15, "navy"),
        front.plate(drawn_in(outline, 1.2), [], 16.7, 17.5, "navy", 0.2),
        front.plate(drawn_in(outline, 1.2), [], 28.6, 30, "navy", 0.3),
    ]
    dark.append(front.plate(drawn_in(outline, 2.3), [], 16.1, 16.5, "dark", 0))


def outer_steps(navy):
    """thin raised fields on the smooth outer faces, from one point (along, height) to another"""
    faces = (
        ((-63.5, 168), (-64, 334)),
        ((-62, 343), (-37, 378.6)),
        ((-94.5, 150.6), (-101, 128)),
        ((-113.6, 85.3), (-127.8, 36.6)),
        ((101.3, 77.4), (113.6, 36.4)),
        ((57.5, 223.3), (77.6, 156.4)),
        ((-8, 259), (52.5, 259)),
        ((-32, 380.8), (18, 380.4)),
    )
    near, far, corner = -8.6, 4.2, 5.0
    for start, end in faces:
        start, end = np.array(start, float), np.array(end, float)
        length = np.linalg.norm(end - start)
        direction = (end - start) / length
        plane = Plane(place(start[0], 0, start[1]), direction[0] * ALONG + direction[1] * UP, ACROSS)
        outwards = 1 if direction[1] * plane.z @ ALONG - direction[0] * plane.z @ UP > 0 else -1
        # fmt: off
        outline = [
            (0, near), (length, near), (length, far - corner), (length - corner, far), (corner, far), (0, far - corner)]
        # fmt: on
        navy.append(plane.plate(outline, [], *sorted((-0.6 * outwards, 0.3 * outwards)), "navy", 0.12))


# ---------------------------------------------------------------- struts

# fmt: off
# S-shaped holes in the struts, and the lip on one side of them; (along the strut, sideways)
HOLE_RIGHT = [
    (173.4, 0.6), (176, -0.4), (178, -0.5), (179, 0.9), (180.4, 0.1), (185, 0.3), (190, 1), (195, 2.2), (200, 3.4),
    (205, 3.8), (208.5, 3.2), (211.5, 1.2), (213.4, -0.8), (214, -2.6), (213.6, -4.2), (212.6, -2.4), (211, -1.2),
    (208, -0.9), (205, -1.6), (202, -2.9), (198.5, -4.8), (195, -6.2), (191, -7.3), (187, -7.7), (183, -7.4),
    (180, -6.5), (177, -4.7), (175, -2.8), (173.9, -1)]
LIP_RIGHT = [
    (169.4, 6.4), (171.2, 3), (173, -0.8), (175, -3.6), (177.4, -5.7), (180.3, -7.3), (183.5, -8.2), (187, -8.5),
    (191, -8.1), (195.5, -6.9), (199.2, -5.1), (202.6, -3.1), (205.6, -1.9), (208.2, -1.7), (210.6, -2), (212.2, -3.2),
    (213.4, -5.4), (214.6, -4.2), (214.8, -2.4), (214.1, -0.4)]
HOLE_LEFT = [
    (174.2, 19.8), (177.5, 18.6), (180.8, 18.4), (181.5, 19.8), (182.7, 19.1), (189.4, 19.5), (199.4, 21.3),
    (209.4, 23.4), (215.4, 23.6), (221.4, 22.2), (225.2, 19.2), (227.2, 15.2), (226.4, 12.6), (224.4, 14.4),
    (222, 15.8), (218.4, 16.6), (213.4, 15.9), (208.4, 14.1), (203.4, 11.9), (198.4, 9.8), (193.4, 8.5), (188.4, 8.1),
    (184.5, 8.8), (181, 10.7), (178, 13.4), (175.6, 16.8)]
LIP_LEFT = [
    (171, 24.6), (172.6, 20.8), (174.6, 16.6), (177.2, 12.9), (180.4, 10), (184.2, 8.1), (188.4, 7.3), (193.6, 7.7),
    (198.8, 9), (203.8, 11.1), (208.7, 13.3), (213.6, 15.1), (218.2, 15.8), (221.6, 15), (224, 13.4), (226.2, 11.2),
    (227.6, 12.4), (228, 14.8), (227, 17.2)]
RIBS_RIGHT = [
    ((167.6, 9), (170, 5.6)), ((185.5, -8.8), (190.5, -13)), ((196.5, -13), (205.4, -2.2)),
    ((211.8, 2.6), (217.8, 8.8))]
RIBS_LEFT = [((169.4, 27.2), (171.4, 23.8)), ((224.2, 27.2), (248.6, 5))]
# fmt: on


def hole_with_lip(hole, lip):
    """Outline of an S-shaped hole: a smooth curve where it is free, the middle of the lip where the lip covers it."""
    hole = np.array(hole, float)
    count = len(hole)
    points = []
    for i in range(count):
        a, b, c, d = hole[i - 1], hole[i], hole[(i + 1) % count], hole[(i + 2) % count]
        if np.linalg.norm(c - b) < 2:  # a small notch stays sharp
            points.append(b + (c - b) * 0)
        else:
            points += [spline(a, b, c, d, t) for t in (0, 0.33, 0.67)]
    result = []
    for point in points:
        distance = np.linalg.norm(lip - point, axis=1)
        nearest = int(distance.argmin())
        if distance[nearest] < 1.3:
            point = lip[nearest]
        if not result or np.linalg.norm(point - result[-1]) > 0.25:
            result.append(point)
    return [tuple(point) for point in result]


def strut(name, plane, bend, start, end, side_a, side_b, middle, hole, lip, ribs, repeats, slots):
    """Strut from the frame to a bend: a panel with S-shaped holes and ribs. middle: from-to of its middle field.
    repeats: the holes are repeated at these distances. slots: two narrow slots near its lower end."""
    first, last = middle
    outline = [(start, side_a), (end, side_a), (end, side_b), (start, side_b)]
    cells = [
        ([(start, side_a), (first, side_a), (first, side_b), (start, side_b)], [1.9, 0.8, 1.9, 1.9]),
        ([(first, side_a), (last, side_a), (last, side_b), (first, side_b)], [1.9, 0.8, 1.9, 0.8]),
        ([(last, side_a), (end, side_a), (end, side_b), (last, side_b)], [1.9, 1.9, 1.9, 0.8]),
    ]
    shape = hole_with_lip(hole, smooth_line(lip, 4))
    holes = [[(x + shift, y) for x, y in shape] for shift in repeats]
    holes += [[(start + 3.4, y), (start + 15.6, y), (start + 15.6, y + 2.5), (start + 3.4, y + 2.5)] for y in slots]
    web_holes = [left_turning(points) for points in holes]
    pieces = plane.panel(outline, [], cells, -9.8, 9.8, "navy", web_holes=web_holes)
    for shift in repeats:
        line = smooth_line([(x + shift, y) for x, y in lip], 2)
        pieces.append(plane.wall(line, -4.8, 4.8, "navy"))
    for shift in repeats:
        for a, b in ribs:
            if b[0] + shift < last - 1:
                pieces.append(plane.rib((a[0] + shift, a[1]), (b[0] + shift, b[1]), -3.8, 3.8, "navy", 1.4))
    pieces = [shapes.finish(shapes.cut(piece, space_for_holder(bend)), 0) for piece in pieces]
    merge(name, pieces + hooks_in_holder(bend))


def struts():
    right, left = strut_planes()
    # fmt: off
    strut("frame_strut_R", right, "upper", 134, 347, -14.6, 10.4, (163, 330), HOLE_RIGHT, LIP_RIGHT, RIBS_RIGHT,
          repeats=(0, 53.5, 107), slots=(-10.2, 2.3))
    strut("frame_strut_L", left, "lower", 140.6, 322.5, 3.7, 28.8, (167.5, 303), HOLE_LEFT, LIP_LEFT, RIBS_LEFT,
          repeats=(0, 66), slots=(7.9, 20.4))
    # fmt: on


# ---------------------------------------------------------------- strap


def soft_step(x):
    """from 0 to 1 with a soft start and a soft end"""
    x = np.clip(x, 0, 1)
    return x**2 * (3 - 2 * x)


class Strap:
    """Carrying strap between the legs: a channel that is open to the front, with finger grips at the back.
    Its cross-sections are (across, upwards) and change along the strap."""

    # fmt: off
    LINE = np.array([  # (along, height)
        (-100, 78.3), (-82.5, 78.2), (-76.8, 77.3), (-71.8, 74.6), (-62, 62.7), (-57.4, 59.9), (-53, 59.1),
        (-38.2, 58.9), (-8, 58.7), (23.5, 59), (38, 59.2), (43, 60.2), (48.3, 63.6), (57.7, 74.6), (62.4, 77.4),
        (67.9, 78.2), (86, 78.3)])
    # cross walls: place, direction square to the strap there, and whether it stands out at the front as a rounded plate
    CROSS_WALLS = [
        ((-82.5, 78.2), (0, 1), False), ((-71.8, 74.7), (0.735, 0.678), False), ((-62, 62.6), (0.713, 0.701), False),
        ((-54, 59.1), (0, 1), True), ((-38.2, 58.9), (0, 1), False), ((23.5, 59), (0, 1), False),
        ((38.7, 59.2), (0, 1), True), ((48.3, 63.6), (-0.713, 0.701), False), ((57.7, 74.7), (-0.714, 0.7), False),
        ((67.9, 78.2), (0, 1), False)]
    ROUND_PLATE = [
        (-12.6, 0), (-12, 4), (-10.2, 7.5), (-7.6, 10), (-4.5, 11), (-0.5, 11), (3.2, 9.7), (5.3, 7), (5.8, 4),
        (5.8, -3), (5, -6.5), (2.5, -9), (-1.5, -10.4), (-6, -10.8), (-9.2, -9.5), (-11.3, -6.5), (-12.3, -3.2)]
    FLAMES = (  # flame-shaped walls in the middle: (along, height)
        [(11.7, 65.2), (12.7, 63.2), (12.7, 62), (11.6, 61.2), (9.5, 60.6), (5.7, 60.3), (1.1, 61), (-5.4, 62.7),
         (-10.4, 64), (-14.8, 65.3), (-18.5, 66), (-21.8, 66.1), (-25.3, 65.4), (-29, 63.9), (-31.4, 62), (-33.1, 59.9),
         (-33.6, 57.5), (-33, 55.3), (-31.8, 52.8)],
        [(18.9, 65.2), (20.2, 63.8), (20.1, 62.4), (19, 61.4), (18.3, 59.6), (17.7, 56.8), (16.4, 54.4), (13.7, 52.7),
         (11, 52)],
        [(-4, 52), (-6.7, 52.6), (-11.7, 54.5), (-16.6, 56.5), (-20.6, 57.7), (-25.2, 58.4), (-28.5, 58.1), (-30.4, 57),
         (-31.3, 55.1), (-31.8, 52.8)],
        [(19, 61.4), (16.3, 60.5), (13.9, 60.1), (11.4, 60.8)])
    # fmt: on

    def __init__(self):
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.LINE, axis=0), axis=1))]
        fine = np.arange(0, length[-1], 0.5)
        columns = [np.interp(fine, length, column) for column in self.LINE.T]
        for _ in range(2):  # smooth the corners: twice the mean over 15 points
            columns = [
                np.convolve(np.pad(column, 7, mode="reflect", reflect_type="odd"), np.ones(15) / 15, "valid")
                for column in columns
            ]
        line = np.c_[columns].T
        self.line = line[(line[:, 0] > -84.5) & (line[:, 0] < 69.5)][::4]
        direction = np.gradient(self.line, axis=0)
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        self.upwards = np.c_[-direction[:, 1], direction[:, 0]]

    @staticmethod
    def set_back(along):
        """the front edge is set back by up to 5 mm at both ends"""
        return 5 * soft_step((abs(along + 7.6) - 31) / 15)

    @staticmethod
    def front(up, set_back):
        """front edge of the inner walls at a height above the line"""
        return -15.9 + 0.138 * up + 0.0543 * up * up + set_back

    def outline(self, along):
        """cross-section of the channel"""
        s = self.set_back(along)
        thick = soft_step((abs(along + 7.6) - 48) / 12)
        if -54.4 < along < 39.4:  # four waves for the fingers
            r = -2.7 * (1 - 4 * (((along + 54.4) / 23.45) % 1 - 0.5) ** 2)
        else:
            r = -1.6 * soft_step((abs(along + 7.5) - 46.9) / 6)
        # fmt: off
        return [
            (-12 + s, 5.9), (-12.35 + s, 6.4), (-12.35 + s, 7), (-11.7 + s, 7.5 + 0.3 * thick),
            (-8.5 + 0.7 * s, 8.6 + 1.7 * thick), (-4.5 + 0.4 * s, 9.2 + 2.5 * thick), (-1 + 0.2 * s, 9 + 2.3 * thick),
            (1.6 + 0.6 * r, 8.2 + 1.6 * thick), (3.4 + r, 6.8 + 0.8 * thick), (4.2 + r, 4.8), (4.2 + r, -2.5),
            (3.4 + r, -5), (1.5 + 0.6 * r, -7), (-1.5, -8.1), (-5 + 0.3 * s, -8.5), (-9.5 + 0.7 * s, -8),
            (-14.1 + s, -6.9), (-14.6 + s, -6.4), (-14.6 + s, -5.8), (-14.1 + s, -5.3), (-9.5 + 0.85 * s, -6.3),
            (-6.6 + 0.75 * s, -6), (-6 + 0.75 * s, -5.2), (-6 + 0.75 * s, 5.6), (-6.8 + 0.75 * s, 6.6),
            (-9 + 0.85 * s, 6.5)]
        # fmt: on

    def spine(self, along):
        """cross-section of the rib in the middle of the channel"""
        s = self.set_back(along)
        edge, floor = self.front(0, s) + 0.1, -5 + 0.75 * s
        return [(edge + 0.3, -0.75), (edge, -0.45), (edge, 0.45), (edge + 0.3, 0.75), (floor, 0.75), (floor, -0.75)]

    def sweep(self, section, first=0, last=None, to_left_leg=True, to_right_leg=True):
        """a cross-section pulled along the strap, up to the inner faces of the legs"""
        rings = []
        for (x, y), up in zip(self.line[first:last], self.upwards[first:last]):
            rings.append([(x + up[0] * rise, across, y + up[1] * rise) for across, rise in section(x)])
        if to_left_leg:
            ring = [(across, self.line[0, 1] + rise) for across, rise in section(-88.0)]
            rings.insert(0, [(-106.1 + (y - 30) * 0.3131, across, y) for across, y in ring])
        if to_right_leg:
            ring = [(across, self.line[-1, 1] + rise) for across, rise in section(72.0)]
            rings.append([(85.4 - (y - 34) * 0.2816, across, y) for across, y in ring])
        rings = [[place(*point) for point in ring] for ring in rings]
        return shapes.finish(shapes.skin("piece", rings, "navy"), 0)

    def nearest(self, along):
        return int(np.argmin(abs(self.line[:, 0] - along)))

    def build(self):
        pieces = [
            self.sweep(self.outline),
            self.sweep(self.spine, 0, self.nearest(-38.2) + 1, to_right_leg=False),
            self.sweep(self.spine, self.nearest(23.5), None, to_left_leg=False),
        ]
        for (along, height), (x, y), stands_out in self.CROSS_WALLS:
            plane = Plane(place(along, 0, height), ACROSS, x * ALONG + y * UP)
            if stands_out:
                pieces.append(plane.plate(self.ROUND_PLATE, [], -1.15, 1.15, "navy", 0.7))
                continue
            s = self.set_back(along)
            outline = [(self.front(up, s) + 0.15, up) for up in np.linspace(-6, 6.6, 8)]
            outline += [(-5 + 0.75 * s, 6.6), (-5 + 0.75 * s, -6)]
            pieces.append(plane.plate(outline, [], -0.8, 0.8, "navy", 0.3))
        for flame in self.FLAMES:
            line = smooth_line(flame, 2)
            direction = np.gradient(line, axis=0)
            direction /= np.linalg.norm(direction, axis=1)[:, None]
            aside = np.c_[-direction[:, 1], direction[:, 0]]
            rings = []
            for (x, y), out in zip(line, aside):
                edge = self.front(y - 59, 0) + 0.1
                left_side = ((-0.65, -5), (-0.65, edge + 0.3), (-0.35, edge))
                profile = (*left_side, (0.35, edge), (0.65, edge + 0.3), (0.65, -5))
                rings.append([place(x + out[0] * wide, across, y + out[1] * wide) for wide, across in profile])
            pieces.append(shapes.finish(shapes.skin("piece", rings, "navy"), 0))
        merge("frame_strap", pieces)


# ---------------------------------------------------------------- base tray


def base_tray():
    """tray on the table between the frame and the motor, with two clip boxes and the comb of the hinge"""
    depth = 16.4
    tray = Plane(place(0, 0, 69.3 - depth / 2), ALONG, ACROSS - 0.034 * UP)  # depth counts downwards
    # fmt: off
    outline = [
        (-118, 10.4), (-91.5, 10.4), (-91.5, 48.2), (27.5, 48.2), (76.5, 10.4), (103.6, 10.4), (106, 13), (105, 21.4),
        (7, 102.6), (-10.4, 102.6), (-10.4, 128.4), (-37.6, 128.4), (-37.6, 93), (-17, 75), (-91.5, 75), (-91.5, 128.4),
        (-120, 128.4), (-120, 104), (-118, 103)]
    rim, thin = 1.9, 0.85
    cells = [
        ([(-118, 10.4), (-91.5, 10.4), (-91.5, 103), (-118, 103)], [rim, rim, thin, rim]),
        ([(-91.5, 48.2), (27.5, 48.2), (32.8, 49.4), (5, 75), (-91.5, 75)], [rim, 1.4, thin, rim, thin]),
        ([(5, 75), (32.8, 49.4), (76.5, 10.4), (103.6, 10.4), (106, 13), (105, 21.4), (7, 102.6), (5, 102.6)],
         [thin, 1.4, rim, rim, rim, rim, rim, thin]),
        ([(-17, 75), (5, 75), (5, 102.6), (-37.6, 102.6), (-37.6, 93)], [rim, thin, thin, rim, rim]),
        ([(-37.6, 102.6), (-10.4, 102.6), (-10.4, 128.4), (-37.6, 128.4)], [thin, rim, rim, rim]),
        ([(-120, 103), (-91.5, 103), (-91.5, 128.4), (-120, 128.4)], [thin, rim, rim, rim])]
    ribs = [
        ((-117, 12), (-95, 29)), ((-93.5, 36.5), (-116.5, 56)), ((-116.5, 59.5), (-93, 78.3)),
        ((-93.5, 86.5), (-114, 102.6)), ((-90, 73), (-70.5, 49.8)), ((-68, 49.8), (-46.5, 73.5)),
        ((-41, 73.5), (-23, 49.8)), ((-14.5, 49.8), (4.5, 73.5)), ((10, 71), (37.5, 76.6)), ((41.8, 43), (42.6, 72)),
        ((47, 38.6), (73.5, 46.5)), ((77.2, 12), (78.5, 42))]
    # fmt: on
    top = -depth / 2
    navy = tray.panel(outline, [], cells, top, -top, "navy", web_at=-1, radius=1.0)
    navy += [tray.rib(start, end, top + 0.9, 3, "navy") for start, end in ribs]

    # two clip boxes with a high floor
    dark = []

    def rectangle(x0, x1, y0, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    for first, last, slots in ((-118.6, -92.9, (-113.4, -100.1)), (-36.2, -11.8, (-34, -20.5))):
        holes = [rectangle(x, x + 3, 112, 124.2) for x in slots]
        navy.append(tray.plate(rectangle(first, last, 103.6, 127.2), holes, top + 3.6, top + 5.4, "navy", 0.3))
        dark.append(tray.plate(rectangle(first + 1, last - 1, 105, 125), [], top + 5.6, top + 5.95, "dark", 0))
        ring = round_corners(rectangle(first + 2, last - 2, 105.4, 125.4), 1)
        inner = round_corners(rectangle(first + 3, last - 3, 106.4, 124.4), 0.7)
        navy.append(tray.plate(ring, [inner], top + 0.5, top + 4, "navy", 0.25))
    navy += [
        tray.block((-92.5, -36.6), (104.4, 130.8), (top + 0.6, -top + 3), "navy"),
        tray.block((-119.4, -9.6), (127.4, 131), (top + 0.6, -top), "navy"),
        tray.block((-84, -75.5), (108.5, 119.5), (top + 0.25, 0), "navy", 0.2),
    ]

    # the comb: 20 fins that turn between the ears of the motor box
    side = Plane(place(0, 0, 0), ACROSS, UP)

    def arc(radius, end, steps):
        """round the axis of the hinge"""
        return [(137.4 + radius * math.sin(q), 51.4 + radius * math.cos(q)) for q in np.linspace(0, end, steps)]

    fin = [(129.6, 47.5), (129.6, 64.3), (133, 64.5), *arc(13.1, 1.72, 12), (146, 47.5)]
    core = [(129.6, 48), (129.6, 57), *arc(6.4, 1.8, 6), (141, 48)]
    for x, width in [(-117.8, 3.2)] + [(-111.7 + 5.62 * i, 2.2) for i in range(18)] + [(-10.8, 2.6)]:
        navy.append(side.plate(fin, [], -(x + width / 2), -(x - width / 2), "navy", 0.3))
    navy.append(side.plate(core, [], 10.8, 117.8, "navy", 0.3))
    front = Plane(place(0, 0, 0), ALONG, UP)
    navy.append(front.block((-117.8, -10.8), (59.2, 61), (139.6, 141.4), "navy", 0.3))
    merge("frame_base_dark", dark)
    merge("frame_base", navy)


# ---------------------------------------------------------------- green supports


def slanted_block(along, across, low, high, bevel=0.5):
    """green block; low and high are its heights, a number or a function of along"""
    (a0, a1), (b0, b1) = along, across
    rings = []
    for height in (low, high):
        at = height if callable(height) else lambda a, height=height: height
        rings.append([place(a, b, at(a)) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
    faces = [[0, 1, 2, 3], [4, 5, 6, 7]] + shapes.side_faces(2, 4)
    return shapes.finish(shapes.mesh_object("piece", rings[0] + rings[1], faces, "green"), bevel)


def support_ramp():
    """tray from the post to the ramp of the third jump, open on top"""
    depth = 18.0
    tray = Plane(place(0, 0, 256.4 - depth / 2), ALONG, ACROSS + 0.047 * UP)  # depth counts downwards
    # fmt: off
    steps = [
        (78.2, 117), (72.5, 107.8), (62, 97.4), (64, 85.8), (47.8, 76.4), (53.4, 57.2), (34.2, 44.2), (38.4, 33),
        (32.3, 21), (32.3, 11)]
    other_side = [(57, 11), (57, 18.6), (65, 24.6), (61, 36.4), (80.1, 41.8), (76.1, 66.2), (101.9, 84.2)]
    ribs = [
        ((36.5, 26.3), (57.5, 18.8)), ((38, 33.4), (61.5, 34)), ((52.8, 53.4), (64.8, 38.5)),
        ((53.5, 60.4), (76.5, 61.4)), ((57.5, 80), (76.6, 67)), ((63, 93.6), (100, 94)), ((79.5, 116.5), (96, 94.6))]
    # fmt: on
    outline = [*other_side, (101.4, 121.5), (78.2, 121.5), *steps]
    cell = [*other_side, (101.4, 120), (78.2, 120), *steps]
    pieces = tray.panel(outline, [], [(cell, 1.9)], -depth / 2, depth / 2 - 2.8, "green", web_at=1, radius=0.7)
    pieces += [tray.rib(start, end, -depth / 2 + 3.2, 3, "green") for start, end in ribs]

    def top(along):
        return 267.2 + 0.046 * (along - 81.6)

    def just_below_top(along):
        return top(along) - 0.2

    front = Plane(place(0, 0, 0), ALONG, UP)
    pieces += [
        slanted_block((53.6, 101.2), (119.8, 137.6), 251, 260.2),
        slanted_block((53.6, 101.2), (137, 145.2), 256, 260.2),
        slanted_block((75.8, 101.2), (119.8, 145.2), 249.6, 257),
        slanted_block((53.9, 75.5), (119.8, 144.9), 259, top),
        slanted_block((74.8, 100.9), (140.7, 144.9), 259.2, just_below_top),
        slanted_block((74.8, 93), (119.9, 121.7), 259.2, just_below_top),
        front.block((34.5, 54.5), (242, 254), (4.5, 14), "green"),
        front.block((37.9, 47.8), (242.9, 245.7), (-1.2, 6), "green", 0.4),
        front.block((37.6, 48.2), (250.9, 253.8), (-1.2, 6), "green", 0.4),
    ]
    merge("frame_support_ramp", pieces)


def support_lower():
    """leg under the lower bend, with pockets on both sides; its foot gets wider and stands slightly askew"""
    plane = Plane(place(0, 120.5, 0), ALONG, UP)
    # fmt: off
    right_side = [
        (-72.1, 66), (-71.5, 107.5), (-69, 121.4), (-90.8, 131), (-91.5, 149.6), (-103.8, 155.6), (-104.8, 170),
        (-113.8, 177.4), (-112.4, 192.5), (-123.4, 197)]
    top = [(-98.2, 210.6), (-89.9, 205.6), (-90.7, 187.8), (-79.6, 181), (-79, 169.6)]
    left_side = [(-51, 142.6), (-39.8, 126.4), (-44.8, 109.4), (-44.6, 80), (-43.4, 66)]
    outline = [*right_side, (-124, 217.9), (-99, 217.9), *top, (-47, 169.6), (-47, 148.6), *left_side]
    cell = [*right_side, (-124, 217.7), (-98.9, 217.7), *top, (-79, 149.2), (-51, 149.2), *left_side]
    hole = [(-77.3, 151), (-48.8, 151), (-48.8, 167.8), (-77.3, 167.8)]
    ribs = [
        ((-70.5, 75.5), (-46, 88)), ((-70.5, 101.5), (-46, 96.5)), ((-68.5, 117), (-42.5, 126)),
        ((-89.8, 141), (-52, 134)), ((-92, 151), (-80.5, 165)), ((-104, 171.5), (-81, 172.5)),
        ((-112, 185.5), (-91.8, 185.5)), ((-115.5, 197.5), (-100, 211))]
    # fmt: on

    def with_foot(points):
        along, across, height = points.T
        near = across < 121
        wider = np.where(near, -1, 1) * np.clip((82 - height) / 14, 0, 1) * np.where(near, 4.2, 2.2)
        return np.c_[along, across + wider + 0.02 * (height - 100), height]

    pieces = plane.panel(outline, [hole], [(cell, 1.8)], -8, 8, "green", radius=0.8)
    pieces += [plane.rib(start, end, -4, 4, "green") for start, end in ribs]
    pieces.append(plane.block((-108.2, -105.2), (216, 231), (-7.4, 1.8), "green", 0.6))
    merge("frame_support_lower", pieces, with_foot, (82,))


def support_loop():
    """tall stepped column under the green end of the loop"""
    plane = Plane(place(0, 180.8, 0), ALONG, UP)
    # fmt: off
    outline = [
        (-71.4, 151), (-70.9, 179), (-66, 193.6), (-76.2, 225.6), (-60, 233.6), (-60, 257.3), (-45.6, 258.7),
        (-43, 279.6), (-32.3, 271.8), (-23, 290.2), (-15.4, 277.6), (6, 276.8), (6, 258), (-5, 251.9), (-11.5, 257.8),
        (-15.4, 251.9), (-26, 255), (-25.9, 235.4), (-38.2, 233.5), (-36.2, 216), (-46.7, 210.2), (-39.7, 192.8),
        (-46.9, 179), (-47, 151)]
    ribs = [
        ((-58.8, 232), (-46, 212)), ((-64.4, 199), (-43.5, 202.8)), ((-69, 183.6), (-47.5, 174.6)),
        ((-61.5, 156.4), (-48.5, 165.4)), ((-58.4, 242.5), (-27.2, 247.6)), ((-30.4, 275), (-16, 254.5))]
    # fmt: on

    def bent_back(points):
        """below 179 mm it runs back to the leg"""
        along, across, height = points.T
        return np.c_[along, across - 0.43 * np.maximum(179 - height, 0), height]

    pieces = plane.panel(outline, [], [(outline, [1.8] * 11 + [0.7] + [1.8] * 12)], -9.5, 9.5, "green", radius=0.8)
    pieces += [plane.rib(start, end, -4.4, 4.4, "green") for start, end in ribs]
    pieces.append(plane.block((-15.4, 4.4), (276.3, 290), (-13, 10.6), "green", 0.6))
    merge("frame_support_loop", pieces, bent_back, (179,))


def support_branch():
    """branch from that column to the ramp of the third jump, turned by 37.5 degrees"""
    cos, sin = math.cos(math.radians(37.5)), math.sin(math.radians(37.5))
    origin = place(6, 190.2, 0) - 9.5 * (sin * ALONG + cos * ACROSS)
    plane = Plane(origin, cos * ALONG - sin * ACROSS, UP)

    def on_plane(points):
        """(along, height) in the axes of the frame -> on the turned plane"""
        return [((along - 6) / cos, height) for along, height in points]

    # fmt: off
    outline = on_plane([
        (4.8, 276.8), (6, 276.8), (13.9, 281.2), (21.7, 265.8), (30.1, 269.6), (37.9, 254.2), (47.1, 256.2),
        (50.9, 250.4), (73.3, 251.4), (73.4, 236.6), (51.3, 226), (43.8, 233.5), (34.1, 227.9), (23.4, 243.8),
        (16.8, 239.8), (6.2, 258), (4.8, 258)])
    ribs = [
        ((12, 251.5), (31, 262)), ((37.8, 256.4), (29.8, 236.5)), ((48.8, 253.4), (43.6, 234)),
        ((54, 250), (61.5, 232.5)), ((71.5, 249.5), (64.5, 234))]
    # fmt: on
    pieces = plane.panel(outline, [], [(outline, 1.8)], -9.5, 9.5, "green", radius=0.8)
    pieces += [plane.rib(*on_plane(rib), -4.4, 4.4, "green") for rib in ribs]
    # its end: a box square to the frame, right under the ramp; (along, across)
    end = [(53.4, 122.3), (73.6, 122.1), (73.5, 138.2), (72.6, 138.8), (66.5, 131), (53.4, 141)]
    points = [place(a, b, 227.4 + 0.39 * (a - 53.4)) for a, b in end] + [place(a, b, 251.4) for a, b in end]
    faces = shapes.end_faces(2, len(end)) + shapes.side_faces(2, len(end))
    pieces.append(shapes.finish(shapes.mesh_object("piece", points, faces, "green"), 0.6))
    merge("frame_support_branch", pieces)


def support_arm():
    """arm between the leg and the column: a box beam, drawn from the side as (across, height)"""
    plane = Plane(place(0, 0, 0), ACROSS, UP)
    # fmt: off
    outline = [
        (122, 149), (122, 170), (127, 173.4), (144, 177), (171, 189), (172.5, 190), (184, 184), (184, 170),
        (173.5, 150.4), (170, 149.6), (134, 144.6), (122, 143.4)]
    # fmt: on
    outline = round_corners(outline, 1.0)
    pieces = [plane.plate(outline, [], *depth, "green", 0.5) for depth in ((68.9, 70.5), (48.2, 50))]
    top = [(121.5, 169.9), (127, 173), (144, 176.6), (171, 188.6), (176, 191)]
    bottom = [(121.5, 143.8), (134, 145), (170, 150), (174, 151)]
    pieces += [plane.wall(line, 48.4, 70.3, "green", 1.6) for line in (top, bottom)]
    merge("frame_support_arm", pieces)


def build():
    main_frame()
    struts()
    Strap().build()
    base_tray()
    support_ramp()
    support_lower()
    support_loop()
    support_branch()
    support_arm()
