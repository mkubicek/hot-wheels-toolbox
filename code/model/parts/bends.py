"""The two light blue bends with their green ends: upper bend with the ramp of the third jump, lower bend with the exit.

Numbers from  data/bends_shape.json  cross-section of the road about every 4 mm
              data/bends_parts.json  joints, slots, boxes, clips and raised lines
Started by    build.py

Every bend is made of five pieces that are pushed into each other. A place on the road is given as (length along the
road, sideways from its middle, height above the surface) in mm. The outer wall is on the left (negative sideways).
"""

import math

import numpy as np
import shapes

WALL, FLOOR, SLEEVE = 1.4, 1.4, 1.5  # thickness of the walls, of the road and of the sleeves at the joints
THROUGH = [(-20, 0), (-0.36, 0), (0.02, 0.38), (3, 0.38)]  # cut through the road: (height, growth), with a small bevel

# The navy beam below the start of the upper bend: direction in the table plane and a point on it.
BEAM_ALONG, BEAM_ORIGIN = np.array([0.8368, 0, -0.5476]), np.array([-190.0, 0, -165.0])


def unit(vector):
    return np.asarray(vector, float) / np.linalg.norm(vector)


# ---------------------------------------------------------------- the road


class Section:
    """Cross-section of the road at one length: a point in the middle of the road, its three directions and the
    corners of the shell as 2D points (sideways, upwards)."""

    def place(self, sideways, height):
        return self.road + self.right * sideways + self.up * height


class Road:
    """The measured cross-sections of one bend, filled in between."""

    def __init__(self, table):
        self.lengths = np.array(table["length"])
        self.names = [name for name in table if name != "length"]
        columns = [np.array(table[name]).reshape(len(self.lengths), -1) for name in self.names]
        self.first = np.cumsum([0] + [column.shape[1] for column in columns])
        self.columns = np.hstack(columns)

    def section(self, length):
        values = np.array([np.interp(length, self.lengths, column) for column in self.columns.T])
        result = Section()
        for i, name in enumerate(self.names):
            setattr(result, name, values[self.first[i] : self.first[i + 1]])
        for name in ("ahead", "up", "right"):
            setattr(result, name, unit(getattr(result, name)))
        # beyond the ends the road goes straight on
        result.road = result.road + result.ahead * (length - min(max(length, 0), self.lengths[-1]))
        result.floor_left, result.floor_right = result.floor_left[0], result.floor_right[0]
        return result

    def place(self, length, sideways, height):
        return self.section(length).place(sideways, height)

    def on_outer_wall(self, length, share):
        """point on the outside of the outer wall (share 0 = bottom, 1 = rim) and the direction away from the wall"""
        section = self.section(length)
        bottom = lower_corner(section)
        rise = unit(section.outer_rim_outside - bottom)
        away = np.array([-rise[1], rise[0]])
        point = bottom + rise * (share * np.linalg.norm(section.outer_rim_outside - bottom))
        return section.place(*point), section.right * away[0] + section.up * away[1]


def lower_corner(section):
    """where the outside of the outer wall meets the bottom, kept close to the road surface"""
    bottom, rim = section.outer_bottom.copy(), section.outer_rim_outside
    height = min(max(bottom[1], -FLOOR), 1.2)
    slope = (rim[0] - bottom[0]) / (rim[1] - bottom[1])
    return np.array([bottom[0] + (height - bottom[1]) * slope, height])


def outside(section):
    """The outside of the shell: outer rim, outer lower corner, two corners of the bottom, inner rim."""
    corner = lower_corner(section)
    rise = unit(section.inner_rim - np.array([section.floor_right, 0.0]))
    rim = section.inner_rim_outside
    bottom_left = np.array([corner[0] + (corner[1] + FLOOR) * 0.9 + 0.8, -FLOOR])
    return [section.outer_rim_outside, corner, bottom_left, rim - rise * (rim[1] + FLOOR) / rise[1], rim]


# ---------------------------------------------------------------- 2D outlines


def round_corners(corners, sizes):
    """Closed outline with rounded corners. sizes: (radius, number of points) for every corner."""
    count = len(corners)
    outline = []
    for i, (corner, (radius, points)) in enumerate(zip(corners, sizes)):
        corner = np.asarray(corner, float)
        before = np.asarray(corners[i - 1], float) - corner
        after = np.asarray(corners[(i + 1) % count], float) - corner
        length_before, length_after = np.linalg.norm(before), np.linalg.norm(after)
        size = min(radius, 0.45 * length_before, 0.45 * length_after)
        if size < 1e-6:
            outline += [corner] * points
        elif points == 1:
            outline += [corner]
        else:
            a, b = corner + before / length_before * size, corner + after / length_after * size
            for s in np.linspace(0, 1, points):
                outline.append(a * (1 - s) ** 2 + 2 * corner * s * (1 - s) + b * s * s)
    return outline


def moved_outwards(line, distance):
    """Open line moved sideways, away from the road when it runs round the outside from the left to the right rim."""
    line = [np.asarray(point, float) for point in line]
    normals = [unit((step[1], -step[0])) for step in (b - a for a, b in zip(line[:-1], line[1:]))]
    moved = []
    for i, point in enumerate(line):
        before, after = normals[max(i - 1, 0)], normals[min(i, len(normals) - 1)]
        moved.append(point + (before + after) / (1 + before @ after) * distance)
    return moved


def drawn_in(outline, distance):
    """Closed outline made smaller by distance on all sides, the edges stay parallel. Negative = larger."""
    outline = np.array(outline, float)
    edges = np.roll(outline, -1, 0) - outline
    area = np.sum(outline[:, 0] * np.roll(outline[:, 1], -1) - outline[:, 1] * np.roll(outline[:, 0], -1))
    inwards = np.c_[-edges[:, 1], edges[:, 0]] / np.linalg.norm(edges, axis=1)[:, None] * np.sign(area)
    before = np.roll(inwards, 1, 0)
    return outline + (inwards + before) / (1 + np.sum(inwards * before, 1))[:, None] * distance


def shell_outline(section, outer_wing=(0, 0), inner_wing=(0, 0), lowered=0.0, shrink=0.0):
    """Cross-section of a road piece: floor and both walls. It always has 37 points, so it can be made into a skin.

    outer_wing, inner_wing: (width, rise) of the arrow-shaped wings on the rims. lowered: the rims are this much lower,
    for the rounded ends of the walls. shrink: drawn in by this much, for the soft edge at the ends of a piece."""
    outer_top, outer_low, low_left, low_right, inner_top = outside(section)
    outer_rise, inner_rise = unit(outer_top - outer_low), unit(inner_top - low_right)
    outer_in, inner_in = section.outer_rim - outer_rise * lowered, section.inner_rim - inner_rise * lowered
    outer_top, inner_top = outer_top - outer_rise * lowered, inner_top - inner_rise * lowered
    floor = [(section.floor_left, 0), (section.floor_right, 0)]
    corners = [outer_top, outer_in, *floor, inner_in, inner_top, low_right, low_left, outer_low]
    corners = drawn_in(corners, shrink)
    outer_top, inner_top = corners[0], corners[5]

    def wing(top, rise, side, width, lift):
        """five points of the wing and three points that replace the rounded rim next to it"""
        below = top - rise * 1.5
        if width <= 0.05:
            return [below] * 5, None
        tip = np.array([side * width, lift])
        points = round_corners([below, below + tip, top + tip, top], [(0, 1), (0.55, 2), (0.55, 2), (0, 1)])[:5]
        return points, [top + unit(tip) * 0.02] + [top - unit(tip) * 0.3] * 2

    left_wing, left_rim = wing(outer_top, outer_rise, -1, *outer_wing)
    right_wing, right_rim = wing(inner_top, inner_rise, 1, *inner_wing)
    rim = (0.5 - shrink, 3)
    sizes = [rim, rim, (2.6 + shrink, 5), (1.0 + shrink, 3), rim, rim, (0.8 - shrink, 2), (1.2 - shrink, 2), rim]
    points = round_corners(corners, sizes)
    if left_rim is not None:
        points[0:3] = left_rim
    if right_rim is not None:
        points[17:20] = right_rim[::-1]
    return points[:20] + right_wing[::-1] + points[20:] + left_wing


ROAD_SIDE = (3, 16)  # the points of shell_outline() that lie on the side of the road


# ---------------------------------------------------------------- solids


def facing_out(obj):
    """All faces look outwards (the volume is positive). Otherwise a cut would add material instead of removing it."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    points = np.array([vertex.co[:] for vertex in mesh.vertices])
    faces = np.array([triangle.vertices[:] for triangle in mesh.loop_triangles])
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    if np.sum(a * np.cross(b, c)) < 0:
        mesh.flip_normals()
    return obj


def strip_between(outline, first, last):
    """Triangles that fill a thin U-shaped outline: the points first..last lie on one side, all others opposite."""
    outline = np.array(outline)
    count = len(outline)
    one_side = list(range(first, last + 1))
    other_side = [(first - 1 - j) % count for j in range(count - len(one_side))]
    i = j = 0
    triangles = []
    while i < len(one_side) - 1 or j < len(other_side) - 1:
        # always the shorter of the two possible cross lines
        step_i = step_j = 1e9
        if i < len(one_side) - 1:
            step_i = np.linalg.norm(outline[one_side[i + 1]] - outline[other_side[j]])
        if j < len(other_side) - 1:
            step_j = np.linalg.norm(outline[one_side[i]] - outline[other_side[j + 1]])
        if step_i <= step_j:
            triangles.append([one_side[i], one_side[i + 1], other_side[j]])
            i += 1
        else:
            triangles.append([one_side[i], other_side[j + 1], other_side[j]])
            j += 1
    return triangles


def solid(name, rings, colour, side=None):
    """Closed body over a row of rings. side: (first, last) point of one side, if the rings are U-shaped."""
    count, corners = len(rings), len(rings[0])
    faces = shapes.side_faces(count, corners)
    if side:
        faces += [triangle[::-1] for triangle in strip_between(rings[0], *side)]
        faces += [[(count - 1) * corners + j for j in triangle] for triangle in strip_between(rings[-1], *side)]
    else:
        faces += shapes.end_faces(count, corners)
    return facing_out(shapes.mesh_object(name, [point for ring in rings for point in ring], faces, colour))


def finish(obj, bevel=0.0):
    return shapes.even_light(shapes.finish(obj, bevel), 70)


def block(road, corners, levels, radii=(1.8,) * 4, name="cutter", colour="dark"):
    """Block over a four-sided patch of the road. corners: four times (length, sideways), rounded by radii.
    levels: (height, growth) from bottom to top, growth makes the patch larger at that height."""
    patch = round_corners(corners, [(radius, 5 if radius else 1) for radius in radii])
    count, layers = len(patch), len(levels)
    points = [road.place(*corner, height) for height, growth in levels for corner in drawn_in(patch, -growth)]
    faces = [list(range(count))[::-1], list(range(count * (layers - 1), count * layers))]
    return facing_out(shapes.mesh_object(name, points, faces + shapes.side_faces(layers, count), colour))


def raised_line(name, points, normals, colour, closed=False, half_width=0.38, height=0.24):
    """Fine ridge along points on a surface with the given normals."""
    points, normals = np.array(points, float), np.array(normals, float)
    count = len(points)
    rings = []
    for i in range(count):
        before = points[i] - points[i - 1] if i or closed else points[1] - points[0]
        after = points[(i + 1) % count] - points[i] if i < count - 1 or closed else before
        before, after = unit(before), unit(after)
        along = unit(before + after)
        side = np.cross(along, normals[i]) / max(0.35, abs(along @ before))
        rings.append(
            [
                points[i] - side * half_width - normals[i] * 0.3,
                points[i] - side * half_width * 0.75 + normals[i] * height * 0.6,
                points[i] + normals[i] * height,
                points[i] + side * half_width * 0.75 + normals[i] * height * 0.6,
                points[i] + side * half_width - normals[i] * 0.3,
            ]
        )
    faces = shapes.side_faces(count, 5, closed)
    if not closed:
        faces += shapes.end_faces(count, 5)
    ridge = facing_out(shapes.mesh_object(name, [point for ring in rings for point in ring], faces, colour))
    return shapes.finish(ridge, 0)


def with_steps(line, step=3.0):
    """extra points on a line of 2D points, about every step mm"""
    result = []
    for a, b in zip(line[:-1], line[1:]):
        count = max(1, int(np.hypot(*(np.array(b) - a)) / step))
        result += [tuple(np.array(a) + (np.array(b) - a) * i / count) for i in range(count)]
    return result + [tuple(line[-1])]


# ---------------------------------------------------------------- the pieces of a bend


class Bend:
    """One bend with all its details. The names of the numbers are those of data/bends_parts.json."""

    def __init__(self, name, table, plan):
        self.name, self.road, self.plan = name, Road(table), plan
        # both ends and all joints as (length in the middle of the road, skew in mm per mm sideways)
        self.joints = [self.crossing(*line) for line in [plan["ends"][0], *plan["joints"], plan["ends"][1]]]
        self.all_slots = plan["slots"] + plan["slots_green"]

    @staticmethod
    def crossing(a, b):
        skew = (b[0] - a[0]) / (b[1] - a[1])
        return a[0] - skew * a[1], skew

    def slots_between(self, start, end):
        return [slot for slot in self.all_slots if start < np.mean([corner[0] for corner in slot]) < end]

    def opening(self, joint, gap=0.0, share=None):
        """Corners of the opening in the road at a joint. share: only this part of its length, drawn in by gap."""
        a, b = self.plan["openings_at_joints"][joint]
        middle, skew = self.joints[joint + 1]

        def edge(sideways):
            return middle + skew * sideways + 1

        if share is None:
            return [a, (edge(a[1]), a[1]), (edge(b[1]), b[1]), b]

        def end(corner, sideways):
            return corner[0] + gap + (edge(sideways) - 0.85 - corner[0] - gap) * share, sideways

        return [(a[0] + gap, a[1] + gap), end(a, a[1] + gap), end(b, b[1] - gap), (b[0] + gap, b[1] - gap)]

    def build(self):
        for number in range(5):
            self.build_piece(number)
            if number:
                self.build_sleeve(number)
        for number, box in enumerate(self.plan["boxes"]):
            if box["joint"]:
                self.build_box_at_joint(number, box)
            else:
                self.build_box(number, box)
        self.build_bracket()
        self.build_raised_lines()
        if "rail" in self.plan:
            self.build_rail()
            for number, clip in enumerate(self.plan["clips"]):
                self.build_clip(number, clip)

    # ---------------------------- road and walls

    def build_piece(self, number):
        """One plastic piece of the road with its walls, with the slots cut out. The last piece is green."""
        plan, last = self.plan, number == 4
        start, end = self.joints[number], self.joints[number + 1]
        gap = 0.17
        lean = plan["lean_of_wall_ends"]
        obj = self.shell(
            f"bends_{self.name}{number}",
            start[0] + (gap if number else 0),
            end[0] - (0 if last else gap),
            "green" if last else "blue",
            skews=(start[1], end[1]),
            wings=last,
            round_start=0.0 if number else 3.2,
            round_end=plan["rounding_of_last_end"] if last else 0.0,
            lean_start=(lean[number - 1], 0.0) if number else (0.0, 0.0),
            lean_end=plan["lean_of_last_end"] if last else (lean[number], 0.0),
        )
        cutters = [block(self.road, slot, THROUGH) for slot in self.slots_between(start[0], end[0])]
        if not last:
            cutters.append(block(self.road, self.opening(number), THROUGH, (1.2, 0, 0, 1.2)))
        if cutters:
            shapes.cut(obj, *cutters)
        finish(obj)

    def shell(self, name, start, end, colour, skews, wings, round_start, round_end, lean_start, lean_end, step=4.0):
        """Road with both walls from start to end.

        skews: how much its two ends run slantwise. round_start, round_end: radius of the rounded wall ends.
        lean_start, lean_end: slant of the wall ends (outer, inner wall), in mm per mm of height."""
        # cross-sections as (length, shrink): the first and the last ones make a soft edge
        head = [(start, 0.3), (start + 0.12, 0.1), (start + 0.4, 0)]
        head += [(start + x, 0) for x in ((1.0, 2.0, 3.4) if round_start else ())]
        tail = [(end - x, 0) for x in ((3.4, 2.0, 1.0) if round_end else ())]
        tail += [(end - 0.4, 0), (end - 0.12, 0.1), (end, 0.3)]
        a, b = head[-1][0], tail[0][0]
        between = list(np.linspace(a, b, max(1, int(round((b - a) / step))) + 1)[1:-1])
        wing_plans = {"outer_wing": self.plan["wing_outer"], "inner_wing": self.plan["wing_inner"]} if wings else {}
        for first, _, _ in wing_plans.values():  # closer sections where a wing begins
            between = [x for x in between if not first - 1 < x < first + 3.2]
            between += [first - 0.02, first, first + 0.5, first + 1.4, first + 2.8]

        rings = []
        for length, shrink in head + [(x, 0) for x in sorted(between)] + tail:
            section = self.road.section(length)
            wing_sizes = {}
            for wing, (first, width, lift) in wing_plans.items():  # widest at the front, zero at the end of the road
                if length >= first - 1e-6:
                    share = max(0.0, (end - length) / (end - first))
                    start_soft = {0.0: 0.80, 0.5: 0.92}.get(round(length - first, 2), 1.0)
                    wing_sizes[wing] = (width * share * start_soft, lift * share * start_soft)
            lowered = max(quarter_circle(round_start, length - start), quarter_circle(round_end, end - length))
            outline = np.array(shell_outline(section, **wing_sizes, lowered=lowered, shrink=shrink))
            # skew and lean fade out within 16 and 26 mm from the ends
            skew_start, skew_end = max(0, 1 - (length - start) / 16), max(0, 1 - (end - length) / 16)
            fade_start, fade_end = max(0, 1 - (length - start) / 26), max(0, 1 - (end - length) / 26)
            ring = []
            for x, y in outline:
                wall = int(x > 0)
                shift = (
                    skews[0] * skew_start * x
                    + skews[1] * skew_end * x
                    + (lean_start[wall] * fade_start + lean_end[wall] * fade_end) * max(y, 0)
                )
                at = self.road.section(length + shift) if abs(shift) > 1e-4 else section
                ring.append(at.place(x, y))
            rings.append(ring)
        return solid(name, rings, colour, ROAD_SIDE)

    def build_sleeve(self, number):
        """The sleeve at the start of a piece that holds the end of the piece before it."""
        plan, road = self.plan, self.road
        start, skew = self.joints[number]
        lean = plan["lean_of_wall_ends"][number - 1]
        bulge = (self.name, number) == ("upper", 2)  # this sleeve is wider at the bottom of the outer wall
        rings = []
        sections = ((-10, 0.35), (-9.6, 0), (-6.5, 0), (-3.5, 0), (-0.3, 0), (0.9, 0.35))
        for length, shrink in ((start + x, shrink) for x, shrink in sections):
            line = outside(road.section(length))
            outer_rise, inner_rise = unit(line[0] - line[1]), unit(line[4] - line[3])
            line = [line[0] + outer_rise * (1.5 - shrink)] + line[1:4] + [line[4] + inner_rise * (1.3 - shrink)]
            outer_line, inner_line = moved_outwards(line, SLEEVE - shrink), moved_outwards(line, -0.3)
            corner = [outer_line[1]] * 3
            if bulge:
                offsets = [(0.2 + 1.5 * outer_rise[0] / outer_rise[1] * 5, 9.0), (-3.6, 4.4), (-3.6, -0.9 + shrink)]
                corner = [line[1] + np.array(offset) for offset in offsets]
            corners = [outer_line[0]] + corner + outer_line[2:] + inner_line[::-1]
            sizes = [(0.5, 3), (0, 1), (1.6 if bulge else 0, 2), (1.0, 3), (1.6, 2), (1.6, 3), (0.5, 3)] + [(0, 1)] * 5
            ring = []
            for x, y in round_corners(corners, sizes):
                slanted = length + skew * x + (lean * max(y, 0) if x < 0 else 0)
                ring.append(road.place(slanted, x, y))
            rings.append(ring)
        last = number == 4
        obj = solid(f"bends_{self.name}_sleeve{number}", rings, "green" if last else "blue", (0, 16))
        opening = self.opening(number - 1, 0.2, 0.55 if last else 1.0)
        shapes.cut(obj, block(road, opening, [(-20, 0), (3, 0)], (0.9, 0.3, 0.3, 0.9)))
        finish(obj)

    # ---------------------------- boxes under the slots

    def box_body(self, name, lengths, sideways, depth, colour, floor=None, extra=()):
        """Box under the road that follows the bend and gets slightly narrower downwards.

        floor: gives the height on which the box stands. extra: more corners of its lower edge."""
        rings = []
        for share in np.linspace(0, 1, 7):
            above = lengths[0] + (lengths[1] - lengths[0]) * share
            below = lengths[0] + 1.6 + (lengths[1] - lengths[0] - 3.2) * share
            ring = [self.road.place(above, sideways[0], -FLOOR + 0.55)]
            for x in (sideways[0] + 1.3, *extra, sideways[1] - 1.3):
                point = self.road.place(below, x, -depth)
                ring.append(point if floor is None else np.array([point[0], floor(point), point[2]]))
            ring.append(self.road.place(above, sideways[1], -FLOOR + 0.55))
            rings.append(ring)
        return solid(name, rings, colour)

    def pockets(self, slots, bottom, growth, narrower=0.0):
        """cutters for the hollow below every slot, narrower by this much at the bottom"""
        return [block(self.road, slot, [(bottom, growth - narrower), (3, growth)]) for slot in slots]

    def build_box(self, number, box):
        """Box under one or two slots, open at the top. The first box of a bend stands on the navy frame."""
        floor, extra = {("upper", 0): (beam_top, (-5.2,)), ("lower", 0): (lambda point: 218.15, ())}.get(
            (self.name, number), (None, ())
        )
        name, colour, depth = f"bends_{self.name}_box{number}", box["colour"], box["depth"]
        obj = self.box_body(name, box["length"], box["sideways"], depth, colour, floor, extra)
        slots = self.slots_between(*box["length"])
        shapes.cut(obj, *self.pockets(slots, -depth + 1.6 - (3.5 if floor else 0), 0.25, 1.2))
        finish(obj, 0.5)
        if colour == "green":
            for i, slot in enumerate(self.plan["slots_green"]):
                self.build_tongue(f"bends_{self.name}_tongue{i}", slot, from_far_end=i == 1)

    def build_tongue(self, name, slot, from_far_end):
        """Springy tongue in a slot of a green ramp: from the edge of the slot, bent down, with its end turned back."""
        slot = np.array(slot, float)
        left, right = sorted((slot[:, 1].min() + 0.75, slot[:, 1].max() - 0.75))
        first, last = slot[:, 0].min(), slot[:, 0].max()
        # (share of the slot length, height)
        curve = [(0, -0.75), (0.22, -0.8), (0.36, -1.05), (0.48, -1.6), (0.56, -2.6)]
        curve += [(0.58, -4.2), (0.5, -4.6), (0.44, -3.4), (0.3, -2.7), (0, -2.6)]
        if from_far_end:
            curve = [(last + 0.3 - share * (last - first), y) for share, y in curve]
        else:
            curve = [(first - 0.3 + share * (last - first), y) for share, y in curve]
        rings = [[self.road.place(length, x, y) for length, y in curve] for x in (left, right)]
        finish(solid(name, rings, "green"), 0.3)

    def build_box_at_joint(self, number, box):
        """Box at a joint: a flat plate, a blue sleeve in the slot, and a window with the hook that locks two pieces."""
        name, road, colour, depth, joint = self.name, self.road, box["colour"], box["depth"], box["joint"]
        sideways = box["sideways"]
        slots = self.slots_between(*box["length"])

        plate = self.box_body(
            f"bends_{name}_plate{number}",
            (joint - 30.5, joint - 9),
            (sideways[0] - 2.4, sideways[1] + 2.6),
            FLOOR + 1.45,
            colour,
        )
        near = [slot for slot in self.all_slots if abs(np.mean([corner[0] for corner in slot]) - joint + 20) < 25]
        shapes.cut(plate, *[block(road, slot, [(-20, 0.6), (3, 0.6)]) for slot in near])
        finish(plate, 0.4)

        levels = [(-depth + 1.2, -0.35), (-0.7, 0.95)]
        sleeve = block(road, slots[0], levels, name=f"bends_{name}_sleeve_{number}", colour="blue")
        shapes.cut(sleeve, *self.pockets(slots, -depth + 2.4, 0.25, 1.25))
        finish(sleeve)

        front = box["length"][0]
        section = road.section(front)
        axes = (section.ahead, section.right, section.up)
        middle = np.mean([corner[1] for corner in slots[0]]) - 2.35

        def at(ahead, sideways, height):
            return section.place(sideways, height) + section.ahead * ahead

        obj = self.box_body(f"bends_{name}_box{number}", box["length"], sideways, depth, colour)
        joints = [abs(np.mean([corner[0] for corner in line]) - joint) for line in self.plan["joints"]]
        opening = self.opening(int(np.argmin(joints)), 0.3, 0.55 if colour == "green" else 1.0)
        shapes.cut(
            obj,
            *self.pockets(slots, -depth + 1.0, 0.6, 1.2),
            shapes.box("cutter", at(0.35, middle, -8.5), (2.5, 14.1, 6.0), "dark", axes),
            block(road, opening, [(-7, -0.2), (3, 0)], (0.9, 0.5, 0.5, 0.9)),
        )
        finish(obj, 0.5)

        hook = shapes.box(f"bends_{name}_hook{number}", at(1.5, middle, -9.7), (2.1, 12.6, 2.5), "blue", axes)
        horns = [
            shapes.box("horn", at(1.4, middle + side * 6.1, -8.3), (2.7, 1.5, 5.4), "blue", axes) for side in (-1, 1)
        ]
        shapes.finish(shapes.join(hook, *horns), 0.4)

        if (name, number) == ("upper", 4):  # green bar across the front of the slot
            (length_a, side_a), _, _, (length_b, side_b) = slots[0]
            a, b = road.place(length_a + 0.9, side_a - 0.4, -3.0), road.place(length_b + 0.9, side_b + 0.4, -3.0)
            shapes.finish(shapes.beam("bends_upper_bar", a, b, 2.2, 2.4, "green", section.up), 0.8)

    # ---------------------------- small things on the walls

    def build_bracket(self):
        """Hollow holder on the inside of the bend for a navy strut of the frame. The four corners of its slanted top
        are measured: at the wall, at the strut, at the strut, at the wall."""
        a, b, c, d = [np.array(corner, float) for corner in self.plan["bracket"]]
        first, last = self.plan["bracket_on_wall"]
        along_wall = unit(d - a)
        to_strut = (b + c) / 2 - (a + d) / 2
        to_strut = unit(to_strut - along_wall * (to_strut @ along_wall))
        up = np.cross(along_wall, to_strut)
        up *= np.sign(up[1])

        def on_inner_wall(length, below_rim):
            section = self.road.section(length)
            line = outside(section)
            rise = unit(line[4] - line[3])
            away = np.array([rise[1], -rise[0]])
            return section.place(*(line[4] - rise * below_rim - away * 0.7))

        def on_top(point):
            return point - up * ((point - (a + b + c + d) / 4) @ up)

        wall = [(on_inner_wall(s, 0.9), on_inner_wall(s, 11.5)) for s in np.linspace(last, first, 9)]
        top = [on_top(b), on_top(c)] + [upper for upper, _ in wall]
        bottom = [on_top(b) - up * 12.5, on_top(c) - up * 12.5] + [lower for _, lower in wall]
        count = len(top)

        def lid(start):
            """faces of the top or the bottom, across from one end of the wall line to the other"""
            faces = [[start, start + 1, start + 2, start + count - 1]]
            for i in range((count - 3) // 2):
                left, right = start + 2 + i, start + count - 1 - i
                faces.append([left, left + 1, right - 1, right] if left + 1 < right - 1 else [left, left + 1, right])
            return faces

        faces = [[i, (i + 1) % count, count + (i + 1) % count, count + i] for i in range(count)]
        faces += lid(0) + [face[::-1] for face in lid(count)]
        obj = facing_out(shapes.mesh_object(f"bends_{self.name}_bracket", top + bottom, faces, "blue"))

        def inside(u, v):
            return (a * (1 - u) + d * u) * (1 - v) + (b * (1 - u) + c * u) * v

        for u0, u1 in ((0.13, 0.41), (0.61, 0.88)):  # two pockets, deeper at the strut
            hole = [on_top(inside(u, v)) for u, v in ((u0, 0.27), (u1, 0.27), (u1, 0.84), (u0, 0.84))]
            middle = sum(hole) / 4
            points = [point - up * deep for point, deep in zip(hole, (7.3, 7.3, 10.5, 10.5))]
            points += [point - up * 0.5 for point in hole]
            points += [point + unit(point - middle) * 0.7 + up * 0.1 for point in hole]
            points += [point + unit(point - middle) * 0.7 + up * 6 for point in hole]
            faces = [[3, 2, 1, 0], [12, 13, 14, 15]] + shapes.side_faces(4, 4)
            shapes.cut(obj, facing_out(shapes.mesh_object("cutter", points, faces, "dark")))
        finish(obj, 0.45)

    def build_raised_lines(self):
        """green arrows on the last piece and blue zigzag lines on the outer wall"""
        for number, arrow in enumerate(self.plan["arrows"]):
            points = [self.road.place(length, sideways, 0) for length, sideways in arrow]
            normals = [self.road.section(length).up for length, _ in arrow]
            raised_line(f"bends_{self.name}_arrow{number}", points, normals, "green", closed=True)
        for number, line in enumerate(self.plan["raised_lines"]):  # (length, share of the wall height)
            steps = with_steps([(length, 20 * share) for length, share in line])  # the wall is about 20 mm high
            spots = [self.road.on_outer_wall(length, height / 20) for length, height in steps]
            points, normals = zip(*spots)
            raised_line(f"bends_{self.name}_line{number}", points, normals, "blue", half_width=0.36, height=0.2)

    def rail_width(self, length):
        table = np.array(self.plan["rail"])
        return np.interp(length, table[:, 0], table[:, 1])

    def build_rail(self):
        """rail along the bottom of the outer wall, second piece of the upper bend"""
        first, last = self.plan["rail"][0][0], self.plan["rail"][-1][0]
        rings = []
        for length in np.linspace(first, last, int((last - first) / 5) + 1):
            section = self.road.section(length)
            wall, width = lower_corner(section)[0], self.rail_width(length)
            corners = [(wall + 1.3, 3.7), (wall - width, 3.7), (wall - width, 0.7), (wall + 2.2, -0.8)]
            outline = round_corners(corners, [(0, 1), (0.6, 3), (0.6, 3), (0.2, 2)])
            rings.append([section.place(x, y) for x, y in outline])
        finish(solid("bends_upper_rail", rings, "blue"))

    def build_clip(self, number, clip):
        """clip on the rail, with small gussets between the rail and the wall"""
        section = self.road.section(clip["length"])
        edge = lower_corner(section)[0] - (self.rail_width(clip["length"]) + clip["further_out"])
        axes = (section.ahead, section.right, section.up)
        width, top, bottom = clip["width"], clip["top"], clip["bottom"]
        obj = shapes.box(
            f"bends_upper_clip{number}",
            section.place(edge + 2.3, (top + bottom) / 2),
            (width, 6.4, top - bottom),
            "blue",
            axes,
        )
        window = shapes.box(
            "cutter",
            section.place(edge - 1, (bottom + top) / 2 + 0.7),
            (width - 6.4, 3.4, top - bottom - 6.6),
            "dark",
            axes,
        )
        notch = shapes.box("cutter", section.place(edge + 2, bottom + 0.1), (width - 9, 12, 2.4), "dark", axes)
        shapes.finish(shapes.cut(obj, window, notch), 0.3)

        for i, length in enumerate(clip["gussets"]):
            section = self.road.section(length)
            corner, width = lower_corner(section), self.rail_width(length)
            rim = section.outer_rim_outside
            slope = (rim[0] - corner[0]) / (rim[1] - corner[1])

            def wall(height):
                return corner[0] + (height - corner[1]) * slope

            outline = [
                (wall(3) + 0.5, 3.0),
                (corner[0] - width + 0.4, 3.0),
                (corner[0] - width + 0.5, 4.6),
                (corner[0] - width * 0.55, 6.4),
                (wall(9) - 1.5, 9.4),
                (wall(10.4) - 0.5, 10.4),
                (wall(10.4) + 0.5, 10.4),
            ]
            points = [section.place(x, y) + section.ahead * t for t in (-0.75, 0.75) for x, y in outline]
            faces = shapes.end_faces(2, len(outline)) + shapes.side_faces(2, len(outline))
            gusset = shapes.mesh_object(f"bends_upper_fin{number}{i}", points, faces, "blue")
            shapes.finish(facing_out(gusset), 0.4)


def quarter_circle(radius, distance):
    """how much lower a rounded wall end is at this distance from its tip"""
    if distance >= radius:
        return 0.0
    return radius - math.sqrt(max(radius * radius - (radius - distance) ** 2, 0))


def beam_top(point):
    """top of the navy beam under the start of the upper bend: level, then a slope up to the column"""
    return 259.7 + 0.42 * max(0.0, -11 - (point - BEAM_ORIGIN) @ BEAM_ALONG)


def build():
    shape, plan = shapes.read_data("bends_shape.json"), shapes.read_data("bends_parts.json")
    for name in ("upper", "lower"):
        Bend(name, shape[name], plan[name]).build()
