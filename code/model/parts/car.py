"""The toy car (1:64, a low coupe): one clear orange shell with its windows, print on it, seats and ribs that show
through, a chrome insert, a yellow metal base and clear olive wheels with five windows between the spokes.

Numbers from  close-up photos all round the car. The places of the camera were calculated from the pattern of the cloth
              under it, the scale comes from the wheelbase. Wheelbase, wheel radius and the distance between the
              wheels are those of the first version (see code/measure/car), because the films and the simulation rely
              on them. The underside is older too: it was read off the launch clips and one public video.
Data          car_shell.json (measured height of the shell), car_print.json (outlines of the print)
Started by    build.py

The car has its own frame: the origin lies on the road midway between the axles, x points forward, y up and z to the
right, all in mm. Shell, base and chrome insert are made as right halves and mirrored. They are built like a stack of
rows: each row runs from the nose along the outline of the car to the tail, and its points have a height and a distance
from the outline.
"""

import math

import bmesh
import bpy
import numpy as np
import shapes
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt, tessellate_polygon

AXLE = 22.48  # the axles are at x = +AXLE and x = -AXLE
WHEEL_RADIUS = 6.4
WHEEL_OUTSIDE = 15.45  # outer face of the wheels
TYRE_WIDTH = 5.3
RIM_RADIUS = 5.8  # inside the tyre
ARCH_RADIUS = 7.4  # front wheel arches
WALL = 1.0  # thickness of the clear shell
PRINT_LIFT = 0.09  # the print lies this far above the shell; with less it flickers in the web page
SHINY = ("car_clear", "car_inside", "car_wheel")

# The shape below was drawn with 0.97 mm per unit of the measuring pictures. The final measurement gave 0.949, so
# build() scales the whole car once at its end.
FINAL_SCALE = 0.949 / 0.97


# ---------------------------------------------------------------- numbers and outlines


def blur(values, width):
    """Gaussian blur of a row of numbers; width in steps of the row"""
    reach = int(4 * width) + 1
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    weights /= weights.sum()
    return np.convolve(np.r_[np.full(reach, values[0]), values, np.full(reach, values[-1])], weights, "valid")


def smooth_table(points, rounding):
    """smooth function through a table [(x, y), ...]; rounding in mm"""
    points = np.array(sorted(points), float)
    grid = np.arange(points[0, 0] - 4, points[-1, 0] + 4, 0.05)
    values = blur(np.interp(grid, points[:, 0], points[:, 1]), rounding / 0.05)
    return lambda x: np.interp(x, grid, values)


def soft_step(x, start, end):
    """from 0 to 1 with a soft start and a soft end"""
    share = np.clip((np.asarray(x, float) - start) / (end - start), 0, 1)
    return share * share * (3 - 2 * share)


def soft_maximum(a, b, width):
    """the larger one of two heights, with a rounded passage where they are closer than width"""
    near = np.clip(width - np.abs(a - b), 0, None) / width
    return np.maximum(a, b) + near * near * width / 4


def lengths_along(points):
    """length of a line from its start up to each of its points"""
    return np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]


def soften(points, rounding, samples):
    """Closed line (last point = first point) with softened corners, as samples at equal distances.

    A Gaussian blur along the line, done with a Fourier transform. rounding in mm."""
    points = np.asarray(points, float)
    length = lengths_along(points)
    at = np.linspace(0, length[-1], samples, endpoint=False)
    line = np.interp(at, length, points[:, 0]) + 1j * np.interp(at, length, points[:, 1])
    frequency = np.fft.fftfreq(samples, length[-1] / samples)
    line = np.fft.ifft(np.fft.fft(line) * np.exp(-2 * (np.pi * frequency * rounding) ** 2))
    return np.c_[line.real, line.imag]


def half_outline(points):
    """Right half of an outline seen from above, nose to tail, softened together with its mirror image.

    Returns the points (x, z) and the length along the line up to each point."""
    right = np.array(points, float)
    left = (right * [1, -1])[-2:0:-1]
    samples = 6000
    line = soften(np.vstack([right, left, right[:1]]), 1.0, samples)[: samples // 2 + 1]
    line[0, 1] = line[-1, 1] = 0
    return line, lengths_along(line)


def soft_outline(points, rounding, count):
    """closed outline with softened corners, as a list of count points"""
    samples = 2400
    line = soften(points + points[:1], rounding, samples)
    return line[np.linspace(0, samples, count, endpoint=False).astype(int)]


def round_corners(outline, radius, steps=4):
    outline = np.array(outline, float)
    result = []
    for i in range(len(outline)):
        before, corner, after = outline[i - 1], outline[i], outline[(i + 1) % len(outline)]
        back, ahead = before - corner, after - corner
        length_back, length_ahead = np.linalg.norm(back), np.linalg.norm(ahead)
        size = min(radius, 0.45 * length_back, 0.45 * length_ahead)
        first, last = corner + back / length_back * size, corner + ahead / length_ahead * size
        t = np.linspace(0, 1, steps + 1)[:, None]
        result += list((1 - t) ** 2 * first + 2 * t * (1 - t) * corner + t * t * last)
    return np.array(result)


# ---------------------------------------------------------------- objects


def prism(outline, axis, start, end, colour):
    """2D outline pulled along an axis: "y" = drawn from above as (x, z), "z" = from the side as (x, y), "x" = from the
    front as (z, y)"""
    place = {
        "x": lambda point, depth: (depth, point[1], point[0]),
        "y": lambda point, depth: (point[0], depth, point[1]),
        "z": lambda point, depth: (point[0], point[1], depth),
    }[axis]
    outline = np.array(outline, float)
    count = len(outline)
    points = [place(point, start) for point in outline] + [place(point, end) for point in outline]
    faces = shapes.side_faces(2, count) + [list(range(count))[::-1], list(range(count, 2 * count))]
    return shapes.mesh_object("piece", points, faces, colour)


def mirrored_skin(name, rows, colour, band=False):
    """Closed surface from rows of points on the right side, nose to tail. The first and the last row lie on the middle
    plane of the car; with band the last row joins the first one instead, which makes a hollow ring round the car."""
    rows = np.array(rows)
    rows[:, 0, 2] = rows[:, -1, 2] = 0
    if band:
        rows = np.concatenate([rows, rows[:1]])
    else:
        rows[0, :, 2] = rows[-1, :, 2] = 0
    count, length = rows.shape[:2]
    points = np.vstack([rows.reshape(-1, 3), (rows * [1, 1, -1]).reshape(-1, 3)])
    left = count * length  # number of the first point of the left side
    faces = []
    for row in range(count - 1):
        for i in range(length - 1):
            a = row * length + i
            faces.append([a, a + 1, a + length + 1, a + length])
            faces.append([left + a, left + a + length, left + a + length + 1, left + a + 1])
    return shapes.mesh_object(name, points, faces, colour)


def merge(name, objects):
    """puts several objects into one, which keeps their colours"""
    mesh = bmesh.new()
    materials = []
    for obj in objects:
        first = len(mesh.faces)
        mesh.from_mesh(obj.data)
        mesh.faces.ensure_lookup_table()
        numbers = []
        for material in obj.data.materials:
            if material not in materials:
                materials.append(material)
            numbers.append(materials.index(material))
        for face in mesh.faces[first:]:
            face.material_index = numbers[min(face.material_index, len(numbers) - 1)]
    data = bpy.data.meshes.new(name)
    mesh.to_mesh(data)
    mesh.free()
    for obj in objects:
        bpy.data.objects.remove(obj)
    new = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(new)
    for material in materials:
        data.materials.append(material)
    return shapes.finish(new, 0)


# ---------------------------------------------------------------- shape of the shell

# fmt: off
# the widest line of the shell, seen from above: (x, z), nose to tail
OUTLINE, OUTLINE_LENGTH = half_outline([
    (34.15, 0), (34.1, 3.9), (33.85, 5.8), (33.6, 7.8), (33.2, 9.7), (32.7, 11.5), (31.9, 13.0), (29.9, 14.7),
    (27, 15.05), (22.5, 15.0), (17, 14.7), (11, 14.1), (4, 13.5), (-3, 13.6), (-10, 13.65), (-17, 13.95), (-23, 14.1),
    (-27.5, 13.9), (-30.3, 13.3), (-32.5, 11.9), (-34, 9.8), (-34.95, 7.5), (-35.6, 4), (-35.85, 0)])
# foot of the cabin, seen from above
CABIN, CABIN_LENGTH = half_outline([
    (17.4, 0), (17.2, 2), (16.6, 4), (15.3, 6.2), (13.4, 8.2), (11, 9.9), (8, 10.9), (2, 11.2), (-6, 11.2), (-14, 11),
    (-22, 10.6), (-28, 10), (-31.5, 8.6), (-33.6, 6), (-34.4, 3), (-34.6, 0)])
# heights and widths along the car: (x, value)
deck_height = smooth_table([  # middle of the hood, of the belt line and of the rear deck
    (36, 11.6), (33.5, 12.0), (31.5, 12.9), (29, 14.0), (26, 14.85), (22, 15.45), (17.4, 15.9), (8, 16.2), (-8, 16.3),
    (-20, 16.7), (-28, 16.9), (-33, 17.2), (-37, 17.3)], 1.5)
wing_height = smooth_table([  # how much the wings stand above that
    (36, 0), (32, 0.15), (28, 0.8), (24, 1.4), (19, 1.4), (12, 0.6), (5, 0.15), (-6, 0.15), (-14, 0.5), (-22, 1.0),
    (-29, 0.9), (-33, 0.5), (-36, 0.1), (-37, 0)], 1.5)
roof_height = smooth_table([  # middle of the cabin
    (21, 13.7), (17.4, 15.1), (13.6, 18.1), (10.2, 19.8), (6.7, 21.1), (2.7, 22.05), (-3, 22.6), (-8, 22.65),
    (-13, 22.2), (-19, 21.1), (-25, 19.35), (-30, 17.75), (-34.6, 15.9), (-37, 14.9)], 1.6)
edge_width = smooth_table([  # width of the rounding above the widest line
    (36, 3.6), (31, 3.4), (25, 2.7), (18, 2.6), (12, 2.4), (3, 1.7), (-6, 1.8), (-16, 2.3), (-24, 2.4), (-31, 1.7),
    (-35, 1.3), (-37, 1.2)], 1.5)
outline_height = smooth_table([  # height of the widest line
    (36, 9.7), (31, 10.7), (28, 12.4), (22.5, 13.8), (16, 13.6), (6, 13.2), (0, 13.9), (-5, 15.0), (-16, 15.3),
    (-24, 15.8), (-30, 16.4), (-37, 16.6)], 1.2)
LOWER_EDGE = np.array([  # over the chrome strip, wheel arch, tab behind the front wheel, door, chrome side panel, tail
    (36, 7.9), (32.5, 8.0), (31, 8.5), (29.3, 9.1), (15.6, 6.5), (15.0, 3.65), (10.3, 3.7), (6.0, 8.4), (-2.25, 9.3),
    (-4.5, 13.9), (-15.3, 14.3), (-26.8, 15.2), (-32.7, 15.7), (-37, 15.8)])
OUTLINE_GRID = np.linspace(-40, 40, 801)
OUTLINE_HEIGHT = outline_height(OUTLINE_GRID)
# fmt: on


def length_at(x):
    """length along the outline, from the nose, at which it passes x"""
    return float(np.interp(-x, -OUTLINE[:, 0], OUTLINE_LENGTH))


def cabin_length_at(x):
    """the same along the foot of the cabin"""
    return float(np.interp(-x, -CABIN[:, 0], CABIN_LENGTH))


def top_height(x, z):
    """height of the upper surface, before its edge is rounded"""
    aside = np.abs(z)
    body = deck_height(x) + wing_height(x) * np.exp(-(((aside - 12.2) / 3.2) ** 2))
    foot = deck_height(x) - 0.35
    half_width = np.maximum(np.interp(-np.asarray(x, float), -CABIN[:, 0], CABIN[:, 1]), 1e-3)
    vault = np.clip(1 - (aside / half_width) ** 3.0, 0, 1) ** 0.8
    cabin = np.where((x < 17.4) & (x > -34.6), foot + (roof_height(x) - foot) * vault, foot)
    return soft_maximum(body, cabin, 1.6) + correction(x, aside)


CORRECTION = np.array(shapes.read_data("car_shell.json")["correction"])  # one row per mm of x, one column per mm of z


def correction(x, aside):
    """measured height of the shell minus the drawing"""
    x, aside = np.clip(np.asarray(x) * FINAL_SCALE + 38, 0, 75.999), np.clip(aside * FINAL_SCALE, 0, 15.999)
    row, column = np.floor(x).astype(int), np.floor(aside).astype(int)
    a, b = x - row, aside - column
    near = CORRECTION[row, column] * (1 - a) * (1 - b) + CORRECTION[row, column + 1] * (1 - a) * b
    far = CORRECTION[row + 1, column] * a * (1 - b) + CORRECTION[row + 1, column + 1] * a * b
    return (near + far) / FINAL_SCALE


def lower_edge(x):
    """height of the lower edge of the shell"""
    return np.interp(-x, -LOWER_EDGE[:, 0], LOWER_EDGE[:, 1])


def widest_height(x):
    """height of the widest line, always a little above the lower edge"""
    return np.maximum(np.interp(x, OUTLINE_GRID, OUTLINE_HEIGHT), lower_edge(x) + 0.45)


def recess(x, height):
    """How far the side lies inside the widest line. The door leans inwards down to its lower edge at a height of 8.5;
    below that the tab behind the front wheel comes out again, along the sill of the metal base."""
    door = 3.3 * np.clip((13.2 - height) / 4.7, 0, 1) ** 0.9
    tab = np.clip(3.3 - (8.5 - height), 0.5, None)
    return np.where(height > 8.5, door, tab) * soft_step(x, 13.5, 7) * soft_step(x, -5.5, -3.2)


def stations(spacing, exact=()):
    """Places along the outline: length from the nose, point (x, z) and direction outwards. exact: x values at which
    there must be a place, because the shape has a corner there."""
    end = OUTLINE_LENGTH[-1]
    length = np.linspace(0, end, int(end / spacing) + 1)
    fixed = np.array([length_at(x) for x in exact])
    kept = [at for at in length if np.abs(fixed - at).min() > 0.35 or at in (0, end)]
    length = np.sort(np.r_[kept, fixed])

    def point(at):
        return np.c_[np.interp(at, OUTLINE_LENGTH, OUTLINE[:, 0]), np.interp(at, OUTLINE_LENGTH, OUTLINE[:, 1])]

    points = point(length)
    along = point(np.minimum(length + 0.05, end)) - point(np.maximum(length - 0.05, 0))
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    outwards = np.c_[along[:, 1], -along[:, 0]]
    outwards[0] = (1, 0)
    outwards[-1] = (-1, 0)
    points[0, 1] = points[-1, 1] = 0
    return length, points, outwards


def raised(points, height):
    """points (x, z) seen from above and their heights -> places (x, y, z)"""
    return np.c_[points[:, 0], np.broadcast_to(height, len(points)), points[:, 1]]


def cabin_foot(length):
    """for every place along the outline the point at the foot of the cabin that belongs to it"""
    # fmt: off
    pairs = np.array([  # length along the outline, length along the foot of the cabin
        (0, 0), (14.2, 5.0), (length_at(22.5), cabin_length_at(13.8)), (length_at(10), cabin_length_at(9)),
        (length_at(3), cabin_length_at(3)), (length_at(-10), cabin_length_at(-10)),
        (length_at(-23), cabin_length_at(-22)), (length_at(-30.3), cabin_length_at(-28.5)),
        (OUTLINE_LENGTH[-1], CABIN_LENGTH[-1])])
    # fmt: on
    grid = np.linspace(0, OUTLINE_LENGTH[-1], 1500)
    straight = np.interp(grid, pairs[:, 0], pairs[:, 1])
    smooth = blur(straight, 40)
    inside = soft_step(grid, 0, 5) * soft_step(OUTLINE_LENGTH[-1] - grid, 0, 5)  # no smoothing at nose and tail
    at = np.interp(length, grid, straight * (1 - inside) + smooth * inside)
    foot = np.c_[np.interp(at, CABIN_LENGTH, CABIN[:, 0]), np.interp(at, CABIN_LENGTH, CABIN[:, 1])]
    foot[0, 1] = foot[-1, 1] = 0
    return foot


def shell(name):
    """The clear shell as a closed solid. Its lower edge joins the outer and the inner side of the wall."""
    return mirrored_skin(name, np.vstack([shell_rows(WALL)[::-1], shell_rows(0)]), "car_clear")


def shell_rows(inset):
    """rows of points of one side of the shell, from its lower edge up to the roof; inset: 0 outside, WALL inside"""
    length, points, outwards = stations(1.35, (15.6, 15.0, 10.3, 6.0, -2.25, -4.5))
    x = points[:, 0]
    widest, lowest = widest_height(x), lower_edge(x)
    points = points - outwards * inset
    points[0, 1] = points[-1, 1] = 0
    foot = cabin_foot(length)
    inwards = foot - points
    distance = np.linalg.norm(inwards, axis=1)
    inwards /= distance[:, None]
    edge = np.maximum(np.minimum(edge_width(x), distance * 0.8) - inset, 0.2)

    def side(height, further_in=0.0):
        return raised(points - outwards * (recess(x, height) + further_in)[:, None], height)

    # the rounded lower edge, then the side up to the widest line
    rows = [side(lowest, 0.32), side(lowest + 0.09, 0.09)]
    rows += [side((lowest + 0.32) * (1 - share) + widest * share) for share in np.linspace(0, 1, 9)]
    for turn in np.arange(1, 7) * np.pi / 12:  # rounded upper edge
        line = points + inwards * (edge * (1 - np.cos(turn) ** 0.85))[:, None]
        rows.append(raised(line, widest + (top_height(*line.T) - inset - widest) * np.sin(turn) ** 0.85))
    for share in 1 - (1 - np.linspace(0, 1, 8)[1:]) ** 1.4:  # up to the foot of the cabin
        line = points + inwards * (edge + (distance - edge) * share)[:, None]
        rows.append(raised(line, top_height(*line.T) - inset))
    ridge = np.c_[np.interp(foot[:, 0], [-34.6, 17.4], [-27, 9]), np.zeros(len(length))]
    for share in 1 - np.cos(np.linspace(0, np.pi / 2, 11)[1:] * 0.96):  # cabin, up to the middle of the roof
        line = foot + (ridge - foot) * min(share / (1 - np.cos(np.pi / 2 * 0.96)), 1)
        rows.append(raised(line, top_height(*line.T) - inset))
    return np.array(rows)


# ---------------------------------------------------------------- pieces


def wheel_spaces(radius, front_inside, rear_inside=None):
    """Cutters for the wheels: cylinders from a distance to the middle of the car outwards. No rear ones if None."""
    cutters = []
    for x, inside in ((AXLE, front_inside), (-AXLE, rear_inside)):
        if inside is not None:
            for side in (1, -1):
                start, end = (x, WHEEL_RADIUS, side * inside), (x, WHEEL_RADIUS, side * 22)
                cutters.append(shapes.cylinder("cutter", start, end, radius, "orange", 72))
    return cutters


def soft_passages(profiles):
    """more profiles, one about every mm, so that one shape turns softly into the next"""
    result = []
    for (start, this), (end, following) in zip(profiles, profiles[1:]):
        count = max(int((end - start) / 1.0), 1)
        for i in range(count):
            share = i / count
            soft = share * share * (3 - 2 * share)
            result.append((start + (end - start) * i / count, this * (1 - soft) + following * soft))
    return result + [profiles[-1]]


def floor_height(x):
    """height of the metal floor above the road"""
    return np.interp(x, [-26, 28, 32, 35], [4.2, 3.12, 3.4, 4.0])


# fmt: off
# cross-sections of the side of the metal base: (outwards from the outline, height), upper to lower edge
NOSE = [
    (-2.2, 5.95), (-0.6, 5.95), (0.02, 5.93), (0.15, 5.8), (0.2, 5.3), (0.1, 4.6), (-0.5, 3.9), (-2, 3.4), (-4, 3.2)]
UNDER_THE_WING = [
    (-3, 6.2), (-2.4, 6.2), (-2.1, 6.0), (-1.8, 5.5), (-1.7, 5.0), (-1.7, 4.6), (-1.9, 4.1), (-2.4, 3.6), (-4, 3.35)]
# fmt: on


def cheek(height):
    """the same between the chrome strip in the nose and the front wheel, up to just below the shell"""
    share = np.array([0.97, 1, 0.96, 0.77, 0.52, 0.31, 0.13, 0.03, 0])
    out = (-1.6, -0.15, 0.05, 0.2, 0.25, 0.05, -0.7, -2, -4)
    return np.c_[out, 3.2 + (height - 3.2) * share]


def sill(edge, edge_height, widest, height):
    """the same between the wheels, from the upper edge and the widest line of the sill"""
    # fmt: off
    return [
        (edge - 1.2, edge_height - 0.1), (edge, edge_height), (edge + 0.2, edge_height - 0.15),
        (widest - 0.3, height + 0.45), (widest - 0.03, height + 0.1), (widest, height - 0.25),
        (widest - 0.35, height - 0.9), (widest - 1.6, 3.75), (widest - 4, 3.6)]
    # fmt: on


def rear(height):
    """the same beside and behind the rear wheels, from the height of its upper edge"""
    # fmt: off
    return [
        (-2.4, height), (-0.6, height), (-0.05, height - 0.2), (0, height - 0.8), (-0.15, 8.8), (-0.6, 6.9),
        (-1.2, 5.3), (-2, 4.6), (-4.6, 4.3)]
    # fmt: on


def tail_face(height):
    """the metal base ends in a plane that leans forward from its upper edge to the road: x at a height"""
    return np.interp(height, [4.6, 9.7, 12.3], [-30.9, -34.2, -34.5])


def base_solid(name, wider):
    """the yellow metal base without its openings, as a solid; wider: moves its sides and its tail outwards"""
    end = OUTLINE_LENGTH[-1]
    # fmt: off
    profiles = [
        (0, NOSE), (9.4, NOSE), (11.0, cheek(7.85)), (length_at(31), cheek(8.4)), (length_at(29.3), cheek(9.0)),
        (length_at(27), cheek(9.0)), (length_at(17), UNDER_THE_WING), (length_at(11), UNDER_THE_WING),
        (length_at(10.2), sill(-3.75, 8.35, -0.45, 4.75)), (length_at(6), sill(-3.5, 8.3, 0, 4.9)),
        (length_at(-2.25), sill(-3.15, 9.2, 0.5, 5.0)), (length_at(-6), sill(-2.05, 8.05, 0.35, 5.15)),
        (length_at(-8.9), sill(-1.25, 6.95, 0.1, 5.4)), (length_at(-10.8), sill(-0.75, 6.5, 0, 5.5)),
        (length_at(-14.6), sill(-0.3, 6.35, -0.15, 5.35)), (length_at(-17), sill(-0.3, 6.35, -0.15, 5.35)),
        (length_at(-27.5), rear(11.25)), (length_at(-29.4), rear(11.25)), (length_at(-32), rear(11.5)),
        (length_at(-33.3), rear(11.75)), (length_at(-34.3), rear(12.0)), (length_at(-35), rear(12.25)),
        (end, rear(12.45))]
    # fmt: on
    profiles = soft_passages([(at, np.array(profile, float)) for at, profile in profiles])
    length, points, outwards = stations(1.3, (31, 29.3, 11, 10.2, 6, -2.25, -14.6, -29.4, -31.5))
    at = np.array([place for place, _ in profiles])
    corners = np.array([profile for _, profile in profiles])
    rows = []
    for k in range(corners.shape[1]):
        out, height = (np.interp(length, at, corners[:, k, i]) for i in (0, 1))
        row = raised(points + outwards * (out + wider)[:, None], height)
        row[:, 0] = np.maximum(row[:, 0], tail_face(height) - wider)
        rows.append(row)
    # the upper and the lower side, up to the middle of the car
    middle = np.c_[points[:, 0] * 0.72, np.zeros(len(length))]
    lid = raised(middle, np.interp(middle[:, 0], [-24, -19], [10.2, 6.4]))
    floor = raised(middle, floor_height(middle[:, 0]))
    rows = [lid, (rows[0] + lid) / 2, *rows, (rows[-1] + floor) / 2, floor]
    return mirrored_skin(name, rows, "car_yellow")


def build_base():
    base = shapes.cut(base_solid("car_base", 0), *wheel_spaces(7.35, 8.7, 8.9))
    opening = prism([(-8.0, 3.4), (-5.9, 8.75), (5.9, 8.75), (8.0, 3.4)], "x", -40, -25.5, "car_shade")
    rivet_hole = shapes.cylinder("cutter", (28.2, 2, 0), (28.2, floor_height(28.2) + 0.7, 0), 3.45, "car_yellow", 40)
    pieces = [shapes.combine(base, [opening, rivet_hole], "DIFFERENCE", paint=True)]
    # raised frame of the opening in the tail, and two pointed fins hanging in it
    # fmt: off
    frame = [
        (-9.6, 3.4), (-7.3, 9.9), (7.3, 9.9), (9.6, 3.4), (8.05, 3.4), (5.95, 8.7), (-5.95, 8.7), (-8.05, 3.4)]
    # fmt: on
    frame = prism(frame, "x", -40, -28.5, "car_yellow")
    pieces.append(shapes.finish(shapes.combine(base_solid("piece", 0.3), [frame], "INTERSECT"), 0))
    for z in (-4.5, 4.5):
        points = []
        for height, back, front, half_width in ((9.2, -33.9, -27.0, 0.9), (4.8, -31.9, -29.6, 0.45)):
            for x, side in ((back, -1), (front, -1), (front, 1), (back, 1)):
                points.append((x, height, z + side * half_width))
        faces = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        pieces.append(shapes.finish(shapes.mesh_object("piece", points, faces, "car_yellow"), 0.12))
    for z in (-8.35, 8.35):  # skids beside the rear wheels
        outline = [(-15.4, 4.4), (-16.6, 2.4), (-19, 1.5), (-26, 1.5), (-28.4, 2.6), (-29.4, 4.6)]
        pieces.append(shapes.finish(prism(outline, "z", z - 0.5, z + 0.5, "car_yellow"), 0.2))

    # raised frames on the lower side of the floor, which slopes by 1.08 mm on 54 mm
    slope = math.atan(1.08 / 54)
    along = (math.cos(slope), -math.sin(slope), 0)

    def raised_frame(outline, width, x):
        outline = np.array(outline)
        hole = outline * [1, 1] - np.sign(outline - np.mean(outline, 0)) * width
        outlines = [round_corners(outline, 0.8), round_corners(hole, 0.6)[::-1]]
        origin = (x, floor_height(x) - 0.05, 0)
        return shapes.plate("piece", outlines, origin, along, (0, 0, 1), 0.5, "car_yellow", 0.1)

    pieces.append(raised_frame([(-3.3, -3.1), (3.3, -3.1), (3.3, 3.1), (-3.3, 3.1)], 0.7, 13.5))
    for side in (1, -1):
        outline = [(-11, side * 5.2), (8, side * 5.2), (6.5, side * 10.6), (-12.5, side * 10.6)]
        pieces.append(raised_frame(outline, 0.5, 0))
    return merge("car_base", pieces)


def build_chrome():
    """chrome insert between base and shell: strip in the nose, side panels behind the doors, strip round the tail"""

    def band(out, top, bottom, drawn_in):
        """outer side from the upper to the lower edge, then the inner side; drawn_in: how much the lower edge recedes"""
        middle, lower = (out - drawn_in * 0.42, (top + bottom) / 2), (out - drawn_in, bottom)
        return [(out - 0.4, top), (out, top - 0.1), middle, lower, (lower[0] - 0.9, bottom), (out - 1.3, top)]

    # fmt: off
    profiles = [
        (0, band(-0.12, 8.1, 5.2, 0.1)), (10.9, band(-0.12, 8.2, 5.2, 0.1)), (length_at(31), band(-1.2, 8.6, 5.6, 0.3)),
        (length_at(26), band(-1.4, 9, 5.6, 0.3)), (length_at(-2), band(-0.7, 14.2, 9.0, 2.7)),
        (length_at(-4.5), band(-0.6, 14.3, 8.3, 2.1)), (length_at(-6), band(-0.55, 14.4, 7.8, 1.75)),
        (length_at(-8.9), band(-0.5, 14.5, 6.7, 1.0)), (length_at(-10.8), band(-0.45, 14.6, 6.2, 0.55)),
        (length_at(-14.6), band(-0.45, 14.8, 6.1, 0.2)), (length_at(-22), band(-0.45, 15.3, 6.0, 0.3)),
        (length_at(-28.8), band(-0.45, 15.8, 10.6, 0.3)), (length_at(-32.5), band(-0.5, 16.1, 11.0, 0.8)),
        (OUTLINE_LENGTH[-1] - 7, band(-0.5, 16.2, 11.8, 1.5)), (OUTLINE_LENGTH[-1], band(-0.5, 16.2, 11.8, 1.5))]
    # fmt: on
    length, points, outwards = stations(1.6, (-2.25, -4.5))
    at = np.array([place for place, _ in profiles])
    corners = np.array([profile for _, profile in profiles])
    rows = []
    for k in range(corners.shape[1]):
        out, height = (np.interp(length, at, corners[:, k, i]) for i in (0, 1))
        rows.append(raised(points + outwards * out[:, None], height))
    insert = shapes.finish(mirrored_skin("piece", rows, "car_chrome", band=True), 0)
    hidden = [(-2.2, 3), (-2.2, 9.3), (-4.45, 13.95), (-4.6, 19), (28.7, 19), (28.7, 3)]  # nothing under door and hood
    insert = shapes.cut(insert, *wheel_spaces(7.2, 9.0, 9.2), prism(hidden, "z", -22, 22, "car_chrome"))
    return merge("car_chrome", [shapes.finish(insert, 0), *dark_seams()])


def dark_seams():
    """thin dark lines where the clear shell meets the chrome: over the strip in the nose and from door to door"""
    length, points, outwards = stations(1.6, (-4.5,))
    circle = [(0.13 * math.cos(a), 0.13 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    seams = []
    for part, inwards in ((length < 12, 0.08), (points[:, 0] < -4.49, 0.42)):
        line = mirrored_line(raised(points - outwards * inwards, lower_edge(points[:, 0]) - 0.02)[part])
        up = np.tile((0, 1.0, 0), (len(line), 1))
        seams.append(shapes.finish(shapes.sweep("piece", line, up, circle, "car_shade"), 0))
    return seams


def mirrored_line(part):
    """a line from one side of the car over its middle to the other side; part: its right half, one end in the middle"""
    if abs(part[0, 2]) > 1e-6:
        part = part[::-1]
    return np.vstack([part[:0:-1] * [1, 1, -1], part])


def build_shell():
    """the clear shell with its wheel arches and the raised lips round them; returns the shell for the print"""
    body = shell("car_body")
    pieces = [shapes.finish(shapes.cut(body, *wheel_spaces(ARCH_RADIUS, 9.3)), 0)]
    surface = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())
    for side in (1, -1):
        line = []
        for turn in np.radians(np.linspace(27, 204, 32)):
            x, y = AXLE + (ARCH_RADIUS + 0.22) * math.cos(turn), WHEEL_RADIUS + (ARCH_RADIUS + 0.22) * math.sin(turn)
            place = surface.ray_cast(shapes.to_blender([(x, y, side * 30)])[0], (0, float(side), 0), 1)[0]
            if place is not None:
                line.append((x, y, -place[1] / shapes.SCALE - side * 0.08))
        line = np.array(line)
        line = line[np.abs(line[:, 2]) > 13]
        line[1:-1, 2] = (line[:-2, 2] + line[1:-1, 2] * 2 + line[2:, 2]) / 4
        up = shapes.unit(np.cross(np.gradient(line, axis=0), (0, 0, 1.0)))
        circle = [(0.27 * math.cos(a), 0.27 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
        pieces.append(shapes.finish(shapes.sweep("piece", line, up, circle, "car_clear"), 0))
    return merge("car_body", pieces)


# ---------------------------------------------------------------- inside


def ceiling(x, z):
    """height of the inner side of the shell above a place; final millimetres, like everything in this section"""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    return (top_height(x / FINAL_SCALE, z / FINAL_SCALE) - WALL) * FINAL_SCALE


def block(centre, size, rounding):
    return shapes.finish(shapes.box("piece", centre, size, "car_inside"), rounding)


def boss(x, z, radius, start, lower=0.3):
    """round post in two steps, up to just below the shell"""
    top = float(ceiling(x, z)[0]) - lower
    steps = ((radius, top - 0.9), (radius * 0.62, top))
    return [
        shapes.finish(shapes.cylinder("piece", (x, start, z), (x, end, z), size, "car_inside", 24), 0.18)
        for size, end in steps
    ]


def seat(x, z):
    """seat with cross ribs, raised sides and a head rest; x: where back and cushion meet"""
    back = [(x + 0.8, 8.4), (x - 1.5, 15.2), (x - 3.0, 15.0), (x - 1.2, 8.2)]
    pieces = [
        block((x + 3.1, 8.2, z), (4.6, 1.8, 5.2), 0.45),
        block((x + 3.2, 9.15, z), (2.9, 0.5, 3.4), 0.15),
        shapes.finish(prism(back, "z", z - 2.1, z + 2.1, "car_inside"), 0.3),
        block((x - 2.4, 16.0, z), (1.5, 2.2, 2.7), 0.5),
    ]
    for share in (0.2, 0.42, 0.64, 0.86):
        height = 8.6 + 6.4 * share
        pieces.append(block((x + 0.75 - 2.25 * share, height, z), (0.7, 0.55, 3.4), 0.15))
    for side in (-2.35, 2.35):
        start, end = (x - 0.1, 8.4, z + side), (x - 2.1, 14.6, z + side)
        pieces.append(shapes.finish(shapes.beam("piece", start, end, 0.8, 2.2, "car_inside", (1, 0, 0)), 0.25))
    return pieces


def frame_under_hood(front, back, half_width, bar, height, thickness):
    """flat frame with round corners that slopes down to the nose like the hood"""
    outlines = []
    for less in (0, bar):
        x0, x1, z = back + less, front - less, half_width - less
        outline = round_corners([(x0, -z), (x1, -z), (x1, z), (x0, z)], 2.2 - less, 5)
        outlines.append((outline - [21, 0])[:: 1 if less else -1])
    return shapes.plate("piece", outlines, (21, height, 0), (1, -0.2, 0), (0, 0, 1), thickness, "car_inside", 0.2)


def ceiling_ribs():
    """the fine ribs that run lengthwise under the roof"""
    ribs = []
    for number in range(22):
        z = (number - 10.5) * 0.75
        x = np.linspace(-3.4, -26.5 + 11 * (z / 7.9) ** 2, 11)
        top = ceiling(x, z) + 0.05
        corners = ((0.3, -0.16), (0, -0.16), (0, 0.16), (0.3, 0.16))
        rings = [[(a, b - 0.3 + up, z + out) for up, out in corners] for a, b in zip(x, top)]
        ribs.append(shapes.finish(shapes.skin("piece", rings, "car_inside"), 0))
    return ribs


def build_inside():
    """What shows through the clear shell. Seats, frames, posts and ribs stand where the photos show them, their
    heights are estimates."""
    pieces = [*seat(0.3, -5.1), *seat(-1.7, 4.9), *ceiling_ribs()]
    pieces += [block((-0.5, 8.3, 0), (11, 1.8, 2.3), 0.3), block((-5.3, 9.5, 0), (3.8, 0.9, 1.7), 0.2)]  # between them
    dashboard = [(8.6, 7), (7.8, 11.2), (9.4, 12.7), (13.4, 12.9), (14.4, 7)]
    pieces.append(shapes.finish(prism(round_corners(dashboard, 0.8), "z", -8.8, 8.8, "car_inside"), 0.35))
    turns = np.linspace(0, 2 * np.pi, 21)
    wheel = [(6.6 + 0.6 * math.sin(a), 13.0 + 1.8 * math.sin(a), -5.1 + 1.9 * math.cos(a)) for a in turns]
    pieces.append(shapes.finish(shapes.tube("piece", wheel, 0.28, "car_inside", 6), 0))
    # behind the seats: a flat bright deck, then a lower box with two bars up to the rear post
    pieces += [block((-10.2, 9.2, 0), (10.2, 2.0, 10.9), 0.3), block((-10.2, 10.2, 0), (8.6, 0.5, 9.2), 0.15)]
    pieces += [block((-20.8, 10.4, 0), (8.6, 1.6, 15), 0.4)]
    pieces += [block((-20.8, 11.4, z), (8.0, 1.0, 1.0), 0.25) for z in (-5.2, 5.2)]
    # under the hood: two frames, one in the other, and four posts
    pieces += [frame_under_hood(32.2, 9.8, 8.5, 0.9, 10.9, 1.6), frame_under_hood(30.9, 11.6, 7.0, 0.6, 9.9, 0.8)]
    for x, z in ((29.8, 5.0), (9.6, 9.2)):
        pieces += [*boss(x, z, 1.6, 7), *boss(x, -z, 1.6, 7)]
    # front rivet: a post in a round dark opening; rear rivet: from outside one sees a dark leaf right under the shell
    pieces += [*boss(27.6, 0, 1.5, 6.2), *boss(-29.5, 0, 1.5, 9.9, lower=0.9)]
    opening = shapes.cylinder("piece", (27.6, 9.4, 0), (27.6, 9.8, 0), 3.1, "car_shade", 32)
    pieces.append(shapes.finish(opening, 0.12))
    half = [(-26.8, 0), (-28.2, 1.2), (-29.6, 2.6), (-30.6, 3.0), (-31.5, 2.5), (-32.0, 1.2)]
    leaf = soft_outline(half + [(-32.2, 0)] + [(x, -z) for x, z in half[:0:-1]], 0.3, 36)
    under = ceiling(*leaf.T) - 0.2
    rings = [np.c_[leaf[:, 0], under - down, leaf[:, 1]] for down in (0.5, 0)]
    pieces.append(shapes.finish(shapes.skin("piece", rings, "car_shade"), 0))
    inside = merge("car_inside", pieces)
    inside.data.transform(Matrix.Scale(1 / FINAL_SCALE, 4))  # build() scales the whole car once more
    return inside


# ---------------------------------------------------------------- print


def build_print(body):
    """The print: outlines drawn from above, cut out of the triangles of the shell and laid PRINT_LIFT above them.

    So the print follows every bend of the shell and no two faces lie in the same place. Where colours overlap, white
    covers yellow and yellow covers black. The small brand logo between the checks on the roof is left out on purpose."""
    mesh = body.data
    mesh.calc_loop_triangles()
    places = shapes.from_blender([vertex.co for vertex in mesh.vertices])
    directions = shapes.from_blender([vertex.normal for vertex in mesh.vertices]) * shapes.SCALE
    triangles = np.array([triangle.vertices[:] for triangle in mesh.loop_triangles])
    a, b, c = (places[triangles[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    centres = (a + b + c) / 3
    outside = (normals[:, 1] > 0.05) & (centres[:, 1] > lowest_print(centres))
    print_data = shapes.read_data("car_print.json")
    order = ("clear", "white", "yellow", "black")  # clear: holes in the white
    layers = [(colour, np.array(outline) / FINAL_SCALE) for colour in order for outline in print_data[colour]]
    everything = np.vstack([outline for _, outline in layers])
    low, high = everything.min(0) - 0.1, everything.max(0) + 0.1
    seen = np.stack([a[:, [0, 2]], b[:, [0, 2]], c[:, [0, 2]]], 1)
    near = (seen.max(1) > low).all(1) & (seen.min(1) < high).all(1)
    triangles = triangles[outside & near]
    used, corners = np.unique(triangles, return_inverse=True)
    corners = corners.reshape(-1, 3)
    points = places[used][:, [0, 2]].tolist()
    faces = [counterclockwise(triangle.tolist(), points) for triangle in corners]
    for _, outline in layers:
        numbers = list(range(len(points), len(points) + len(outline)))
        points += outline.tolist()
        faces.append(counterclockwise(numbers, points))
    points = [Vector(point) for point in points]
    points, _, pieces, _, _, sources = delaunay_2d_cdt(points, [], faces, 1, 1e-6)
    count = len(corners)
    parts = {colour: ([], [], []) for colour in ("white", "black", "yellow")}
    for piece, source in zip(pieces, sources):
        below = [number for number in source if number < count]
        above = [number - count for number in source if number >= count]
        if not below or not above:
            continue
        if layers[min(above)][0] == "clear":
            continue
        found_points, found_faces, found_normals = parts[layers[min(above)][0]]
        first = len(found_points)
        for number in piece:
            weights = share_of_corners(points[number], places[triangles[below[0]]][:, [0, 2]])
            direction = weights @ directions[triangles[below[0]]]
            direction /= np.linalg.norm(direction)
            found_points.append(weights @ places[triangles[below[0]]] + direction * PRINT_LIFT)
            found_normals.append(direction)
        found_faces.append(list(range(first, first + len(piece)))[::-1])  # its upper side looks outwards
    for colour, (found_points, found_faces, found_normals) in parts.items():
        lay_print("car_print_" + colour, found_points, found_faces, found_normals)


def counterclockwise(face, points):
    """delaunay_2d_cdt() needs to know which side of an outline is its inside"""
    corners = np.array([points[number] for number in face])
    following = np.roll(corners, -1, axis=0)
    return face if (corners[:, 0] * following[:, 1] - corners[:, 1] * following[:, 0]).sum() > 0 else face[::-1]


def lowest_print(places):
    """the print lies on the outer side of the wall: no triangle of its inner side reaches this height"""
    x, z = places[:, 0], places[:, 2]
    return top_height(x, z) - WALL * 0.5


def share_of_corners(point, triangle):
    """how much each corner of a flat triangle counts at a point"""
    (ax, ay), (bx, by), (cx, cy) = triangle
    whole = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    first = ((by - cy) * (point[0] - cx) + (cx - bx) * (point[1] - cy)) / whole
    second = ((cy - ay) * (point[0] - cx) + (ax - cx) * (point[1] - cy)) / whole
    return np.array([first, second, 1 - first - second])


def lay_print(name, points, faces, normals):
    """one colour of the print, shaded like the shell below it"""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(shapes.to_blender(points).tolist(), [], faces)
    mesh.materials.append(shapes.material(name))
    mesh.shade_smooth()
    mesh.normals_split_custom_set_from_vertices((shapes.to_blender(normals) / shapes.SCALE).tolist())
    new = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(new)
    return new


def wheel_plate(outlines, back, front, side, colour):
    """Plate with holes on a wheel, between two depths. outlines: the outer one first, then the holes.

    The plate is a flat dish: the depths count at the hub, and towards the rim it rises by 0.85."""
    outlines = [np.array(outline, float) for outline in outlines]
    points = np.vstack(outlines)
    rise = 0.85 * np.clip((np.linalg.norm(points, axis=1) - 1.2) / (RIM_RADIUS - 1.2), 0, 1)
    count = len(points)
    faces = tessellate_polygon([[Vector((a, b, 0)) for a, b in outline] for outline in outlines])
    faces = [list(face) for face in faces]
    faces += [[number + count for number in face[::-1]] for face in faces]
    first = 0
    for outline in outlines:
        size = len(outline)
        for i in range(size):
            this, following = first + i, first + (i + 1) % size
            faces.append([this, following, count + following, count + this])
        first += size
    points = np.vstack([np.c_[points, side * (depth + rise)] for depth in (front, back)])
    return shapes.finish(shapes.mesh_object("piece", points, faces, colour), 0)


def tyre(side):
    """tyre and rim as one turned piece, with two rows of notches in the tread"""
    half = TYRE_WIDTH / 2
    back = 0.2 - half  # build.py puts the centre of a wheel midway between back and front; the films rely on that place
    # fmt: off
    profile = [  # (radius, depth) from the middle of the back over the tread to the middle of the front
        (0, back), (5.6, back), (6.15, back + 0.2), (WHEEL_RADIUS, back + 0.65), (WHEEL_RADIUS, -0.12),
        (WHEEL_RADIUS, 0.12), (WHEEL_RADIUS, half - 0.5), (6.3, half - 0.12), (6.12, half), (5.95, half),
        (RIM_RADIUS, half - 0.15), (RIM_RADIUS, half - 1.95), (0, half - 1.95)]
    # fmt: on
    in_sector = (0, 6.25, 6.75, 15.75, 16.25, 22.5, 28.75, 29.25, 38.25, 38.75)
    turns = np.radians([45 * sector + angle for sector in range(8) for angle in in_sector])
    points = []
    for turn in turns:
        angle = np.degrees(turn) % 45
        for k, (radius, depth) in enumerate(profile):
            if (2 <= k <= 4 and 6.5 < angle < 16) or (5 <= k <= 7 and 29 < angle < 38.5):
                radius = min(radius, WHEEL_RADIUS - 0.38)
            points.append((radius * math.cos(turn), radius * math.sin(turn), depth * side))
    corners = len(profile)
    faces = []
    for i in range(len(turns)):
        this, following = i * corners, (i + 1) % len(turns) * corners
        faces += [[this + k, this + k + 1, following + k + 1, following + k] for k in range(corners - 1)]
    return shapes.finish(shapes.mesh_object("piece", points, faces, "car_wheel"), 0)


def ribbon(line, width):
    """outline of a line of even width, drawn flat; line: its middle, from one end to the other"""
    line = np.asarray(line, float)
    along = np.gradient(line, axis=0)
    across = np.c_[-along[:, 1], along[:, 0]] / np.linalg.norm(along, axis=1, keepdims=True) * width / 2
    return np.vstack([line + across, (line - across)[::-1]])


def build_wheel(name, centre, side):
    """One wheel, built round its own centre. side: +1 right, -1 left; the outer face is at side * TYRE_WIDTH / 2."""
    face, floor = TYRE_WIDTH / 2 - 1.02, TYRE_WIDTH / 2 - 1.67  # depth of the spokes and of the windows between them

    def turned(points, turn):
        """(outwards from the axle, sideways) -> place on the face of the wheel"""
        points = np.array(points, float)
        return points @ np.array([(math.cos(turn), math.sin(turn)), (-math.sin(turn), math.cos(turn))])

    def circle(radius):
        return [(radius * math.cos(a), radius * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 40, endpoint=False)]

    def disc(back, front, radius, colour, corners):
        return shapes.cylinder("piece", (0, 0, side * back), (0, 0, side * front), radius, colour, corners)

    # a window is a wedge that opens towards the tyre; a black line runs along three of its sides
    inner = round_corners([(5.13, 1.67), (2.28, 0.53), (2.28, -0.53), (5.13, -1.67)], 0.7, 4)[5:-5]
    line = np.vstack([(5.15, 1.68), inner, (5.15, -1.68)])
    arc = [(5.4 * math.cos(a), 5.4 * math.sin(a)) for a in np.linspace(-0.3, 0.3, 7)]
    turns = [np.pi / 2 + k * 2 * np.pi / 5 for k in range(5)]
    windows = [turned(np.vstack([line, arc]), turn) for turn in turns]
    spokes = [circle(RIM_RADIUS + 0.02), circle(1.1), *windows]
    pieces = [tyre(side), wheel_plate(spokes, floor, face, side, "car_wheel")]
    for turn in turns:
        pieces.append(wheel_plate([turned(ribbon(line, 0.4), turn)], face - 0.2, face + 0.06, side, "car_wheel_line"))
    pieces += [
        wheel_plate([circle(RIM_RADIUS - 0.02), circle(0.9)], floor - 0.2, floor + 0.05, side, "car_wheel_deep"),
        shapes.finish(disc(face - 0.7, face + 0.12, 1.15, "car_wheel", 20), 0.1),
        shapes.finish(disc(face, face + 0.3, 0.68, "silver", 16), 0.1),
    ]
    wheel = merge(name, pieces)
    wheel.location = shapes.to_blender([centre])[0]
    return wheel


def build_axles():
    axles = []
    for x in (AXLE, -AXLE):
        start, end = (x, WHEEL_RADIUS, -10.3), (x, WHEEL_RADIUS, 10.3)
        axles.append(shapes.finish(shapes.cylinder("piece", start, end, 0.55, "silver", 16), 0))
    return merge("car_axles", axles)


def build():
    for colour in SHINY:  # shinier than the plastic of the track
        look = shapes.shader(shapes.material(colour)).inputs
        look["Roughness"].default_value = 0.15
        look["Coat Weight"].default_value = 0.5
        look["Coat Roughness"].default_value = 0.08
    build_print(build_shell())
    build_inside()
    build_base()
    build_chrome()
    build_axles()
    for name, x, side in (("FL", AXLE, -1), ("FR", AXLE, 1), ("RL", -AXLE, -1), ("RR", -AXLE, 1)):
        build_wheel("car_wheel" + name, (x, WHEEL_RADIUS, side * (WHEEL_OUTSIDE - TYRE_WIDTH / 2)), side)
    for obj in list(bpy.data.objects):
        obj.data.transform(Matrix.Scale(FINAL_SCALE, 4))
        obj.location = obj.location * FINAL_SCALE
    bpy.context.view_layer.update()
