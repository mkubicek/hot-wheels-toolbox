"""The orange loop with its clips, foot and brackets, and the green loop end with the splash screen.

Numbers from  data/loop_road.json    middle line of the road
              data/loop_splash.json  outlines and bend of the splash screen
Started by    build.py

The whole loop lies in one flat plane, and "right" is the same direction all the way round. A place on the road is
given as (station, sideways, height) in mm: station = length along the road, sideways = to the right of the middle,
height = above the road surface, so on the outside of the loop heights are negative. The tables below hold the
cross-section measured in the photos at some stations; everything between them is filled in.
"""

import math

import bmesh
import numpy as np
import shapes

THICKNESS = 1.75  # of the road
JOINTS = (96.5, 352.5, 607.6)  # stations where two orange pieces meet

# fmt: off
# Inside of the right half, from the middle of the floor up the wall: (sideways, height) at every station of the list.
FLOOR_STATIONS = [-12, 60, 96.5, 137, 160, 195, 251, 290, 808, 850, 867]
FLOOR_LINES = [
    [(0, 0), (4, 0), (8, 0.2), (12, 0.9), (15.5, 2.2), (18.3, 3.9), (19.5, 5.2), (20.2, 7)],
    [(0, 0), (4, 0), (8, 0.25), (11.5, 1), (14.5, 2.2), (17, 3.8), (18.2, 5), (18.9, 6.8)],
    [(0, 0), (4, 0.1), (8, 0.5), (11, 1.3), (13.7, 2.6), (16, 4.3), (17.2, 5.8), (17.8, 8)],
    [(0, 0), (4, 0.25), (8, 1.1), (11, 2.2), (13.5, 3.6), (15.5, 5.2), (16.4, 6.7), (16.9, 9)],
    [(0, 0), (4, 0.3), (8, 1.35), (11, 2.7), (13.3, 4.2), (15, 5.9), (15.9, 7.5), (16.5, 10)],
    [(0, 0), (4, 0.35), (8, 1.5), (11, 3), (13.2, 4.7), (14.9, 6.7), (15.8, 8.6), (16.4, 11)],
    [(0, 0), (4, 0.25), (8, 1.05), (11, 2.3), (13.3, 3.8), (15, 5.5), (16, 7.1), (16.6, 9.6)],
    [(0, 0), (4, 0.15), (8, 0.75), (11, 1.85), (13.3, 3.25), (15, 4.8), (16.1, 6.4), (16.7, 8.8)],
    [(0, 0), (4, 0.15), (8, 0.75), (11, 1.85), (13.3, 3.25), (15, 4.8), (16.1, 6.4), (16.7, 8.8)],
    [(0, 0), (4, 0.25), (7.9, 1.2), (9.3, 3), (12.2, 4.35), (14.6, 5.4), (16.2, 6.4), (16.7, 8.8)],
    [(0, 0), (4, 0.25), (8, 1.4), (9, 3.7), (12, 4.7), (14.5, 5.6), (16.3, 6.45), (16.7, 8.8)],
]
EDGE_STATIONS = [-12, 50, 96.5, 113, 137, 160, 183, 206, 229, 251, 273, 868]  # lower outer edge of the wall
EDGE_SIDEWAYS = [26.3, 23.5, 20.6, 19.4, 17.9, 16.9, 16.7, 16.9, 17.2, 17.3, 17.3, 17.3]
EDGE_HEIGHT = [0.2, 2.8, 3, 3.2, 4.6, 5.4, 5.8, 6.4, 6.4, 6.1, 5.7, 5.7]
RIM_STATIONS = [-15, 50, 80, 104, 130, 150, 810, 868]  # outer edge of the rim
RIM_SIDEWAYS = [33.1, 28.7, 26.2, 24.1, 22.9, 22.8, 23.1, 22.6]
OVERHANG_STATIONS = [-12, 60, 96, 150, 230, 868]  # how far the rim sticks out over the wall
OVERHANG = [1.4, 1.5, 1.9, 3.4, 4.9, 4.9]

# The same for the green loop end, by the coordinate a: joint to the orange loop at 23.8, take-off edge at -91.6.
GREEN_A = [-91.6, -70, -40, 0, 23.8]
GREEN_FLOOR_LINES = [
    [(0, 0), (4, 0.2), (8.3, 1.05), (8.8, 4.0), (12, 4.1), (15, 4.2), (17, 4.4), (17.3, 6)],
    [(0, 0), (4, 0.2), (8.3, 1.05), (8.8, 4.0), (12, 4.1), (15, 4.2), (17, 4.4), (17.3, 6)],
    [(0, 0), (4, 0.2), (8.3, 1.05), (8.8, 3.95), (12, 4.1), (15, 4.35), (17, 4.8), (17.3, 6.4)],
    [(0, 0), (4, 0.25), (8.1, 1.3), (8.9, 3.8), (12, 4.45), (14.7, 5.2), (16.5, 6), (17, 7.6)],
    FLOOR_LINES[-1],
]
GREEN_EDGE_SIDEWAYS = [18.7, 18.5, 18, 17.4, 17.3]
GREEN_EDGE_HEIGHT = [2.5, 2.7, 3.6, 5.2, 5.7]
GREEN_RIM_HEIGHT = [15.7, 15.7, 15.7, 16, 16.3]
GREEN_RIM_A = [-91.6, -68.3, -66.1, -40, 0, 23.8]
GREEN_RIM_OUTSIDE = [18.75, 30.7, 25.2, 24.2, 23.2, 22.6]
GREEN_RIM_INSIDE = [17.45, 17.4, 17.4, 17.3, 17, 16.75]
# fmt: on


# ---------------------------------------------------------------- helpers


class Road:
    """Middle line of a road. place() turns (station, sideways, height) into a point of the toy."""

    def __init__(self, data, colour):
        table = {name: np.array(values, float) for name, values in data[colour].items()}
        self.plane_a, self.plane_b, self.right = (np.array(data[k], float) for k in ("plane_a", "plane_b", "right"))
        self.station, self.a, self.b, self.c = (table[k] for k in ("station", "a", "b", "c"))
        self.angle, self.rim = table["angle"], table.get("rim")

    def at(self, values, station):
        return np.interp(station, self.station, values)

    def place(self, station, sideways, height):
        """Numbers or arrays of the same shape. Beyond its ends the road goes straight on."""
        numbers = (np.asarray(value, float) for value in (station, sideways, height))
        station, sideways, height = np.broadcast_arrays(*numbers)
        beyond = station - np.clip(station, self.station[0], self.station[-1])
        angle = self.at(self.angle, station)
        a = self.at(self.a, station) + np.cos(angle) * beyond + np.sin(angle) * height
        b = self.at(self.b, station) + np.sin(angle) * beyond - np.cos(angle) * height
        c = self.at(self.c, station) + sideways
        return a[..., None] * self.plane_a + b[..., None] * self.plane_b + c[..., None] * self.right

    def point(self, a, b, c):
        """point from its coordinates in the plane of the loop"""
        return a * self.plane_a + b * self.plane_b + c * self.right


def finish(obj, bevel=0.5, segments=2):
    return shapes.even_light(shapes.finish(obj, bevel, segments), 80)


def curve(places, values):
    """a table as a function: value at any place, straight lines between the entries"""
    return lambda place: float(np.interp(place, places, values))


def between_rows(place, places, rows):
    """like curve(), but the entries are whole lists of points"""
    i = int(np.clip(np.searchsorted(places, place) - 1, 0, len(places) - 2))
    share = np.clip((place - places[i]) / (places[i + 1] - places[i]), 0, 1)
    return (1 - share) * np.asarray(rows[i], float) + share * np.asarray(rows[i + 1], float)


def ease(x):
    """from 0 to 1 with a soft start and a soft end"""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def drawn_in(outline, distance):
    """closed outline made smaller by distance on all sides"""
    outline = np.asarray(outline, float)
    edges = np.roll(outline, -1, 0) - outline
    edges /= np.maximum(np.linalg.norm(edges, axis=1, keepdims=True), 1e-9)
    x, y = outline.T
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    inwards = np.c_[-edges[:, 1], edges[:, 0]] * np.sign(area)
    before = np.roll(inwards, 1, 0)
    corner = np.maximum(1 + (inwards * before).sum(1), 0.5)
    return outline + (inwards + before) * (distance / corner)[:, None]


def road_box(road, name, stations, sideways, heights, colour="orange"):
    """box that sits on the road: from-to along the road, from-to sideways, from-to in height"""
    (x0, x1), (y0, y1) = sideways, heights
    outline = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
    return shapes.skin(name, [road.place(station, *outline.T) for station in stations], colour)


def side_letter(side):
    return "R" if side > 0 else "L"


# ---------------------------------------------------------------- cross-section of the orange road


def dome(edge_x, edge_y):
    """the rounded underside of the right half, from the lower edge of the wall to the middle"""
    radius = arch_radius(edge_x, edge_y)
    line = [(edge_x + 0.12, edge_y + 0.4), (edge_x - 0.3, edge_y - 0.3 * edge_x / radius)]
    for share in (0.84, 0.66, 0.46, 0.23):
        line.append((edge_x * share, radius - THICKNESS - math.sqrt(radius * radius - (edge_x * share) ** 2)))
    return line + [(0, -THICKNESS)]


def arch_radius(edge_x, edge_y):
    """radius of the arch through the middle of the underside and the lower edge of the wall"""
    return (edge_x * edge_x + (edge_y + THICKNESS) ** 2) / (2 * (edge_y + THICKNESS))


def both_halves(half):
    return np.vstack([half, (half * [-1, 1])[1:-1][::-1]])


def orange_outline(road, station):
    """closed cross-section (sideways, height) of the orange road at a station"""
    rim_height = float(road.at(road.rim, station))
    floor = between_rows(station, FLOOR_STATIONS, FLOOR_LINES)
    outside = float(np.interp(station, RIM_STATIONS, RIM_SIDEWAYS))
    inside = outside - 5.85
    wall = outside - float(np.interp(station, OVERHANG_STATIONS, OVERHANG))
    rim = [
        (inside - 0.12, rim_height - 0.9),
        (inside + 0.15, rim_height - 0.25),
        (inside + 0.7, rim_height),
        (outside - 0.7, rim_height),
        (outside - 0.15, rim_height - 0.25),
        (outside, rim_height - 0.8),
        (outside, rim_height - 2.1),
        (outside - 0.25, rim_height - 2.55),
        (max(wall + 0.25, outside - 1), rim_height - 2.75),
        (wall, rim_height - 3.2),
    ]
    edge = (
        float(np.interp(station, EDGE_STATIONS, EDGE_SIDEWAYS)),
        float(np.interp(station, EDGE_STATIONS, EDGE_HEIGHT)),
    )
    return both_halves(np.array(floor.tolist() + rim + dome(*edge)))


def underside(station, sideways):
    """height of the outside of the loop below the road, a negative number"""
    edge_x = np.interp(station, EDGE_STATIONS, EDGE_SIDEWAYS)
    edge_y = np.interp(station, EDGE_STATIONS, EDGE_HEIGHT)
    radius = arch_radius(edge_x, edge_y)
    return radius - THICKNESS - np.sqrt(np.maximum(radius * radius - np.minimum(np.abs(sideways), edge_x) ** 2, 0))


def wall_line(station):
    """outside of the wall at a station: (sideways, height) of its lower edge and its place just below the rim"""
    edge_x = np.interp(station, EDGE_STATIONS, EDGE_SIDEWAYS)
    edge_y = np.interp(station, EDGE_STATIONS, EDGE_HEIGHT)
    top = np.interp(station, RIM_STATIONS, RIM_SIDEWAYS) - np.interp(station, OVERHANG_STATIONS, OVERHANG)
    return edge_x, edge_y, top


def road_piece(road, name, first, last, lean=0.0):
    """One piece of the road with slightly rounded ends. lean: its lower end is cut slantwise, the rim comes first."""
    inner = np.linspace(first + 2, last - 2, max(2, int((last - first - 4) / 6.0) + 1))
    stations = np.r_[first, first + 0.35, inner, last - 0.35, last]
    rings = []
    for i, station in enumerate(stations):
        outline = orange_outline(road, station)
        if i in (0, len(stations) - 1):
            outline = drawn_in(outline, 0.3)
        shift = -lean * np.clip(outline[:, 1], -2, 30) * max(0, 1 - (station - first) / 40)
        rings.append(road.place(station + shift, outline[:, 0], outline[:, 1]))
    return shapes.skin(name, rings, "orange")


# ---------------------------------------------------------------- clips over the joints


def latch(road, name, joint, distances, horn, valley, flank, middle, sleeve=1.3, lean=0.0, colour="orange"):
    """Raised clip block on the outside of the loop: two horns with a valley between them.

    All its lines are functions of the distance t from the joint, in mm along the road:
    horn, valley  how far the horns and the valley stand out below the middle of the road
    flank         distances from the middle: foot of the valley wall, crest of the horn, foot of the flank, the curved
                  line where the flank gets steep, and if given how far that line stands out
    sleeve: thickness of the sleeve below the block (0 = none). lean: slope of the end face."""
    spots = [0, 4.5, 6.7, 7.3, 8.1, 9.2, 10.3, 11.1, 12, 13.2, 14.6]  # the 11 points of one half, 5 = crest
    rise = np.array([0, 0, 0, 0.3, 0.88, 1, 0.93, 0.72, 0.36, 0.1, 0])  # 0 = valley or foot, 1 = crest
    rings = []
    for t in distances:
        station = joint + t
        x = np.interp(spots, [0, 6.7, 9.2, 14.6], [0, *(line(t) for line in flank[:3])])
        surface = -underside(station, x) + sleeve
        ground = surface - 0.3
        crest = np.maximum(float(horn(t)), ground)
        grown = float(ease((t + 35) / 15)) if sleeve else 1.0  # the valley grows out of the sleeve
        bottom = (1 - grown) * (ground + 0.1) + grown * np.maximum(float(valley(t)), ground)
        foot = np.where(np.arange(11) < 5, bottom, ground)
        out = foot + (crest - foot) * rise
        out[10] = ground[10]
        # the flank: flat from the sleeve up to the curved line, a small step there, then steep up to the crest
        bend_x = flank[3](t)
        lowest = flank[4](t) if len(flank) > 4 else -9
        bend_out = min(max(surface[10] + (x[10] - bend_x) * 1.72, lowest), crest[5] - 1.2)
        step = float(np.clip((crest[5] - ground[5] - 1.5) / 4, 0, 1))
        near_x = bend_x - 0.15 + 0.8 * step
        drop = crest[5] - bend_out - 0.45 * step
        x[6:10] = x[5] + 0.4 * (near_x - x[5]), near_x, bend_x, (bend_x + x[10]) / 2
        out[6:10] = crest[5] - 0.22 * drop, bend_out + 0.45 * step, bend_out, (bend_out + surface[10]) / 2
        out[5:10] = np.maximum(out[5:10], -underside(station, x[5:10]) + sleeve - 0.3)
        if lean and t > -9:  # flat side faces next to the clip
            x[6:10] = x[5] + (x[10] - x[5]) * np.array([0.12, 0.35, 0.6, 0.85])
            out[6:10] = crest[5] + (surface[10] - crest[5]) * np.array([0.06, 0.3, 0.57, 0.84])
        inner_x = np.linspace(0, x[10], 11)
        inner_y = underside(station, inner_x) + 0.45
        ring_x = np.r_[x, inner_x[::-1], -inner_x[1:], -x[::-1][:-1]]
        ring_y = np.r_[-out, inner_y[::-1], inner_y[1:], -out[::-1][:-1]]
        shift = lean * (crest[5] + ring_y) if t == distances[-1] else 0
        rings.append(road.place(station + shift, ring_x + middle, ring_y))
    return shapes.skin(name, rings, colour)


def arrow(road, name, joint, middle, start, half_width, tip, height, height_at_tip):
    """V-shaped wall on the next piece that points up the road, from start to tip (mm after the joint)."""
    steepness = (tip - start) / half_width
    low = height_at_tip + THICKNESS

    def top(t):
        return -low - (height - low) * min(1.1, (tip - t) / (tip - start))

    def prism(corners, inner, outer):
        return [[road.place(joint + t, middle + x, end(t, x)) for t, x in corners] for end in (inner, outer)]

    corners = [(start, half_width), (start, -half_width), (tip, 0)]
    solid = prism(corners, lambda t, x: underside(joint + t, x) + 0.45, lambda t, x: top(t))
    obj = shapes.skin(name + "arrow", solid, "orange")
    reach = half_width - 1.25 + 1 / steepness
    corners = [(start - 1, reach), (start - 1, -half_width + 1.25 - 1 / steepness), (tip - 1.25 * steepness, 0)]
    hollow = prism(corners, lambda t, x: underside(joint + t, x) - 0.3, lambda t, x: -14.0)
    shapes.cut(obj, shapes.skin("cutter", hollow, "orange"))
    finish(obj, 0.2, 1)


def collar_tongue(road, name, joint, middle, end, colour):
    """flat tongue on the back of a sleeve, free at its first 18 mm"""
    across = np.array([-1, -0.985, -0.93, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 0.93, 0.985, 1])
    rings = []
    for t in [-41.8, -41.5, -40.8, -39.6, -38, -32, -23.4, -22.4, -16, -8, -1, end - 0.45, end]:
        station, from_tip, free = joint + t, t + 41.8, t < -23
        half_width = 16.8 - (3.2 - math.sqrt(max(0, 3.2**2 - (3.2 - min(from_tip, 3.2)) ** 2))) - (0 if free else 0.85)
        thickness = 1.3 * math.sqrt(min(1, 0.12 + from_tip / 1.2))
        if t == end:
            thickness = thickness * 0.75
        x = across * half_width
        y = underside(station, x)
        thin_edge = 1.0
        if free:
            thin_edge = np.where(np.abs(across) > 0.99, 0.35, np.where(np.abs(across) > 0.95, 0.85, 1))
        x = x + (middle if free else 0)
        outer, inner = road.place(station, x, y - thickness * thin_edge), road.place(station, x[::-1], y[::-1] + 0.5)
        rings.append(np.vstack([outer, inner]))
    finish(shapes.skin(name + "tongue", rings, colour), 0)


def collar_side(road, name, joint, end, side, colour):
    """side panel of a sleeve, on the outside of one wall"""
    rings = []
    for i, t in enumerate((-24.4, -23.6, -21.9, -18.9, -13, -6, end - 0.45, end)):
        station = joint + t
        rim = float(road.at(road.rim, station))
        edge_x, edge_y, wall_top = wall_line(station)
        top = edge_y + (rim - 3 - edge_y) * min(1, 0.2 + 0.8 * ease(i / 3.0))

        def wall(height):
            return edge_x + (wall_top - edge_x) * (height - edge_y) / (rim - 3.2 - edge_y)

        thickness = 1.25 if 0 < i < 7 else 0.85
        half = (edge_y + top) / 2
        outer = [
            (edge_x - 1.5, underside(station, edge_x - 1.5) - thickness),
            (wall(edge_y) + thickness, edge_y),
            (wall(half) + thickness, half),
            (wall(top) + thickness, top - 0.5),
            (wall(top) + thickness * 0.6, top),
        ]
        inner = [
            (wall(top) - 0.4, top),
            (wall(edge_y) - 0.35, edge_y + 0.1),
            (edge_x - 2.2, underside(station, edge_x - 2.2) + 0.5),
        ]
        outline = np.array(outer + inner)
        rings.append(road.place(station, side * outline[:, 0], outline[:, 1]))
    finish(shapes.skin(name + "side" + side_letter(side), rings, colour), 0.3, 1)


def collar(road, number, joint):
    """Clip over the joints 2 to 4: a sleeve of a tongue and two side panels, a latch with a window, and an arrow.
    The clip of joint 4 belongs to the green loop end."""
    name, middle = f"loop_collar{number}_", -0.5
    end = 3.0 if number in (2, 3) else -0.15
    colour = "green" if number == 4 else "orange"
    collar_tongue(road, name, joint, middle, end, colour)
    for side in (-1, 1):
        collar_side(road, name, joint, end, side, colour)

    # fmt: off
    # valley with a ramp up to the clip window; two slots free a springy tongue above it
    crest = curve([-39, -36, -28, -18, -6, 3.1], [11.8, 11.5, 10.1, 8.7, 8.3, 7.5])
    to_bend = ([-38, -34, -24, -12, -6, 0, 3.1], [0.8, 2.0, 2.4, 2.7, 3.2, 2.2, 1.0])
    block = latch(
        road, name + "latch", joint,
        distances=[-39.6, -38.6, -36.4, -34, -31, -27, -22.5, -18.7, -17.7, -14, -9, -4.6, -3.6, 0, 2.6, 3.1],
        horn=curve(
            [-39.5, -38, -36.3, -31, -25, -13, -9, -5, 1.5, 3.1], [0.3, 0.8, 2.4, 7, 9.3, 10, 11.4, 12.2, 12.8, 13]),
        valley=curve([-39.5, -34, -18.2, -4.3, 3.1], [3.2, 3.5, 4.4, 11.8, 12.5]),
        flank=(
            curve([-39, -18, 3.1], [7.4, 7.1, 6.4]),
            crest,
            curve([-39, -30, 3.1], [14.6, 15, 14.8]),
            lambda t: float(crest(t) + between_rows(t, *to_bend)),
        ),
        middle=middle, colour=colour,
    )
    # fmt: on

    def box(name, first, last, left, right, low, high, colour=colour):
        stations, sideways = (joint + first, joint + last), (middle + left, middle + right)
        return road_box(road, name, stations, sideways, (low, high), colour)

    shapes.cut(
        block,
        box("cutter", -7, -4.6, -5.45, 5.45, -15, -6.8),
        box("cutter", 1.7, 5, -5.8, 5.8, -20, -THICKNESS - 0.4),
        box("cutter", -11.7, -6.6, -5.45, -3.85, -15, -5.6),
        box("cutter", -11.7, -6.6, 3.85, 5.45, -15, -5.6),
    )
    finish(block, 0.3, 1)
    finish(box(name + "bridge", -7.6, -4.1, -0.45, 0.45, -10.4, -6.6), 0.15, 1)
    if number == 2:
        sideways = [middle - 0.5, middle + 0.5, middle + 0.5, middle - 0.5]
        rings = [
            road.place(joint + t, sideways, [-out + 0.5, -out + 0.5, -out - 0.5, -out - 0.5])
            for t, out in ((-18.8, 4.2), (-17.6, 4.7), (-8.2, 9.7))
        ]
        finish(shapes.skin(name + "rib", rings, "orange"), 0.15, 1)
    if number == 4:
        finish(box(name + "hook", -6.6, -4.9, -4.6, 4.6, -9.6, -6.6, "orange"), 0.25, 1)
    if number < 4:
        arrow(road, name, joint, middle, 1.0, 6.2, 12.2, height=5.4, height_at_tip=0.5)


def first_clip_sleeve(road, name, joint):
    """box-shaped sleeve round the upper end of the start piece"""
    rings = []
    for t in (-26.9, -26.5, -24.5, -22, -19.5, -17, -11.5, -6, -0.6, -0.15):
        station = joint + t
        below_rim = float(road.at(road.rim, station)) - 3
        edge_x, edge_y, wall_top = (float(value) for value in wall_line(station))

        def wall(height):
            return edge_x + (wall_top - edge_x) * (height - edge_y) / (below_rim - 0.2 - edge_y)

        top = float(np.clip(1.5 + 3.3 * (t + 26), edge_y + 0.5, below_rim))
        thickness = 0.9 if t in (-26.9, -0.15) else 1.25
        corner_x, corner_y = curve([-26.7, 0], [22.3, 20.8])(t), curve([-26.7, 0], [-4.4, -2.2])(t)
        outer = np.array(
            [
                (wall(top) + thickness * 0.6, top),
                (wall(top) + thickness, top - 0.4),
                (wall(edge_y) + thickness, edge_y),
                (corner_x + thickness - 1.25, corner_y + 1.1),
                (corner_x + thickness - 2, corner_y + 1.25 - thickness),
            ]
        )
        inner = np.array(
            [
                (wall(top) - 0.4, top),
                (wall(edge_y) - 0.35, edge_y + 0.1),
                (edge_x - 2.2, underside(station, edge_x - 2.2) + 0.5),
                (0, underside(station, 0.0) + 0.5),
            ]
        )
        mirror = np.array([-1, 1])
        ring = np.vstack([outer, (outer * mirror)[::-1], inner * mirror, inner[:3][::-1]])
        rings.append(road.place(station, *ring.T))
    return shapes.skin(name + "sleeve", rings, "orange")


def first_clip(road, joint):
    """Clip at the first joint: a box-shaped sleeve, two long blunt horns on its back and a bridge between them.
    The sloping upper face of the bridge holds the clip."""
    name, middle = "loop_collar1_", -0.8

    def side_profile(corners, left, right):
        """cutter with a side view given as (distance from the joint, height)"""
        rings = [[road.place(joint + t, middle + x, y) for t, y in corners] for x in (left, right)]
        return shapes.skin("cutter", rings, "orange")

    sleeve = first_clip_sleeve(road, name, joint)
    shapes.cut(sleeve, side_profile([(-29, -8), (-11.6, -8), (-11.6, 1.6), (-29, 1.6)], -6.3, 6.3))
    finish(sleeve, 0.4, 2)

    def slope(height):
        """where the sloping upper face is at this height"""
        return -5.3 + 0.57 * (12.6 + height)

    # fmt: off
    block = latch(
        road, name + "latch", joint,
        distances=[-39.2, -38.6, -37.4, -34, -29, -24, -18, -13, -12, -11.4, -8, -5.3],
        horn=curve([-39.2, -38.6, -37.4, -34, -24, -11.4, -5.3], [6.0, 8.6, 9.9, 10.9, 12.6, 13.9, 12.6]),
        valley=curve([-12, -11.4, -5.3], [0, 13.9, 12.6]),
        flank=(
            curve([-39, -30, -12, -5.3], [7.4, 6.4, 6.2, 5.6]),
            curve([-39, -34, -12, -5.3], [8.9, 8.6, 8.3, 7.3]),
            curve([-39, -34, -27, -11, -5.3], [10.6, 11.9, 12.3, 12.6, 12.4]),
            curve([-39, -34, -27, -20, -11, -5.3], [9.7, 10.8, 11.4, 11.0, 11.3, 10.2]),
            curve([-39, -30, -11, -5.3], [4.5, 6.5, 7.0, 6.5]),
        ),
        middle=middle, sleeve=0.0, lean=0.57,
    )
    # fmt: on
    window = [(-14, -12.1), (-1.5, -11.9), (-1.5, -11.05), (slope(-11.05) - 1.5, -11.05), (slope(-4.4) - 1.5, -4.4)]
    slot = [(-6.6, -11.5), (3, -11.5), (3, -5.3), (slope(-5.3) - 2.6, -5.3)]
    shapes.cut(
        block,
        side_profile([*window, (-14, -4.4)], -5.0, 5.0),
        side_profile(slot, -4.85, -3.3),
        side_profile(slot, 3.3, 4.85),
    )
    finish(block, 0.35, 2)
    hook = road_box(road, name + "hook", (joint - 15, joint - 5.7), (middle - 4.7, middle + 4.7), (-11.3, -9.9))
    finish(hook, 0.25, 1)
    arrow(road, name, joint, middle, 0.2, 5.7, 7.6, height=5.0, height_at_tip=1.4)

    for side, x in ((-1, -18.9), (1, 17.9)):  # slim upright ribs that run up into the sleeve
        rings = []
        for station, width, height in (
            (46.6, 0.5, 0.3),
            (47.6, 0.8, 1.1),
            (54, 0.8, 1.3),
            (62, 0.8, 1.3),
            (71, 0.8, 1.3),
        ):
            y = underside(station, x)
            sideways = [x - width, x - width * 0.8, x + width * 0.8, x + width]
            rings.append(road.place(station, sideways, [y + 0.5, y - height, y - height, y + 0.5]))
        finish(shapes.skin(name + "rib" + side_letter(side), rings, "orange"), 0.25, 1)


# ---------------------------------------------------------------- other orange pieces


def on_road(road, corners, height):
    """corners (station, sideways) as points at one height above the road"""
    return [road.place(station, sideways, height) for station, sideways in corners]


def pocket(road):
    """Pocket on the right rim near the end of the loop, like the ones that hold the splash screen. It stays empty."""
    low = [(786.5, 18.4), (791.9, 31.6), (809.2, 34.9), (814, 18.4)]
    high = [(795.2, 21.6), (799, 33.2), (820.6, 33.8), (822.4, 21.6)]
    lip = [(786.7, 18.4), (791.85, 31.8), (810.6, 36.8), (815.5, 18.4)]
    finish(shapes.skin("loop_pocket", [on_road(road, low, 4.4), on_road(road, high, 16.1)], "orange"), 1.1, 3)
    finish(shapes.skin("loop_pocket_lip", [on_road(road, lip, 3.7), on_road(road, lip, 5.2)], "orange"), 0.4, 1)


def foot(road):
    """square sleeve behind the start piece, open to the back: it is pushed over a stub of the navy frame"""
    across = np.linspace(-21.3, 17.7, 9)
    rings = []
    for station in np.linspace(-10.8, 31.5, 10):
        share = (station + 10.8) / 42.3
        top = road.place(station, across, underside(station, across) + 0.7)
        low = road.plane_a * -218.0 + road.plane_b * (338.4 + 43.4 * share)
        low = low + np.outer(road.at(road.c, station) + across, road.right)
        rings.append(np.vstack([top, low[::-1]]))
    obj = shapes.skin("loop_foot", rings, "orange")
    # inside of the sleeve as (b, c), with five small ribs on the top
    c0 = road.c[0]
    left, right = c0 - 21.3 + 1.7, c0 + 17.7 - 1.7
    bottom, top = 338.8, 380.3
    hole = [(left, bottom), (right, bottom), (right, top)]
    for rib in range(5):
        shift = 5.9 * rib
        hole += [(right - 5.1 - shift, top), (right - 5.4 - shift, top - 1.6)]
        hole += [(right - 6.5 - shift, top - 1.6), (right - 6.8 - shift, top)]
    hole.append((left, top))
    back = [road.point(-225, b, c) for c, b in hole]
    front = [road.point(-204.5, b + 2.9 * (b == bottom), c) for c, b in hole]
    return finish(shapes.cut(obj, shapes.skin("cutter", [back, front], "orange")), 0.45, 1)


def splash_bracket(road, side):
    """pocket at the side of the start piece that takes one arm of the green splash guard, open to the back"""
    # corners (station, sideways): outer face low end and high end, then back along the end facet to the wall
    if side < 0:
        top = [(5.8, -43), (29.2, -50.1), (41.5, -28.5), (-2, -31)]
        low = [(8.2, -41.5), (33.4, -50.3), (43.1, -24.9), (4, -24.5)]
        top_height, low_height = 30.6, 19.5
        arm, rib = (2.1, -2.7), (-6.6, -0.6)
    else:
        top = [(12.6, 50.6), (37.2, 39.1), (42.5, 27.5), (1, 31)]
        low = [(16.7, 46.4), (41.7, 38.2), (43.2, 24.7), (6, 24.5)]
        top_height, low_height = 31.3, 18
        arm, rib = (-0.6, 0.5), (-10.2, 3.6)
    name = f"loop_bracket_{side_letter(side)}"
    obj = shapes.skin(name, [on_road(road, low, low_height), on_road(road, top, top_height)], "orange")
    hole = drawn_in((np.array(low, float) + np.array(top, float)) / 2, 2.0)
    hole[2:, 1] += side * 0.6
    cutter = [on_road(road, hole, low_height - 3), on_road(road, hole, top_height - 2.4)]
    shapes.cut(obj, shapes.skin("cutter", cutter, "orange"))

    # green end of the arm inside the pocket: a bar with two cheeks and a thin rib
    middle = hole.mean(0)
    along, across = np.array([0.28, 0.96]), np.array([0.96, -0.28])
    arm, rib = middle + arm, middle + rib
    blocks = (
        (arm, 4.0, 8.0, top_height - 5.2),
        (arm + 2.9 * across - 3.2 * along, 2.8, 1.6, top_height - 5.3),
        (arm + 2.9 * across + 3.2 * along, 2.8, 1.6, top_height - 5.3),
        (rib, 1.4, 6.2, top_height - 5.6),
    )
    for i, (centre, width, length, bottom) in enumerate(blocks):
        signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        corners = [centre + across * u * width / 2 + along * v * length / 2 for u, v in signs]
        rings = [on_road(road, corners, bottom), on_road(road, corners, top_height - 2.2 + 0.05 * i)]
        finish(shapes.skin(f"{name}_tab{i}", rings, "green"), 0.25, 1)
    finish(obj, 0.6)


def orange_loop(road):
    end, middle = road.station[-1], -0.5

    def slot(first, last, left, right, low, high):
        return road_box(road, "cutter", (first, last), (left + middle, right + middle), (low, high))

    start = road_piece(road, "loop_start", road.station[0], JOINTS[0] - 0.15, lean=0.11)
    shapes.cut(
        start,
        slot(-20, -2, -8.2, 7.6, -6, 2),
        slot(14.8, 23.6, -7.2, 6.6, -6, 3),
        slot(73.3, 80.1, -5.6, 5.4, -4, 3),
        slot(91.5, 97.5, -5.4, 5.3, -0.95, 3),
    )
    finish(start, 0)
    for i, (first, last) in enumerate(zip(JOINTS, (*JOINTS[1:], end))):
        finish(road_piece(road, f"loop_part{i + 1}", first + 0.15, last - 0.15), 0)
    first_clip(road, JOINTS[0])
    collar(road, 2, JOINTS[1])
    collar(road, 3, JOINTS[2])
    collar(road, 4, end)
    base = foot(road)
    shapes.cut(base, slot(-8.5, -2, -8.2, 7.6, -16, 2), slot(14.8, 23.6, -7.2, 6.6, -16, 3))
    finish(base, 0)
    pocket(road)
    for side in (-1, 1):
        splash_bracket(road, side)


# ---------------------------------------------------------------- green loop end


def green_outline(a):
    """closed cross-section (sideways, height) of the green road at the coordinate a"""
    floor = between_rows(a, GREEN_A, GREEN_FLOOR_LINES)
    tables = (GREEN_RIM_HEIGHT, GREEN_EDGE_SIDEWAYS, GREEN_EDGE_HEIGHT)
    height, edge_x, edge_y = (float(np.interp(a, GREEN_A, table)) for table in tables)
    outside = float(np.interp(a, GREEN_RIM_A, GREEN_RIM_OUTSIDE))
    inside = float(np.interp(a, GREEN_RIM_A, GREEN_RIM_INSIDE))
    soft = min(0.7, (outside - inside) * 0.45)
    wall = min(19.4, outside - 0.05)
    lip = min(1, outside - wall)
    rim = [
        (inside - 0.12, height - 0.9),
        (inside + 0.2 * soft, height - 0.3 * soft),
        (inside + soft, height),
        (outside - soft, height),
        (outside - 0.2 * soft, height - 0.3 * soft),
        (outside, height - soft),
        (outside, height - 1.7),
        (outside - 0.25 * lip, height - 2.1),
        (wall + 0.25 * lip, height - 2.2),
        (wall, height - 2.6),
    ]
    return both_halves(np.array(floor.tolist() + rim + dome(edge_x, edge_y)))


def floor_arrow(road, name, tip):
    """flat arrow on the floor of the loop end, drawn as a fine raised line; tip = station of its point"""

    def on_floor(station, sideways):
        return road.place(station, sideways, np.interp(np.abs(sideways), [0, 4, 8.3], [0, 0.2, 1.05]))

    corners = [(tip - 6.6, -6.6), (tip, 0.4), (tip - 6.6, 7.2), (tip - 13.4, 7.2), (tip - 6.9, 0.4), (tip - 13.4, -6.6)]
    corners = np.array(corners)
    eighths = np.arange(8)[:, None] / 8.0
    line = np.vstack([corners[i] + (corners[(i + 1) % 6] - corners[i]) * eighths for i in range(6)])
    station, sideways = line.T
    points = on_floor(station, sideways)
    normals = np.cross(on_floor(station + 0.1, sideways) - points, on_floor(station, sideways + 0.1) - points)
    above = road.place(station, sideways, 5.0) - points
    normals *= np.sign(np.sum(normals * above, axis=1, keepdims=True)) / np.linalg.norm(normals, axis=1, keepdims=True)
    ahead = np.roll(points, -1, 0) - points
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    along = ahead + np.roll(ahead, 1, 0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    side = np.cross(along, normals)
    side /= np.maximum(0.35, np.abs(np.sum(along * ahead, axis=1, keepdims=True)))
    rings = [
        [
            p - s * 0.38 - n * 0.3,
            p - s * 0.285 + n * 0.144,
            p + n * 0.24,
            p + s * 0.285 + n * 0.144,
            p + s * 0.38 - n * 0.3,
        ]
        for p, s, n in zip(points, side, normals)
    ]
    finish(shapes.skin(name, rings + rings[:1], "green", ends=False), 0)


def green_end(road):
    """Green road from the end of the loop to the edge of the second jump, its foot box and the socket of the splash
    screen."""
    end, middle = road.station[-1], road.c[-1]

    def station_at(a):
        return float(np.interp(-a, -road.a, road.station))

    def upright(name, corners, low, high):
        """solid between two heights b, over corners given as (a, c)"""
        rings = [[road.point(a, b, c) for a, c in corners] for b in (low, high)]
        return shapes.skin(name, rings, "green")

    def rectangle(first, last, half_width):
        return [
            (first, middle - half_width),
            (last, middle - half_width),
            (last, middle + half_width),
            (first, middle + half_width),
        ]

    def holes(bottom, notch_bottom):
        """two square holes through the road and the foot, and a notch on either side of the bridge between them"""
        through = [
            upright("cutter", rectangle(a0, a1, 7.8), bottom, 300) for a0, a1 in ((-77.2, -69.8), (-57.2, -48.4))
        ]
        notches = [
            upright("cutter", rectangle(a0, a1, 4.4), notch_bottom, 301) for a0, a1 in ((-70.4, -67.3), (-59.6, -56.6))
        ]
        return through + notches

    # the road, with closer sections where the wings of the rim begin
    stations = {0.15, 0.5, end - 0.35, end, station_at(-66.1), station_at(-68.3)}
    stations |= {station_at(a) for a in (-90, -84, -78, -73, -62, -57, -52)}
    stations |= set(np.linspace(3, station_at(-49), 12))
    stations = sorted(stations)
    rings = []
    for i, station in enumerate(stations):
        outline = green_outline(float(np.interp(station, road.station, road.a)))
        if i in (0, len(stations) - 1):
            outline = drawn_in(outline, 0.3)
        rings.append(road.place(station, outline[:, 0], outline[:, 1]))
    channel = shapes.skin("loop_end", rings, "green")
    for i, tip in enumerate((53.7, 72.0)):
        floor_arrow(road, f"loop_end_arrow{i}", tip)

    # the foot box: its top follows the underside of the road
    across = np.linspace(-11, 10.6, 9)
    rings = []
    for share in np.linspace(0, 1, 7):
        a = -47 - 29.5 * share
        radius = arch_radius(
            float(np.interp(a, GREEN_A, GREEN_EDGE_SIDEWAYS)), float(np.interp(a, GREEN_A, GREEN_EDGE_HEIGHT))
        )
        height = radius - THICKNESS - np.sqrt(radius * radius - across * across) + 0.7
        top = road.place(station_at(a), across, height)
        low = top + np.outer(277.5 - top @ road.plane_b, road.plane_b) + (1.5 + 0.5 * share) * road.plane_a
        rings.append(np.vstack([top, low[::-1]]))
    foot_box = shapes.skin("loop_end_foot", rings, "green")
    finish(shapes.cut(channel, *holes(288, 291)), 0)
    finish(shapes.cut(foot_box, *holes(286, 290.5)), 0.5)
    for i, (a0, a1) in enumerate(((-70.9, -67.1), (-59.8, -56.1))):  # hooks of the support in the notches
        surface = float(np.interp(-(a0 + a1) / 2, -road.a, road.b))
        finish(upright(f"loop_end_hook{i}", rectangle(a0, a1, 3.7), 288.6, surface - 1.2), 0.5)

    # socket box for the post of the splash screen, on the left rim
    top = [(-41.8, -100.2), (-33.6, -130), (-14.9, -130), (-7.2, -100.2)]
    low = [(-39, -100.2), (-30.8, -129.4), (-11.7, -129.4), (-4.2, -100.2)]
    hole = [(-20.2, -124.2), (-16.8, -111), (-24.4, -104.5), (-37.5, -106), (-33.3, -124.2)]
    rings = [
        [road.point(a, 305 + 0.19 * (a + 11.7), c) for a, c in low],
        [road.point(a, 324.9 + 0.17 * (a + 6), c) for a, c in top],
    ]
    socket = shapes.skin("loop_end_socket", rings, "green")
    finish(shapes.cut(socket, upright("cutter", hole, 311, 330)), 0.6)


# ---------------------------------------------------------------- splash screen


def round_corners(corners, outer_radius=1.7, inner_radius=1.0, steps=3):
    """closed outline with rounded corners, different for corners that stick out and corners that point inwards"""
    corners = np.asarray(corners, float)
    count = len(corners)
    x, y = corners.T
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    outline = []
    for i, corner in enumerate(corners):
        before, after = corners[i - 1] - corner, corners[(i + 1) % count] - corner
        length_before, length_after = np.linalg.norm(before), np.linalg.norm(after)
        before, after = before / length_before, after / length_after
        half_angle = math.acos(np.clip(before @ after, -1, 1)) / 2
        sticks_out = (before[1] * after[0] - before[0] * after[1]) * area > 0
        radius = outer_radius if sticks_out else inner_radius
        if half_angle > math.pi / 2 - 0.3:  # nearly straight: a wide arc
            radius = 30.0
        size = min(radius / math.tan(half_angle), 0.47 * length_before, 0.47 * length_after)
        radius = size * math.tan(half_angle)
        inwards = before + after
        inwards /= max(np.linalg.norm(inwards), 1e-9)
        centre = corner + inwards * radius / math.sin(half_angle)
        first, last = corner + before * size - centre, corner + after * size - centre
        turn = math.pi - 2 * half_angle
        pieces = steps if turn > 0.8 else 2 if turn > 0.3 else 1
        for k in range(pieces + 1):
            share = k / pieces
            if turn > 1e-3:
                arc = first * math.sin((1 - share) * turn) + last * math.sin(share * turn)
                outline.append(centre + arc / math.sin(turn))
            else:
                outline.append(corner)
    return [tuple(point) for point in outline]


class BentSheet:
    """The curved surface of the splash screen. A place on it: x along the axis, s round the outside, depth inwards."""

    def __init__(self, data):
        names = ("origin", "axis", "out_direction", "up_direction", "round", "out", "up")
        values = (np.array(data[name], float) for name in names)
        self.origin, self.axis, self.out_direction, self.up_direction, self.round, self.out, self.up = values
        self.slope_out, self.slope_up = np.gradient(self.out, self.round), np.gradient(self.up, self.round)

    def place(self, x, s, depth):
        x, s, depth = np.broadcast_arrays(*(np.asarray(value, float) for value in (x, s, depth)))
        tables = (self.out, self.up, self.slope_out, self.slope_up)
        out, up, slope_out, slope_up = (np.interp(s, self.round, table) for table in tables)
        point = self.origin + x[..., None] * self.axis
        point = point + (out - depth * slope_up)[..., None] * self.out_direction
        return point + (up + depth * slope_out)[..., None] * self.up_direction

    def depth(self, point):
        """how deep a point lies behind the outside of the sheet"""
        offset = np.asarray(point, float) - self.origin
        out, up = offset @ self.out_direction, offset @ self.up_direction
        i = np.hypot(self.out - out, self.up - up).argmin()
        return -((out - self.out[i]) * self.slope_up[i] - (up - self.up[i]) * self.slope_out[i])

    def plate(self, name, outlines, near, far, bevel):
        """flat plate with holes between two depths, bent onto the surface"""
        obj = shapes.plate(name, outlines, (0, 0, 0), (1, 0, 0), (0, 1, 0), far - near, "green", bevel)
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        heights = np.array([point[1] for point in outlines[0]])
        step = 6.0  # cut into strips, so that the plate can bend
        for height in np.arange(math.ceil(heights.min() / step) * step + 0.37, heights.max(), step):
            everything = mesh.verts[:] + mesh.edges[:] + mesh.faces[:]
            cut_at = (0, 0, height * shapes.SCALE)
            bmesh.ops.bisect_plane(mesh, geom=everything, dist=1e-6, plane_co=cut_at, plane_no=(0, 0, 1))
        flat = np.array([vertex.co[:] for vertex in mesh.verts]) / shapes.SCALE
        bent = shapes.to_blender(self.place(flat[:, 0], flat[:, 2], (near + far) / 2 + flat[:, 1]))
        for vertex, point in zip(mesh.verts, bent):
            vertex.co = point
        bmesh.ops.recalc_face_normals(mesh, faces=mesh.faces)
        mesh.to_mesh(obj.data)
        mesh.free()
        finish(obj, 0)


def splash_screen(road):
    data = shapes.read_data("loop_splash.json")
    sheet = BentSheet(data)
    holes = [round_corners(hole[::-1], 1.0, 1.7) for hole in data["holes"]]
    sheet.plate("loop_splash", [round_corners(data["sheet"]), *holes], 0, 3.8, 0.75)
    sheet.plate("loop_splash_leaf", [round_corners(data["leaf"], 1.2, 1.2)], -0.9, 1.2, 0.4)

    # the post from the socket box up into the sheet
    low, high = [], []
    for a, c in [(-20.7, -123.7), (-17.4, -111), (-24.6, -105.1), (-37, -106.6), (-32.8, -123.7)]:
        slant = -0.2 if a < -26 else -0.09

        def edge(b):
            return road.point(a + slant * (b - 322), b, c - 0.516 * (b - 322))

        outside, inside = 330.0, 395.0  # halving: where this edge is 1.6 mm behind the outside of the sheet
        for _ in range(30):
            half = (outside + inside) / 2
            if sheet.depth(edge(half)) > 1.6:
                outside = half
            else:
                inside = half
        low.append(edge(312.0))
        high.append(edge(outside))
    finish(shapes.skin("loop_splash_post", [low, high], "green"), 0.5)


def build():
    data = shapes.read_data("loop_road.json")
    orange, green = Road(data, "orange"), Road(data, "green")
    orange_loop(orange)
    green_end(green)
    splash_screen(green)
