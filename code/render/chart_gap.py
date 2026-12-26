# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2"]
# ///
"""Chart: jump 3 from the side, true to scale, track A and track B laid on top of each other.

    uv run code/render/chart_gap.py

Input    models/jfd12_track_and_car.glb, data/jump_3_shape.csv, data/render/typical_run_A.csv
Output   out/render/charts/gap_at_jump_3.png, 1600 x 900 pixels (figures/gap_at_jump_3.png)
Time     2 seconds

Measured on both tracks: the place of the landing edge and how steeply the road falls behind it. The shape of the
plates is a cut through the clean model of track A. So both landings are the same shape, moved to the measured
edge and tilted to the measured slope.

Frame of the drawing: mm from the edge of the ramp, first along the driving direction, then up.
"""

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle

import render_data as data
import style

CUT = -12.0  # mm: the cut lies this far left of the middle of the road, beside the slot in the road
PLATE_THICKNESS = 2.2  # mm, what is drawn at most
RAMP_GREY, EDGE_GREY = "#6b6f76", "#c9c9c6"
CAR_COLOURS = {  # colour name in the model -> grey in the drawing, from back to front
    "car_shade": "#6f747c",
    "car_yellow": "#6f747c",
    "car_chrome": "#a4a9b1",
    "car_clear": "#858a92",
    "car_print_black": "#3b4048",
    "car_print_yellow": "#aeb3ba",
    "car_print_white": "#d4d7db",
}


# ---------------------------------------------------------------- shape of the plates


def cut_through_track(pieces):
    """Cuts the green and blue parts with an upright plane along the road. Returns lines [(point, point), ...]."""
    lines = []
    for piece in pieces:
        if piece.colour not in ("green", "blue"):
            continue
        from_edge = piece.points + piece.pivot - data.EDGE_3
        along, up = from_edge @ data.FORWARD_3, from_edge[:, 1]
        beside_cut = from_edge @ data.RIGHT_3 - CUT
        for corners in piece.triangles:
            crossings = []
            for a, b in zip(corners, np.roll(corners, -1)):
                if (beside_cut[a] < 0) != (beside_cut[b] < 0):
                    share = beside_cut[a] / (beside_cut[a] - beside_cut[b])
                    start, end = np.array([along[a], up[a]]), np.array([along[b], up[b]])
                    crossings.append(start * (1 - share) + end * share)
            if len(crossings) == 2:
                lines.append(tuple(crossings))
    return lines


def plate(lines, start, end, lowest, highest):
    """Upper and lower side of a plate between two places. Only lines between two heights count as its surface."""
    places = np.linspace(start, end, 240)
    top, bottom = np.full(240, -np.inf), np.full(240, np.inf)
    for first, second in lines:
        if first[0] > second[0]:
            first, second = second, first
        length = second[0] - first[0]
        here = np.where((places >= first[0] - 1e-6) & (places <= second[0] + 1e-6))[0]
        if length < 1e-6 or not len(here):
            continue
        height = first[1] + (second[1] - first[1]) * (places[here] - first[0]) / length
        inside = (height > lowest) & (height < highest)
        here, height = here[inside], height[inside]
        top[here] = np.maximum(top[here], height)
        bottom[here] = np.minimum(bottom[here], height)
    found = np.isfinite(top)
    return places[found], top[found], np.maximum(bottom[found], top[found] - PLATE_THICKNESS)


def landing_edge(lines):
    """First point of the landing in the cut."""
    points = [point for line in lines for point in line if 55 < point[0] < 66 and -34 < point[1] < -26]
    return np.array([min(p[0] for p in points), max(p[1] for p in points if p[0] < 63)])


# ---------------------------------------------------------------- drawing


def draw_plates(axes, ramp, landing, model_edge, edges, line_width):
    """The ramp once in grey, the landing twice: moved to the edge and tilted to the slope measured on each track."""
    axes.fill_between(*ramp, color=RAMP_GREY, lw=0)
    axes.plot(ramp[0], ramp[1], color=EDGE_GREY, lw=line_width)
    places, top, bottom = landing
    behind_edge = places - model_edge[0]
    flat_part = (behind_edge > 4) & (behind_edge < 60)
    model_fall = -np.polyfit(places[flat_part], top[flat_part], 1)[0]  # mm down for every mm forward
    for layer, (edge, slope, colour) in enumerate(edges):
        tilt = np.tan(np.radians(-slope)) - model_fall
        x = behind_edge + edge[0]
        lift = edge[1] - model_edge[1] - tilt * behind_edge
        axes.fill_between(x, top + lift, bottom + lift, color=colour, alpha=0.38, lw=0, zorder=3 + layer)
        outline_x, outline_y = np.r_[x[0], x], np.r_[bottom[0] + lift[0], top + lift]
        style_of_line = dict(color=colour, lw=line_width * 1.3, zorder=3 + layer, solid_joinstyle="miter")
        axes.plot(outline_x, outline_y, **style_of_line)


def draw_car(axes, pieces):
    """The car where the typical filmed run on track A has it 23 mm behind the edge. Returns its place."""
    run = data.typical_run("A")
    from_edge = run.position - data.EDGE_3
    along = from_edge @ data.FORWARD_3
    in_the_air = (run.way > 2340) & (run.way < 2520)  # the route passes this place twice, below and above
    row = int(np.argmin(np.where(in_the_air, np.abs(along - 23), np.inf)))
    place = np.array([along[row], from_edge[row, 1]])
    angle = np.arctan2(run.forward[row, 1], run.forward[row] @ data.FORWARD_3)
    print(f"car centre at {place.round(1)}, nose down {-np.degrees(angle):.1f} deg, speed {run.speed[row]:.2f} m/s")

    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    car = [piece for piece in pieces if piece.part.startswith("car")]
    for name, colour in CAR_COLOURS.items():
        for piece in car:
            if piece.colour == name and "wheel" not in piece.part:
                corners = piece.triangles
                if "print" in name:  # only what one sees from the right-hand side
                    corners = corners[piece.normals[corners].mean(1)[:, 2] > 0.05]
                triangles = piece.points[corners][:, :, :2] @ turn.T + place
                look = dict(facecolors=colour, edgecolors=colour, linewidths=0.2 if "print" in name else 0.6, zorder=2)
                axes.add_collection(PolyCollection(triangles, **look))
    right_wheels = {piece.part: piece.pivot[:2] for piece in car if "wheel" in piece.part and piece.part[-1] == "R"}
    for centre in right_wheels.values():
        for radius, colour in ((6.6, style.BACKGROUND), (6.0, "#33373d"), (3.9, "#b9bdc3"), (1.2, "#33373d")):
            axes.add_patch(Circle(turn @ centre + place, radius, fc=colour, ec="none", zorder=3))
    return place


def draw_arrow(axes, start, end, colour, width, head):
    look = dict(arrowstyle="<->", color=colour, lw=width, shrinkA=0, shrinkB=0, mutation_scale=head)
    axes.annotate("", start, end, arrowprops=look, zorder=6)


def draw_magnifier(page, main_axes, plates, edges):
    """Small window at the lower right: both landing edges, much larger. A frame in the drawing shows its place."""
    axes = page.add_axes([0.70, 0.085, 0.25, 0.29])
    axes.set_facecolor("#15181d")
    draw_plates(axes, *plates, edges, line_width=3)
    half_width = 5.0  # mm
    half_height = half_width * (0.29 * 9) / (0.25 * 16)
    left, right = 61.05 - half_width, 61.05 + half_width
    bottom, top = -30.3 - half_height, -30.3 + half_height
    axes.set_xlim(left, right)
    axes.set_ylim(bottom, top)
    frame = [left, right, right, left, left], [bottom, bottom, top, top, bottom]
    main_axes.plot(*frame, color="#8d9198", lw=1.3)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.spines[:].set_color(RAMP_GREY)
    edge_a, edge_b = edges[0][0], edges[1][0]
    bold = dict(size=24, weight="bold", va="center")
    draw_arrow(axes, (edge_a[0], -28.2), (edge_b[0], -28.2), style.INK, width=2, head=13)
    axes.text(edge_b[0] + 0.45, -28.2, "< 1 mm", **bold)  # 0.8 mm before rounding, 0.45 mm in the second analysis
    dashes = dict(lw=1.3, ls=(0, (4, 3)), alpha=0.9)
    axes.plot([edge_a[0] - 0.62, edge_b[0]], [edge_b[1], edge_b[1]], color=style.TRACK_B, **dashes)
    axes.plot([edge_a[0] - 0.62, edge_a[0]], [edge_a[1], edge_a[1]], color=style.TRACK_A, **dashes)
    draw_arrow(axes, (edge_a[0] - 0.45, edge_a[1]), (edge_a[0] - 0.45, edge_b[1]), style.INK, width=2, head=13)
    axes.text(edge_a[0] - 0.75, (edge_a[1] + edge_b[1]) / 2, f"{edge_b[1] - edge_a[1]:.0f} mm", ha="right", **bold)
    caption = dict(size=17, color=style.MUTED, transform=axes.transAxes, ha="right")
    axes.text(0.97, 0.05, "landing edge, magnified", **caption)


def main():
    folder = style.chart_options(__doc__).parse_args().out
    shape = {row["quantity"]: row for row in data.read_rows("jump_3_shape.csv")}
    edges = []  # place of the landing edge, slope of the road behind it in degrees (minus: falls), colour
    for track, colour in (("A", style.TRACK_A), ("B", style.TRACK_B)):
        edge = np.array([float(shape["gap"][track]), -float(shape["drop"][track])])
        edges.append((edge, float(shape["slope of the road behind the landing edge"][track]), colour))
    edge_a, edge_b = edges[0][0], edges[1][0]

    pieces = data.clean_model()
    lines = cut_through_track(pieces)
    model_edge = landing_edge(lines)
    print("landing edge in the cut through the model:", model_edge.round(2))
    ramp = plate(lines, -96, -0.01, -6, 12)
    landing = plate(lines, model_edge[0] + 0.02, 136, -36, -24)
    plates = (ramp, landing, model_edge)

    page = style.chart_page(
        "The gap is innocent.",
        "Jump 3 from the side, true to scale. Both landings drawn at their measured place and slope.",
        title_size=40,
        title_height=0.915,
        subtitle_size=21,
        subtitle_height=0.862,
    )
    axes = page.add_axes([0.03, 0.09, 0.94, 0.78])
    axes.axis("off")
    axes.set_xlim(-92, 146)
    axes.set_ylim(-78, 33.1)
    axes.set_aspect("equal")
    draw_plates(axes, *plates, edges, line_width=2)
    car_place = draw_car(axes, pieces)

    # the two gaps as measuring lines below the drawing
    ends = ((0, -1.6, -58, EDGE_GREY), (edge_a[0], -32.5, -47.5, style.TRACK_A))
    ends += ((edge_b[0], -31.5, -60.5, style.TRACK_B),)
    for x, top, bottom, colour in ends:
        axes.plot([x, x], [top, bottom], color=colour, lw=1.3, ls=(0, (5, 4)), alpha=0.9)
    for name, height, (edge, _, colour) in zip(("track A", "track B"), (-44, -55), edges):
        draw_arrow(axes, (0, height), (edge[0], height), colour, width=2.2, head=17)
        text = f"{name}  {edge[0]:.1f} mm"
        axes.text(-3, height, text, size=25, weight="bold", ha="right", va="center")

    label = dict(size=20, color=style.MUTED)
    axes.text(-88, 11, "take-off, both tracks", **label)
    axes.text(136, -26, "landing", ha="right", va="bottom", **label)
    axes.text(car_place[0] + 40, car_place[1] + 17, "our car on track A, same scale", **label)
    draw_magnifier(page, axes, plates, edges)
    note = "Still on the list: the landing. The one on track A is a bit flatter."
    page.text(0.05, 0.073, note, size=20.5, color=style.INK)
    note = "Edges measured in 3D from many photos at once: finer than the whole model, good to about 0.5 mm."
    page.text(0.05, 0.030, note, size=20.5, color=style.MUTED)
    style.save_chart(page, folder, "gap_at_jump_3.png")


if __name__ == "__main__":
    main()
