# /// script
# requires-python = ">=3.11"
# dependencies = ["libigl>=2.6", "matplotlib>=3.9", "numpy>=2"]
# ///
"""Gap and drop at jump 3, read from every model with the same automatic rule.

    uv run benchmarks/lidar_against_photos/jump_3.py

Input    the five models in models/, results/jump_3.csv (the numbers of our own run, to compare with)
Output   a table on the screen, out/benchmarks/lidar_against_photos/jump_3.csv and jump_3_cuts.png
Time     5 seconds

How: each model is cut nine times with an upright plane along the driving direction, from 12 mm left to 12 mm right of
the middle of the road. In every cut the rule looks for the foremost point of the ramp and for the first point of the
lower road. The gap is the way between them along the road. The drop is the difference in height of the two upper
faces, each drawn on in a straight line up to its edge. A cut in which one of the faces is missing is left out.

The better numbers were not read from any finished model. They were measured in the photos themselves, as straight
edges: gap 60.0 mm and drop 30.3 mm on track A, 60.9 and 29.3 mm on track B.
"""

import numpy as np

import charts
import meshes

MIDDLE = np.array([-107.0, 0.0, -71.7])  # in the middle of the road, at the edge of the ramp
FORWARD = np.array([-0.869, 0.0, 0.495]) / np.hypot(0.869, 0.495)  # driving direction at jump 3
RIGHT = np.array([-0.495, 0.0, -0.869]) / np.hypot(0.869, 0.495)
CUTS = range(-12, 13, 3)  # mm to the right of the middle of the road

# Where the upper faces of ramp and road must lie: along the road, then height above the table frame, mm.
# On the toy they lie at 264 to 270 and at 231 to 236 mm.
RAMP_FACE = (-60, 8, 258, 279)
ROAD_FACE = (40, 150, 226, 242)


# ---------------------------------------------------------------- the rule


def cut(mesh, to_the_right):
    """Cuts a mesh with an upright plane along the road. Returns n lines x 2 ends x (place along the road, height)."""
    from_edge = mesh.points - MIDDLE
    flat = np.column_stack([from_edge @ FORWARD, from_edge[:, 1]])
    side = from_edge @ RIGHT - to_the_right
    side = np.where(np.abs(side) < 1e-9, 1e-9, side)
    touched = side[mesh.triangles]
    corners = mesh.triangles[(touched > 0).any(1) & (touched < 0).any(1)]
    # of the three sides of such a triangle exactly two cross the plane
    start, end = corners, np.roll(corners, -1, axis=1)
    crosses = (side[start] > 0) != (side[end] > 0)
    share = side[start][crosses] / (side[start][crosses] - side[end][crosses])
    points = flat[start[crosses]] + (flat[end[crosses]] - flat[start[crosses]]) * share[:, None]
    return points.reshape(-1, 2, 2)


def points_on(lines, step=0.4):
    """Points every 0.4 mm on the lines of a cut."""
    pieces = [np.zeros((0, 2))]
    for start, end in lines:
        count = max(int(np.linalg.norm(end - start) / step), 1) + 1
        pieces.append(start + (end - start) * np.linspace(0, 1, count)[:, None])
    return np.concatenate(pieces)


def upper_face(points, start, end, lowest, highest, width=2.0):
    """The highest point in every 2 mm strip of a window."""
    along, height = points.T
    window = points[(along > start) & (along < end) & (height > lowest) & (height < highest)]
    face = []
    for left in np.arange(start, end, width):
        strip = window[(window[:, 0] >= left) & (window[:, 0] < left + width)]
        if len(strip):
            face.append(strip[strip[:, 1].argmax()])
    return np.array(face).reshape(-1, 2)


def steady_line(points):
    """Straight line through points that ignores strays."""
    weight = np.ones(len(points))
    for _ in range(20):
        line = np.polyfit(points[:, 0], points[:, 1], 1, w=np.sqrt(weight))
        error = points[:, 1] - np.polyval(line, points[:, 0])
        limit = max(4 * 1.48 * np.median(np.abs(error)), 1.0)
        weight = meshes.near_counts_more(error, limit) + 1e-9
    return line


def edges(lines):
    """Edge of the ramp and edge of the road, both as (place along the road, height), or None if one is missing."""
    points = points_on(lines)
    along, height = points.T
    ramp, road = upper_face(points, *RAMP_FACE), upper_face(points, *ROAD_FACE)
    if len(ramp) < 6 or len(road) < 8:
        return None

    # the edge is the foremost point that lies no more than 12 mm below the upper face
    ramp_height = np.median(ramp[ramp[:, 0] > ramp[:, 0].max() - 25][:, 1])
    near_ramp = (along > -70) & (along < 45) & (height > ramp_height - 12) & (height < ramp_height + 8)
    ramp_edge = along[near_ramp].max()
    road_height = np.median(road[road[:, 0] < road[:, 0].min() + 25][:, 1])
    near_road = (along > 35) & (along < 150) & (height > road_height - 12) & (height < road_height + 6)
    road_edge = along[near_road].min()

    # the last 6 mm before an edge are rounded off, so the height comes from the 34 to 39 mm behind them
    ramp = ramp[(ramp[:, 0] < ramp_edge - 6) & (ramp[:, 0] > ramp_edge - 40)]
    road = road[(road[:, 0] > road_edge + 6) & (road[:, 0] < road_edge + 45)]
    if len(ramp) < 5 or len(road) < 5:
        return None
    ramp_top, road_top = np.polyval(steady_line(ramp), ramp_edge), np.polyval(steady_line(road), road_edge)
    return (ramp_edge, ramp_top), (road_edge, road_top)


# ---------------------------------------------------------------- picture


def picture(cuts_of, found_in, measured):
    """Side view of jump 3: three cuts through each model, the gap that the rule found and the one from the photos."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    subtitle = (
        "Side view, true to scale. The car drives from left to right, off the ramp and over the gap to the lower road."
    )
    page = charts.page("Jump 3, cut open", subtitle)
    columns = {"LiDAR close-up": 0, "photo mesh": 1, "clean model": 2}
    for name, lines in cuts_of.items():
        kind, track = (name[:-2], name[-1]) if name[-1] in "AB" else (name, "A")
        place = [0.04 + 0.313 * columns[kind], 0.47 if track == "A" else 0.045, 0.294, 0.372]
        axes = charts.plain_axes(page, place, charts.PANEL)
        axes.set(xlim=(-78, 150), ylim=(187, 187 + 228 * (0.372 * 9) / (0.294 * 16)), xticks=[], yticks=[])
        for to_the_right, segments in lines.items():
            in_the_middle = to_the_right == 0
            look = dict(colors=charts.TRACK[track], linewidths=2.2 if in_the_middle else 1)
            axes.add_collection(LineCollection(segments, alpha=1 if in_the_middle else 0.45, **look))
        arrow = dict(arrowstyle="<->", shrinkA=0, shrinkB=0, mutation_scale=14)

        # the gap measured in the photos hangs on the edge of the ramp of the clean model
        gap, drop = measured[track]
        (left, height), _ = found_in["clean model"]
        for x, top in ((left, height), (left + gap, height - drop)):
            axes.plot([x, x], [top - 3, 205], color=charts.FAINT, lw=1.5, ls=(0, (6, 4)))
        axes.annotate("", (left, 206), (left + gap, 206), arrowprops=arrow | dict(color=charts.FAINT, lw=1.5))
        plain = dict(facecolor=charts.PANEL, edgecolor="none", pad=1.5)
        axes.text(
            left + gap / 2, 197, f"{gap:.1f} mm", size=16, color=charts.MUTED, va="center", ha="center", bbox=plain
        )

        # the gap that the rule finds in the middle cut
        (start, _), (end, _) = found_in[name]
        for x in (start, end):
            axes.plot([x, x], [294, 304], color=charts.INK, lw=2)
        axes.annotate("", (start, 299), (end, 299), arrowprops=arrow | dict(color=charts.INK, lw=2))
        axes.text((start + end) / 2, 312, f"{end - start:.1f} mm", size=18, weight="bold", va="center", ha="center")
        axes.text(-72, 334, name, size=19, weight="bold", va="center")

    lines = [
        (dict(color=charts.TRACK["A"], lw=2.5), "track A, middle of the road"),
        (dict(color=charts.TRACK["B"], lw=2.5), "track B, middle of the road"),
        (dict(color=charts.MUTED, lw=1, alpha=0.7), "12 mm further left and right"),
        (dict(color=charts.INK, lw=2), "gap found by the rule in this cut"),
        (dict(color=charts.FAINT, lw=1.5, ls=(0, (6, 4))), "gap measured in the photos"),
    ]
    for row, (look, text) in enumerate(lines):
        height = 0.385 - 0.045 * row
        page.add_artist(Line2D([0.68, 0.708], [height + 0.009] * 2, **look))
        page.text(0.72, height, text, size=17)
    note = "Both close-ups and photo mesh B lack\npieces at the edges. So the rule finds\na gap that is much too wide."
    page.text(0.68, 0.05, note, size=17, color=charts.MUTED, linespacing=1.35)
    charts.save(page, "jump_3_cuts.png")


# ---------------------------------------------------------------- all models


def main():
    b_on_a = meshes.track_b_on_a()
    own_run = {row["model"]: row for row in meshes.read_rows("jump_3.csv")}
    rows, cuts_of, middle_edges = [], {}, {}
    print(f"\n{'':18}{'gap, middle of all cuts':>26}{'drop, middle of all cuts':>28}   readable   our run: gap   drop")
    for file in ("lidar_closeup_A", "photo_mesh_A", "jfd12_track_and_car", "lidar_closeup_B", "photo_mesh_B"):
        name, mesh = meshes.NAMES[file], meshes.load(file)
        if name.endswith(" B"):
            mesh = meshes.Mesh(b_on_a.move(mesh.points), mesh.triangles)
        found = {place: edges(cut(mesh, place)) for place in CUTS}
        readable = [both for both in found.values() if both]
        gap = np.array([road[0] - ramp[0] for ramp, road in readable])
        drop = np.array([ramp[1] - road[1] for ramp, road in readable])
        row = {"model": name}
        for what, values in (("gap", gap), ("drop", drop)):
            for key, value in zip(("mm", "lowest_mm", "highest_mm"), (np.median(values), values.min(), values.max())):
                row[f"{what}_{key}"] = f"{value:.1f}"
        rows.append(row | {"readable_cuts_of_9": len(readable)})
        cuts_of[name] = {place: cut(mesh, place) for place in (-12, 12, 0)}
        middle_edges[name] = found[0]
        texts = [f"{row[f'{w}_mm']} ({row[f'{w}_lowest_mm']} to {row[f'{w}_highest_mm']}) mm" for w in ("gap", "drop")]
        before = own_run[name]
        print(
            f"{name:18}{texts[0]:>26}{texts[1]:>28}{len(readable):>7} of 9{before['gap_mm']:>15}{before['drop_mm']:>7}"
        )

    measured = {}
    for row in meshes.read_rows("jump_3.csv"):
        if row["model"] == "edges measured in the photos":
            measured[row["track"]] = float(row["gap_mm"]), float(row["drop_mm"])
    for track, (gap, drop) in measured.items():
        print(f"measured in the photos, track {track}: gap {gap:.1f} mm, drop {drop:.1f} mm")
    print()
    meshes.write_rows("jump_3.csv", rows)
    picture(cuts_of, middle_edges, measured)


if __name__ == "__main__":
    main()
