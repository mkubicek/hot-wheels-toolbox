# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2"]
# ///
"""Do the points of a model lie on a regular grid? A LiDAR scan is built from small cubes, a photo model is not.

    uv run benchmarks/lidar_against_photos/scan_grid.py

Input    the LiDAR close-ups and photo meshes in models/, scan_boxes.json (how each scan was turned),
         results/scan_grid.csv (the numbers of our own run, to compare with)
Output   a table on the screen, out/benchmarks/lidar_against_photos/scan_grid.csv and scan_grid.png
Time     10 seconds

How: a scan app usually collects the depth values in a grid of cubes and draws the surface through it. Such a surface
has corners at whole steps of the cube size. For every step s between 1.5 and 15 mm the script measures how well the
corners of the mesh keep to it: the strength is |mean of exp(2 pi i x / s)|, 1 if all corners x lie on the grid and
about 0.01 for places without any order. A grid of cubes has the same step in all three directions, so the weakest
direction counts. A step of 5 mm also shows at 2.5 mm, 1.67 mm and so on.
"""

import numpy as np

import charts
import meshes

STEPS = np.geomspace(1.5, 15, 1200)  # mm
MOST_POINTS = 40_000


def corners_in_own_axes(name):
    """The corners of a mesh, each one once. LiDAR close-ups are turned back to the axes of the scan app."""
    points = meshes.load(name).points
    if name.startswith("lidar"):
        points = meshes.scan_axes(name[-1])(points)
    points = np.unique(np.round(points, 3), axis=0)
    return points[np.random.default_rng(0).permutation(len(points))[:MOST_POINTS]]


def grid_strength(points):
    """For every step the strength in the direction in which it is weakest."""
    directions = [[np.abs(np.exp(2j * np.pi * points[:, axis] / step).mean()) for step in STEPS] for axis in range(3)]
    return np.min(directions, axis=0)


def picture(strengths):
    subtitle = (
        "How well the corners of each mesh keep to a grid of a given size. 1 would be a perfect grid, 0 is no order."
    )
    page = charts.page("The LiDAR close-ups sit on a 5 mm grid", subtitle)
    axes = charts.plain_axes(page, [0.075, 0.115, 0.885, 0.71])
    for name, strength in strengths.items():
        is_scan = name.startswith("lidar")
        axes.plot(STEPS, strength, color=charts.SCAN if is_scan else charts.PHOTO, lw=2, zorder=3 if is_scan else 2)
    axes.set(xscale="log", xlim=(1.5, 15), ylim=(0, 0.52), xlabel="size of the grid, mm")
    ticks = [2, 3, 4, 5, 6, 8, 10, 15]
    axes.set_xticks(ticks, [str(tick) for tick in ticks])
    axes.set_xticks([], minor=True)
    axes.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axes.grid(axis="y", color=charts.GRID, lw=1)
    axes.set_axisbelow(True)
    axes.text(5.13, 0.455, "5.0 mm", size=22, weight="bold", va="center")
    axes.text(2.57, 0.38, "2.5 mm, half of it", size=17, color=charts.MUTED, va="center")
    axes.text(1.71, 0.34, "1.67 mm, a third", size=17, color=charts.MUTED, va="center")
    for height, colour, text in (
        (0.365, charts.SCAN, "LiDAR close-ups A and B"),
        (0.33, charts.PHOTO, "photo meshes A and B: no grid"),
    ):
        axes.plot([6.5, 6.9], [height, height], color=colour, lw=3)
        axes.text(7.1, height, text, size=18, va="center")
    charts.save(page, "scan_grid.png")


def main():
    own_run = {row["model"]: row for row in meshes.read_rows("scan_grid.csv")}
    rows, strengths = [], {}
    print(f"{'':18}corners   best step   strength   without order   our run: step   strength")
    for name in ("lidar_closeup_A", "lidar_closeup_B", "photo_mesh_A", "photo_mesh_B"):
        points = corners_in_own_axes(name)
        strengths[name] = grid_strength(points)
        best = strengths[name].argmax()
        row = {"model": meshes.NAMES[name], "corners_used": len(points), "best_step_mm": f"{STEPS[best]:.2f}"}
        row |= {"strength": f"{strengths[name][best]:.3f}", "strength_without_order": f"{len(points) ** -0.5:.3f}"}
        rows.append(row)
        before = own_run[row["model"]]
        print(f"{row['model']:18}{len(points):7}{row['best_step_mm']:>9} mm{row['strength']:>11}", end="")
        print(f"{row['strength_without_order']:>16}{before['best_step_mm']:>13} mm{before['strength']:>11}")
    print()
    meshes.write_rows("scan_grid.csv", rows)
    picture(strengths)


if __name__ == "__main__":
    main()
