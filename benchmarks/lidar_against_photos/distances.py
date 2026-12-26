# /// script
# requires-python = ">=3.11"
# dependencies = ["libigl>=2.6", "numpy>=2"]
# ///
"""How far are the surfaces of the LiDAR close-ups, the photo meshes and the clean model from each other?

    uv run benchmarks/lidar_against_photos/distances.py

Input    the five models in models/, scan_boxes.json (which part of the toy each LiDAR close-up covers),
         results/distances.csv (the numbers of our own run, to compare with)
Output   a table on the screen, out/benchmarks/lidar_against_photos/distances.csv
Time     10 to 60 seconds

How: 100,000 points are spread evenly over the first surface, and for each point the nearest place on the second
surface is found. The LiDAR close-ups in models/ already lie on the photo mesh of their own track as well as possible.
Photo mesh B is laid onto photo mesh A first. Models are only turned and shifted for this, never made larger or
smaller. A close-up shows only the middle of the toy. So in the direction from the photo mesh to the scan, only points
inside the box of the scan count.

A distance says how much two models differ. It does not say which one is wrong.
"""

import numpy as np

import meshes

POINTS = 100_000
FIT_POINTS = 30_000
SIZE_LIMITS = (25, 15, 10, 6, 4, 3)  # mm; if the best size depends on this limit, it means nothing


def summary(points, surface):
    """Middle distance, 75% and 90% limit in mm, and how many percent of the points are closer than 2 mm."""
    distance = surface.nearest(points)[0]
    return [*np.percentile(distance, [50, 75, 90]), 100 * (distance < 2).mean()]


def both_ways(first, second, box=None, seeds=(77, 78)):
    """Distances from the first mesh to the second one and back. `box`: keeps the points of the way back it contains."""
    there = summary(meshes.spread_points(first, POINTS, seeds[0]), meshes.Surface(second))
    points = meshes.spread_points(second, POINTS, seeds[1])
    if box:
        points = points[box(points)]
    return there, summary(points, meshes.Surface(first))


def best_sizes(first, second):
    """Smallest and largest size factor of the first mesh that fits the second one best."""
    points, surface = meshes.spread_points(first, FIT_POINTS, seed=8), meshes.Surface(second)
    factors = [meshes.lay_on(points, surface, [limit] * 25, free_size=True).size for limit in SIZE_LIMITS]
    return min(factors), max(factors)


def after_new_fit(first, second):
    """Middle distance from the first mesh to the second one, after laying it on."""
    surface = meshes.Surface(second)
    placement = meshes.lay_on(meshes.spread_points(first, FIT_POINTS, seed=7), surface, meshes.STANDARD_LIMITS)
    return summary(placement.move(meshes.spread_points(first, POINTS, seed=77)), surface)[0]


def main():
    photo = {track: meshes.load(f"photo_mesh_{track}") for track in "AB"}
    scan = {track: meshes.load(f"lidar_closeup_{track}") for track in "AB"}
    clean = meshes.load("jfd12_track_and_car")
    photo_b_on_a = meshes.Mesh(meshes.track_b_on_a().move(photo["B"].points), photo["B"].triangles)

    rows = []

    def add(names, parts, both, sizes):
        for start, end, part, values, size in (
            (*names, parts[0], both[0], [f"{factor:.3f}" for factor in sizes]),
            (*names[::-1], parts[1], both[1], ["", ""]),
        ):
            keys = ("median_mm", "p75_mm", "p90_mm")
            row = {"from": start, "to": end, "part": part} | {key: f"{v:.2f}" for key, v in zip(keys, values)}
            row |= {"within_2_mm_percent": f"{values[3]:.1f}"}
            rows.append(row | {"best_size_factor_low": size[0], "best_size_factor_high": size[1]})

    for track in "AB":
        both = both_ways(scan[track], photo[track], meshes.scan_box(track))
        names = f"LiDAR close-up {track}", f"photo mesh {track}"
        add(names, ("all of the scan", "inside the box of the scan"), both, best_sizes(scan[track], photo[track]))
    both = both_ways(photo_b_on_a, photo["A"], seeds=(5, 6))
    add(("photo mesh B", "photo mesh A"), ("all", "all"), both, best_sizes(photo_b_on_a, photo["A"]))

    own_run = {(row["from"], row["to"]): row for row in meshes.read_rows("distances.csv")}
    print("Distance from the first model to the second one, mm\n")
    print(f"{'from':17} {'to':17} middle    75%    90%   within 2 mm   our run: middle    75%    90%")
    for row in rows:
        before = own_run[row["from"], row["to"]]
        print(f"{row['from']:17} {row['to']:17} {row['median_mm']:>6} {row['p75_mm']:>6} {row['p90_mm']:>6}", end="")
        print(f" {float(row['within_2_mm_percent']):>12.0f}%", end="")
        print(f" {before['median_mm']:>17} {before['p75_mm']:>6} {before['p90_mm']:>6}")

    print("\nSize factor that would fit best, for limits of 3 to 25 mm")
    for row in rows[::2]:
        before = own_run[row["from"], row["to"]]
        print(f"{row['from']:17} {row['best_size_factor_low']} to {row['best_size_factor_high']}", end="")
        print(f"   our run: {before['best_size_factor_low']} to {before['best_size_factor_high']}")

    print("\nCan a LiDAR close-up tell the two copies of the toy apart? Middle distance after a new fit")
    for track in "AB":
        distance = [after_new_fit(scan[track], photo[other]) for other in "AB"]
        print(f"LiDAR close-up {track}: {distance[0]:.2f} mm to photo mesh A, {distance[1]:.2f} mm to photo mesh B")

    middle, _, p90, within = summary(meshes.spread_points(photo["A"], POINTS, seed=77), meshes.Surface(clean))
    print("\nHow closely does the clean model follow the photo mesh that was its guide?")
    print(f"photo mesh A to clean model: middle {middle:.2f} mm, 90% below {p90:.2f} mm, {within:.0f}% within 2 mm\n")
    meshes.write_rows("distances.csv", rows)


if __name__ == "__main__":
    main()
