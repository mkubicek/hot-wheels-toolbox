"""Compares a rebuilt 3D model with the finished one in models/, part by part: how far are the surfaces apart?

Input   out/model/pieces.glb, written by build.py --pieces (or another file, named after the two dashes)
        models/jfd12_track_and_car.glb
Output  a table on the screen. Nothing is written.
Run     blender -b --factory-startup -P code/model/build.py -- --pieces
        blender -b --factory-startup -P code/model/compare.py
Time    about 20 seconds. Tested with Blender 5.0.1.

Checked are all corner points and, so that no missing face goes unnoticed, random points on the faces. Each point of one
model is compared with the nearest surface of the same colour in the other model, in both directions. The car is
compared in its own frame, so its place on the track does not count.
"""

import argparse
import collections
import pathlib
import sys

import numpy as np
from mathutils.bvhtree import BVHTree

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import glb  # noqa: E402  (needs the line above)

FINISHED = HERE.parent.parent / "models" / "jfd12_track_and_car.glb"
REBUILT = HERE.parent.parent / "out" / "model" / "pieces.glb"
POINTS_PER_MM2 = 0.25
LIMIT = 0.05  # mm: points that are further away than this are counted


class Surface:
    """All pieces of one colour as one surface."""

    def __init__(self, pieces):
        points, triangles, self.pieces, count = [], [], [], 0
        for piece in pieces:
            points.append(piece.points + piece.pivot)
            triangles.append(piece.triangles + count)
            self.pieces += [piece.name] * len(piece.triangles)
            count += len(piece.points)
        self.points, self.triangles = np.vstack(points), np.vstack(triangles)
        self.pieces = np.array(self.pieces)  # name of the piece, one for every triangle
        self.tree = BVHTree.FromPolygons(self.points.tolist(), self.triangles.tolist())

    def distances(self, points):
        """distance (mm) of points to this surface, and the names of the nearest pieces"""
        nearest = [self.tree.find_nearest(point) for point in points.tolist()]
        return np.array([hit[3] for hit in nearest]), self.pieces[[hit[2] for hit in nearest]]

    def corners(self):
        """all corner points, and the names of their pieces"""
        _, first = np.unique(self.triangles, return_index=True)
        return self.points[self.triangles.ravel()[first]], self.pieces[first // 3]

    def samples(self):
        """evenly spread random points on the faces, and the names of their pieces"""
        a, b, c = (self.points[self.triangles[:, i]] for i in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        random = np.random.default_rng(1)
        count = int(area.sum() * POINTS_PER_MM2) + 1
        chosen = np.searchsorted(np.cumsum(area), random.random(count) * area.sum()).clip(0, len(area) - 1)
        u, v = random.random((2, count))
        u, v = np.where(u + v > 1, [1 - u, 1 - v], [u, v])
        points = a[chosen] + u[:, None] * (b - a)[chosen] + v[:, None] * (c - a)[chosen]
        return points, self.pieces[chosen]


def load(path):
    """(track or car, colour) -> Surface, and the number of triangles in the file"""
    groups = collections.defaultdict(list)
    for piece in glb.read(path):
        groups["car" if piece.name.startswith("car") else "track", piece.colour].append(piece)
    surfaces = {key: Surface(pieces) for key, pieces in groups.items()}
    return surfaces, sum(len(surface.triangles) for surface in surfaces.values())


def part_of(name):
    return name.split("_")[0]


def main():
    parser = argparse.ArgumentParser(prog="compare.py", description=__doc__.split("\n")[0])
    parser.add_argument("file", nargs="?", type=pathlib.Path, default=REBUILT, help="file written with --pieces")
    path = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []).file
    if not path.exists():
        parser.exit(1, "Build the pieces first: blender -b --factory-startup -P code/model/build.py -- --pieces\n")
    (rebuilt, new_count), (finished, old_count) = load(path), load(FINISHED)
    if set(rebuilt) != set(finished):
        print("Only in one of the files:", sorted(set(rebuilt) ^ set(finished)))

    found = collections.defaultdict(list)  # (kind of points, name of the piece) -> distances
    triangles = collections.Counter()
    for key in sorted(set(rebuilt) & set(finished)):
        new, old = rebuilt[key], finished[key]
        triangles.update(new.pieces.tolist())
        for kind, (new_points, names), (old_points, _) in (
            ("corners", new.corners(), old.corners()),
            ("faces", new.samples(), old.samples()),
        ):
            there, (back, nearest) = old.distances(new_points)[0], new.distances(old_points)
            for name in np.unique(names):
                found[kind, name].append(there[names == name])
            for name in np.unique(nearest):  # a point of the finished model counts for the nearest piece
                found[kind, name].append(back[nearest == name])

    print(f"\nLargest distance in mm, and how many points are more than {LIMIT} mm away, in both directions\n")
    print("part    pieces  triangles    corner points                 points on the faces")
    for part in dict.fromkeys(part_of(name) for name in triangles):
        members = [name for name in triangles if part_of(name) == part]
        row = f"{part:7} {len(members):6} {sum(triangles[name] for name in members):10}"
        for kind in ("corners", "faces"):
            all_of_part = np.concatenate([d for name in members for d in found[kind, name]])
            row += f"    {all_of_part.max():6.3f}  {(all_of_part > LIMIT).sum():5} of {len(all_of_part):6}"
        print(row)
    print(f"\nTriangles in all: rebuilt {new_count}, finished {old_count}")

    print("\nThe pieces that are off most:")
    worst = {name: max(d.max() for kind in ("corners", "faces") for d in found[kind, name]) for name in triangles}
    for name in sorted(worst, key=worst.get, reverse=True)[:8]:
        off = np.concatenate(found["faces", name])
        print(f"  {name:28} {worst[name]:6.3f} mm; {(off > LIMIT).mean():6.1%} of its surface more than {LIMIT} mm")


if __name__ == "__main__":
    main()
