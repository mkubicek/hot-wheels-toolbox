# /// script
# requires-python = "==3.12.*"
# dependencies = ["mujoco==4.2.0", "numpy==2.5.5", "scipy>=1.14"]
# ///
"""Writes the plain blocks that stand for ramp and landing in the simulation. The film of the 1,000 jumps shows them.

    uv run code/simulate/jump_3d/export_blocks.py

Input    ../jump_2d/results/chosen_sets.json: car 12, the one of the 1,000 jumps, with its gap and drop
Output   out/simulate/simulation_blocks.json, published as data/render/simulation_blocks.json: corners in mm, triangles,
         and where the centre of mass of the car sits
Time     a second
"""

import json
from pathlib import Path

import numpy as np
import track_and_car
from scipy.spatial import ConvexHull
from simulate_jumps import CAR

OUT = Path(__file__).resolve().parents[3] / "out" / "simulate"
NAMES = dict(ramp="ramp", rwR="ramp_wall_right", rwL="ramp_wall_left")
NAMES |= dict(road1="landing", lwR="landing_wall_right", lwL="landing_wall_left")
END = 260  # mm behind the edge of the ramp; the road of the simulation is longer than needed for the film


def triangles_of(corners):
    """the surface of a convex block, every triangle anticlockwise when seen from outside"""
    triangles = ConvexHull(corners).simplices
    a, b, c = (corners[triangles[:, i]] for i in range(3))
    inwards = (np.cross(b - a, c - a) * (a - corners.mean(0))).sum(1) < 0
    triangles[inwards] = triangles[inwards][:, ::-1]
    return triangles


def main():
    settings = {**track_and_car.SETTINGS, **track_and_car.use_car(int(CAR))}
    blocks = {}
    for name, corners, _, _ in track_and_car.track_shapes(settings):
        kind = NAMES.get(name) or NAMES.get(name[:-1])  # the walls come in pieces with a number: lwR1, lwR2 and so on
        if kind and corners[:, 0].min() < END:
            piece = kind if name in NAMES else f"{kind}_{name[-1]}"
            blocks[piece] = dict(points_mm=corners.round(3).tolist(), triangles=triangles_of(corners).tolist())
    lines = ["{"]
    lines.append(f' "centre_of_mass_ahead_of_rear_axle_mm": {track_and_car.COM_X:.3f},')
    lines.append(f' "centre_of_mass_above_road_mm": {track_and_car.COM_Y:.3f},')
    lines.append(' "blocks": {')
    for i, (name, block) in enumerate(blocks.items()):
        rows = [f'   "{key}": [' + ", ".join(json.dumps(row) for row in table) + "]" for key, table in block.items()]
        lines.append(f'  "{name}": {{\n' + ",\n".join(rows) + "\n  }" + ("," if i < len(blocks) - 1 else ""))
    lines.append(" }\n}\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "simulation_blocks.json").write_text("\n".join(lines))
    print("written:", OUT / "simulation_blocks.json", "gap", round(track_and_car.GAP, 2), "mm, drop", end=" ")
    print(round(track_and_car.DROP, 2), "mm")


if __name__ == "__main__":
    main()
