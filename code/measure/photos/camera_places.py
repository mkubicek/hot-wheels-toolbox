# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.14", "trimesh>=4.4"]
# ///
"""Writes where the camera stood for every photo that the model builder has placed, in the frame of the toy.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/camera_places.py <A or B> photos/out<track>

Input   work/photos/<track>_full.npz, <track>_sim.npz, shots<track>.json, poses.json in the folder of the builder
Output  work/photos/<track>_poses.json: 3 x 4 matrix (toy to camera) for every photo; also a first cut-out of the toy,
        <track>_toy.npz, which close_holes.py replaces with a better one
Time    some seconds
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


def toy_triangles(v, f, col, table, which="A"):
    """keep track A only: no table, no room, no track B"""
    c = col[f].mean(1)
    sat = c.max(1) - c.min(1)
    m = v[f].mean(1)
    box = (
        (m[:, 0] > -500)
        & (m[:, 0] < 450)
        & (m[:, 2] > -420)
        & (m[:, 2] < 520)
        & (m[:, 1] > table - 3)
        & (m[:, 1] < 680)
        & ~(((m[:, 0] > 140) & (m[:, 2] < -60)) if which == "A" else ((m[:, 0] < -230) & (m[:, 2] > 350)))
    )
    case = (
        (m[:, 0] > -215) & (m[:, 0] < 115) & (m[:, 2] > 0) & (m[:, 2] < 265) & (m[:, 1] > table + 16) & (m[:, 1] < 105)
    )
    return box & ((sat > 62) | case)


tag = sys.argv[1]
z = np.load(f"photos/{tag}_full.npz")
v, f, col, table = z["v"], z["f"], z["col"].astype(float), float(z["table"])
is_toy = toy_triangles(v, f, col, table, tag[0])
m = trimesh.Trimesh(v, f[is_toy], process=False)
a = m.area_faces
piece_of = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
piece_area = np.bincount(piece_of, weights=a)
# pieces below 600 mm2 are loose bits of the reconstruction
in_big_piece = piece_area[piece_of] > 600
print(
    "toy triangles",
    is_toy.sum(),
    "pieces kept",
    (piece_area > 600).sum(),
    "area of small bits dropped %.1f%%" % (100 * piece_area[piece_area <= 600].sum() / piece_area.sum()),
)
f2 = f[np.where(is_toy)[0][in_big_piece]]
u, inv = np.unique(f2, return_inverse=True)
np.savez(f"photos/{tag}_toy.npz", v=v[u], f=inv.reshape(-1, 3).astype(np.int32), col=z["col"][u], table=table)
print("toy vertices", len(u), "triangles", len(f2), "box", v[u].min(0).round(), v[u].max(0).round())
s = np.load(f"photos/{tag}_sim.npz")
P = json.load(open(sys.argv[2] + "/poses.json"))
builder_poses = {}

for k, q in P.items():
    q = np.array(q, float)
    Rw = s["R"] @ Ro.from_quat(q[3:]).as_matrix() @ np.diag([1, -1, -1.0])
    C = float(s["s"]) * s["R"] @ q[:3] + s["t"]
    builder_poses[k.split("_")[-1]] = (Rw, C)
# the builder's positions are for the sideways picture: turn them so that up is up, the way the photo is shown
app_photos = {q["id"]: q for q in json.load(open(f"photos/shots{tag[0]}.json"))["shots"]}
poses = {}
turns_used = {}
for k, (Rw, C) in builder_poses.items():
    best = None
    for i in range(4):
        a = np.pi / 2 * i
        Z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]).round()
        R2 = Rw @ Z
        G = app_photos[k]["G"] if k in app_photos else None
        score = np.trace(np.array(G)[:, :3] @ R2) if G else -R2[1, 1]
        if best is None or score > best[0]:
            best = (score, R2, i)
    turns_used[best[2]] = turns_used.get(best[2], 0) + 1
    R2 = best[1]
    poses[k] = np.c_[R2.T, -R2.T @ C].tolist()
print("quarter turns used", turns_used)
json.dump(poses, open(f"photos/{tag}_poses.json", "w"))
