# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pillow>=10.4", "trimesh>=4.4"]
# ///
"""Moves a finished photo model into the frame of the toy: millimetres, y up, origin as in the photo map.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/import_model.py photos/out<track> <model.obj> <A or B>

Input   the output folder of code/capture/tools/recon.swift with its poses.json, the .obj model in it, shots.json
Output  work/photos/<track>_sim.npz (size, turn, shift), <track>_full.npz (points, triangles, colours, table height)
Time    about 10 seconds

How: the camera positions of the builder are fitted to the camera positions of the capture app (both know the same
photos). The table is the height with the most points that are not coloured.
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


Image.MAX_IMAGE_PIXELS = None
builder_folder, obj, tag = sys.argv[1], sys.argv[2], sys.argv[3]  # recon output folder, obj file, name for the result
app_photos = {s["id"]: s for s in json.load(open(f"photos/shots{tag[0]}.json"))["shots"] if s["G"]}
builder_places = json.load(open(builder_folder + "/poses.json"))
builder_places = {k.split("_")[-1]: np.array(v, float) for k, v in builder_places.items()}
in_both = [k for k in builder_places if k in app_photos]
print("photos placed by the model builder:", len(builder_places), "also in my map:", len(in_both))
A = np.array([builder_places[k][:3] for k in in_both])
T = np.array([app_photos[k]["G"] for k in in_both])
B = -np.einsum("nji,nj->ni", T[:, :, :3], T[:, :, 3])


def best_shift_turn_size(a, b, w):
    ma, mb = (w[:, None] * a).sum(0) / w.sum(), (w[:, None] * b).sum(0) / w.sum()
    U, S, V = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
    R = U @ E @ V
    s = (S * np.diag(E)).sum() / (w[:, None] * (a - ma) ** 2).sum()
    return s, R, mb - s * R @ ma


w = np.ones(len(A))
# robust fit: photos that disagree count less
for _ in range(30):
    s, R, t = best_shift_turn_size(A, B, w)
    r = np.linalg.norm(s * A @ R.T + t - B, axis=1)
    w = 1 / (1 + (r / (1.5 * np.median(r) + 1e-9)) ** 2)
print(
    "camera positions agree: median %.2f mm, 90%% %.2f mm, worst %.1f mm; 1 model unit = %.2f mm"
    % (np.median(r), np.percentile(r, 90), r.max(), s)
)
bad = [k for k, v in zip(in_both, r) if v > 25]
print(
    "photos that disagree by more than 25 mm:",
    bad,
    " placed only by the builder:",
    sorted(set(builder_places) - set(app_photos)),
    " not placed by it:",
    sorted(set(json.load(open(f"photos/all{tag[0]}.json"))) - set(builder_places)),
)
np.savez(f"photos/{tag}_sim.npz", s=s, R=R, t=t)
m = trimesh.load(obj, process=False, force="mesh")
v = s * np.asarray(m.vertices) @ R.T + t
f = np.asarray(m.faces)
print("raw model: %d triangles" % len(f))
tex = m.visual.material
im = getattr(tex, "baseColorTexture", None) or getattr(tex, "image", None)
im = np.asarray(im.convert("RGB"))
uv = np.asarray(m.visual.uv)
H, W = im.shape[:2]
col = im[
    np.clip(((1 - uv[:, 1]) * (H - 1)).round().astype(int), 0, H - 1),
    np.clip((uv[:, 0] * (W - 1)).round().astype(int), 0, W - 1),
]
print("texture", W, "x", H)
c = col.astype(int)
white = (
    (c.max(1) - c.min(1) < 50)
    & (c.min(1) > 90)
    & (np.abs(v[:, 0] + 100) < 500)
    & (np.abs(v[:, 2]) < 450)
    & (v[:, 1] < 80)
)
h = np.histogram(v[white, 1], bins=np.arange(-40, 80, 1))
table = float(h[1][h[0].argmax()] + 0.5)
print("table height %.1f mm" % table)
np.savez(f"photos/{tag}_full.npz", v=v.astype(np.float32), f=f.astype(np.int32), col=col, table=table)
