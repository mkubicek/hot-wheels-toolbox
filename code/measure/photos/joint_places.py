# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "trimesh>=4.4"]
# ///
"""Places and directions of the four road joints of the upper bend, read by hand from the photos of A.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/joint_places.py

Input   work/photos/A_toy.npz (only for the height of the road at each joint)
Output  work/photos/joints.json
Time    less than 1 second
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


z = np.load("photos/A_toy.npz")
V, F = z["v"].astype(float), z["f"]
model = trimesh.Trimesh(V, F, process=False)
np.random.seed(0)
samples, fi = trimesh.sample.sample_surface(model, 1500000)
normals = model.face_normals[fi]
joints = {
    "1st blue": ((-209, -233), (-0.094, -0.9955)),
    "2nd blue": ((-34, -327.5), (0.782, 0.622)),
    "3rd blue": ((17.7, -226.5), (0.044, 0.999)),
    "to green": ((-31.5, -115.0), (-0.799, 0.602)),
}
with_height = {}
for k, ((x, zz), d) in joints.items():
    q = (
        (np.hypot(samples[:, 0] - x, samples[:, 2] - zz) < 9)
        & (normals[:, 1] > 0.8)
        & (samples[:, 1] > 235)
        & (samples[:, 1] < 310)
    )
    y = float(np.median(samples[q, 1]))
    with_height[k] = dict(at=[x, y, zz], dir=d, half=13)
    print(k, "height %.1f" % y, q.sum())
json.dump(with_height, open("photos/joints.json", "w"))
# better values for two of them, read from the flattened photos later
joints = json.load(open("photos/joints.json"))
joints["2nd blue"].update(at=[-35.64, joints["2nd blue"]["at"][1], -328.8], dir=[0.8697, 0.4935])
joints["3rd blue"].update(at=[17.73, joints["3rd blue"]["at"][1], -225.8], dir=[-0.010, 1.0])
json.dump(joints, open("photos/joints.json", "w"))
print(joints)
