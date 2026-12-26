"""Applies the movements found by the adjustment to the cameras, saves and loads cameras. Imported by other scripts.

Output  work/jump3_photos/cam_<run>.npz
"""

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from jump3_photos.jump_frame import photos_of_track

CENTRE = np.array([30.0, 250.0, 0.0])


def moved(L, ids, pose):
    ids = [str(i) for i in ids]
    out = []
    for p in L:
        if p["id"] not in ids:
            continue
        q = pose[ids.index(p["id"])]
        R = Ro.from_rotvec(q[3:6]).as_matrix()
        M = p["M"]
        N = np.c_[M[:, :3] @ R, M[:, :3] @ (CENTRE + q[:3] - R @ CENTRE) + M[:, 3]]
        out.append(dict(p, M=N, C=-N[:, :3].T @ N[:, 3], f=p["f"] * np.exp(q[6]) if len(q) > 6 else p["f"]))
    return out


def save(fn, L):
    np.savez(fn, ids=np.array([p["id"] for p in L]), M=np.array([p["M"] for p in L]), f=np.array([p["f"] for p in L]))


def load(tag, fn, half=""):
    z = np.load(fn)
    ids = [str(i) for i in z["ids"]]
    out = []
    for p in photos_of_track(tag, half):
        if p["id"] in ids:
            k = ids.index(p["id"])
            M = z["M"][k]
            out.append(dict(p, M=M, C=-M[:, :3].T @ M[:, 3], f=float(z["f"][k]) if "f" in z.files else p["f"]))
    return out
