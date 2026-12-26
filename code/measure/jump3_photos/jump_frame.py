"""Frame of jump 3 and the cameras of the photos in it. Imported by the other scripts of this folder.

Input   work/photos/cal_A.json, cal_B.json (photos/calibrate_photos.py; cal_A1, cal_A2, cal_B1, cal_B2 are made from
        half of the photos each), T_B_to_A.npy, A_guide.npz, and the photos (private)

A place on the jump has three numbers in mm: d along the take-off direction, the height, and n sideways (plus is to the
right of a driver). Both tracks are measured in the frame and at the scale of track A.
"""

import os
import warnings

from photos.photo_tools import mesh
from photos.photo_tools import shots as _shots

os.environ.setdefault("OMP_NUM_THREADS", "1")
for _t in "AB":
    os.environ.setdefault("CAL_" + _t, f"photos/cal_{_t}.json")

warnings.filterwarnings("ignore")
import cv2
import numpy as np

cv2.setNumThreads(1)

FOLDER = "jump3_photos/"
# in the frame of track A: the edge of the green ramp; the height stays absolute
ORIGIN = np.array([-107.0, 0.0, -71.7])  # y kept absolute (height above the frame's zero)
FORWARD = np.array([-0.869, 0, 0.495])
FORWARD /= np.linalg.norm(FORWARD)
UP = np.array([0, 1.0, 0])
SIDEWAYS = np.array([-0.495, 0, -0.869])
SIDEWAYS /= np.linalg.norm(SIDEWAYS)
FRAME = np.c_[FORWARD, UP, SIDEWAYS]  # columns: d, height, sideways
B_TO_A = np.load("photos/T_B_to_A.npy")
A_TO_B = np.linalg.inv(B_TO_A)


def to_jump_frame(X):
    return (np.asarray(X, float) - ORIGIN) @ FRAME


def photos_of_track(tag, half=""):
    """cameras with everything expressed in the common (d,h,n) frame: P maps (d,h,n) to camera coordinates in mm (A's
    scale)
    """
    os.environ["CAL_" + tag] = f"photos/cal_{tag}{half}.json"
    L = _shots(tag)
    os.environ["CAL_" + tag] = f"photos/cal_{tag}.json"
    out = []
    for s in L:
        T = np.array(s["T"])
        if tag == "B":  # X_B = TAB X_A ; camera coords = R X_B + t ; keep A's scale
            R = T[:, :3] @ A_TO_B[:3, :3]
            t = T[:, :3] @ A_TO_B[:3, 3] + T[:, 3]
            k = np.cbrt(np.linalg.det(R))
            T = np.c_[R / k, t / k]
        M = np.c_[T[:, :3] @ FRAME, T[:, :3] @ ORIGIN + T[:, 3]]  # camera = M[:,:3] q + M[:,3]
        C = -M[:, :3].T @ M[:, 3]
        c = s["cal"]
        f = 26 / 43.2666 * 5040 * 1.0192 * np.exp(c["g"])
        out.append(
            dict(
                id=s["id"],
                file=s["file"],
                tag=tag,
                M=M,
                C=C,
                f=f,
                k=np.array(c["k"]),
                s=np.array(c["s"]),
                sharp=s["sharp"],
                npt=c["n"],
            )
        )
    return out


def to_pixels(ph, q):
    """(d,h,n) -> pixel (x right, y down; pixel centres at .5), depth"""
    q = np.asarray(q, float)
    X = q.reshape(-1, 3) @ ph["M"][:, :3].T + ph["M"][:, 3]
    z = X[:, 2]
    a = X[:, :2] / np.maximum(z, 1)[:, None]
    r = (a**2).sum(1)
    uv = a * (1 + ph["k"][0] * r + ph["k"][1] * r * r)[:, None] * ph["f"] + np.array([1512.0, 2016.0]) + ph["s"]
    return uv.reshape(q.shape[:-1] + (2,)), z.reshape(q.shape[:-1])


_meshes = {}


def mesh_with_rays(tag):
    """mesh in the (d,h,n) frame with a ray tracer"""
    if tag not in _meshes:
        import trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector

        m = mesh(tag)
        v = np.asarray(m.vertices).astype(float)
        if tag == "B":
            v = v @ B_TO_A[:3, :3].T + B_TO_A[:3, 3]
        m = trimesh.Trimesh(to_jump_frame(v), m.faces, process=False)
        _meshes[tag] = (m, RayMeshIntersector(m))
    return _meshes[tag]


def visible(tag, ph, q, lift=4.0):
    """which points q are not hidden by the mesh, seen from the photo"""
    # A's model decides what hides what for B too: B's own model has bumps and holes in this area
    m, R = mesh_with_rays("A")
    q = np.asarray(q, float).reshape(-1, 3)
    d = ph["C"] - q
    r = np.linalg.norm(d, axis=1)
    d /= r[:, None]
    loc, ry, _ = R.intersects_location(q + lift * d, d, multiple_hits=False)
    v = np.ones(len(q), bool)
    v[ry] = False
    return v
