# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "opencv-python-headless>=4.10", "pillow>=10.4", "trimesh>=4.4", "usd-core>=24.8"]
# ///
"""Writes the finished photo model of one track as a USDZ file in true size, only the track.

NEEDS PRIVATE DATA, see Input. It is not in this repository.

    JFD12_PRIVATE=<folder> uv run code/measure/photos/export_usdz.py <A or B> <model.obj> <target file>

Input   work/photos/<track>_full.npz, <track>_faces.npz, the .obj model of the builder with its texture
Output  the target file; its name has to end with usdz. Every part of the texture that does not belong to the track is
        painted grey, so nothing of the room is left in it.
Time    about 20 seconds
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from private_data import go_to_work_folder

go_to_work_folder()


Image.MAX_IMAGE_PIXELS = None
track, obj, dest = sys.argv[1:4]
full = np.load(f"photos/{track}_full.npz")
faces = np.load(f"photos/{track}_faces.npz")["f"]
model = trimesh.load(obj, process=False, force="mesh")
uv = np.asarray(model.visual.uv)
v = full["v"].astype(float)
table = float(full["table"])
assert len(uv) == len(v)
texture = np.asarray(
    (getattr(model.visual.material, "image", None) or model.visual.material.baseColorTexture).convert("RGB")
)
H, W = texture.shape[:2]
on_track = np.zeros((H, W), np.uint8)
t = np.stack([uv[faces][..., 0] * (W - 1), (1 - uv[faces][..., 1]) * (H - 1)], -1).round().astype(np.int32)
for tri in t:
    cv2.fillConvexPoly(on_track, tri, 255)
on_track = cv2.dilate(on_track, np.ones((9, 9), np.uint8))
out = np.where(on_track[..., None] > 0, texture, np.uint8(128))
print("texture kept %.0f%%" % (100 * (on_track > 0).mean()))
d = "photos/export_" + track
os.makedirs(d, exist_ok=True)
Image.fromarray(out).resize((W // 2, H // 2), Image.LANCZOS).save(d + "/track.jpg", quality=93)
u, inv = np.unique(faces, return_inverse=True)
c = (v[u].min(0) + v[u].max(0)) / 2
p = (v[u] - [c[0], table, c[2]]) / 1000
n = trimesh.Trimesh(v[u], inv.reshape(-1, 3), process=False).vertex_normals
s = Usd.Stage.CreateNew(d + "/track.usdc") if not os.path.exists(d + "/track.usdc") else Usd.Stage.CreateInMemory()
UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.y)
UsdGeom.SetStageMetersPerUnit(s, 1.0)
root = UsdGeom.Xform.Define(s, "/Track")
s.SetDefaultPrim(root.GetPrim())
g = UsdGeom.Mesh.Define(s, "/Track/Shape")
g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))
g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(inv.ravel().astype(np.int32)))
g.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
g.SetNormalsInterpolation("vertex")
g.CreateSubdivisionSchemeAttr("none")
g.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([p.min(0), p.max(0)], np.float32)))
UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
    Vt.Vec2fArray.FromNumpy(uv[u].astype(np.float32))
)
M = UsdShade.Material.Define(s, "/Track/Plastic")
sh = UsdShade.Shader.Define(s, "/Track/Plastic/Surface")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
st = UsdShade.Shader.Define(s, "/Track/Plastic/St")
st.CreateIdAttr("UsdPrimvarReader_float2")
st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
tx = UsdShade.Shader.Define(s, "/Track/Plastic/Tex")
tx.CreateIdAttr("UsdUVTexture")
tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("track.jpg")
tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
M.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(M)
s.GetRootLayer().Export(d + "/track.usdc")
os.makedirs(os.path.dirname(dest), exist_ok=True)
ok = UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(d + "/track.usdc"), dest)
size = (p.max(0) - p.min(0)) * 100
print(
    "written",
    ok,
    dest,
    "%.1f MB" % (os.path.getsize(dest) / 1e6),
    "| track is %.1f x %.1f cm on the table, %.1f cm high" % (size[0], size[2], size[1]),
)
