"""Reads a phone scan of a whole track: points in mm, triangles and the colour of every point.

The app Scaniverse made the scans. It may have used photos for them, not LiDAR, see benchmarks/lidar_against_photos/.

Not a script of its own, scale_from_lidar.py uses it.

Input  scan_A.glb from the Scaniverse app (private)
"""

import io
import json
import struct

import numpy as np
from PIL import Image

from private_data import private_file


def read_scan(k):
    raw = open(private_file("scan_" + k), "rb").read()
    n = struct.unpack_from("<I", raw, 12)[0]
    header = json.loads(raw[20 : 20 + n])
    body = 28 + n
    buffer_views = header["bufferViews"]
    read_numbers = lambda i, t: np.frombuffer(
        raw, t, buffer_views[i]["byteLength"] // 4, body + buffer_views[i]["byteOffset"]
    )
    texture = np.array(Image.open(io.BytesIO(raw[body : body + buffer_views[0]["byteLength"]])).convert("RGB"))
    p = read_numbers(1, "<f4").reshape(-1, 3) * 1000.0
    uv = read_numbers(2, "<f4").reshape(-1, 2)
    f = read_numbers(3, "<u4").reshape(-1, 3)
    H, W = texture.shape[:2]
    colour_at = lambda uv: texture[
        np.clip((uv[:, 1] * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
    ]
    # points in mm, places in the texture, triangles, and a function that gives the colour at a place in the texture
    return p, uv, f, colour_at
