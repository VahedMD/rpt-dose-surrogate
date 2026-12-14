# rptdose v0.1.0 | src/rptdose/data/io.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""Pure-python MetaImage (.mhd/.raw) IO. Arrays are [z,y,x], float32, little-endian.
No SimpleITK/ITK dependency -> CI-safe. GATE/ITK reads these files natively."""
import pathlib
import numpy as np

def write_mhd(path, arr, spacing_mm):
    path = pathlib.Path(path)
    arr = np.ascontiguousarray(arr, dtype=np.float32)   # [z,y,x]
    raw = path.with_suffix(".raw")
    nz, ny, nx = arr.shape
    sx, sy, sz = spacing_mm
    hdr = (
        "ObjectType = Image\n"
        "NDims = 3\n"
        "BinaryData = True\n"
        "BinaryDataByteOrderMSB = False\n"
        "CompressedData = False\n"
        "TransformMatrix = 1 0 0 0 1 0 0 0 1\n"
        "Offset = 0 0 0\n"
        "CenterOfRotation = 0 0 0\n"
        "AnatomicalOrientation = RAI\n"
        f"ElementSpacing = {sx} {sy} {sz}\n"
        f"DimSize = {nx} {ny} {nz}\n"
        "ElementType = MET_FLOAT\n"
        f"ElementDataFile = {raw.name}\n"
    )
    path.write_text(hdr)
    arr.tofile(raw)
    return path

def read_mhd(path):
    path = pathlib.Path(path)
    meta = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    nx, ny, nz = (int(x) for x in meta["DimSize"].split())
    spacing = tuple(float(x) for x in meta["ElementSpacing"].split())
    raw = path.parent / meta["ElementDataFile"]
    arr = np.fromfile(raw, dtype=np.float32).reshape(nz, ny, nx)
    return arr, spacing
