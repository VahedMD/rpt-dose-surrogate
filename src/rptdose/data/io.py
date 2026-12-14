# rptdose v0.1.1 | src/rptdose/data/io.py | file v0.1.1 | SPDX-License-Identifier: MIT
"""Pure-python MetaImage (.mhd/.raw) IO. Arrays [z,y,x].
v0.1.1: honor ElementType (GATE DoseActor writes MET_DOUBLE), byte order, compression."""
import pathlib, zlib
import numpy as np

_MET = {"MET_CHAR": np.int8, "MET_UCHAR": np.uint8, "MET_SHORT": np.int16,
        "MET_USHORT": np.uint16, "MET_INT": np.int32, "MET_UINT": np.uint32,
        "MET_LONG": np.int64, "MET_ULONG": np.uint64,
        "MET_FLOAT": np.float32, "MET_DOUBLE": np.float64}

def write_mhd(path, arr, spacing_mm):
    path = pathlib.Path(path)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    raw = path.with_suffix(".raw")
    nz, ny, nx = arr.shape
    sx, sy, sz = spacing_mm
    hdr = ("ObjectType = Image\nNDims = 3\nBinaryData = True\n"
           "BinaryDataByteOrderMSB = False\nCompressedData = False\n"
           "TransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = 0 0 0\n"
           "CenterOfRotation = 0 0 0\nAnatomicalOrientation = RAI\n"
           f"ElementSpacing = {sx} {sy} {sz}\nDimSize = {nx} {ny} {nz}\n"
           "ElementType = MET_FLOAT\n"
           f"ElementDataFile = {raw.name}\n")
    path.write_text(hdr); arr.tofile(raw)
    return path

def read_mhd(path):
    path = pathlib.Path(path)
    meta = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1); meta[k.strip()] = v.strip()
    nx, ny, nz = (int(x) for x in meta["DimSize"].split())
    spacing = tuple(float(x) for x in meta.get("ElementSpacing", "1 1 1").split())
    et = meta.get("ElementType", "MET_FLOAT")
    if et not in _MET:
        raise ValueError(f"Unsupported ElementType {et!r} in {path.name}")
    dtype = np.dtype(_MET[et])
    if meta.get("BinaryDataByteOrderMSB", "False").lower() == "true":
        dtype = dtype.newbyteorder(">")
    edf = meta["ElementDataFile"]
    if edf == "LOCAL":
        raise ValueError("ElementDataFile=LOCAL not supported")
    data = (path.parent / edf).read_bytes()
    if meta.get("CompressedData", "False").lower() == "true":
        data = zlib.decompress(data)
    arr = np.frombuffer(data, dtype=dtype)
    if arr.size != nx * ny * nz:
        raise ValueError(f"{path.name}: {arr.size} elements vs expected {nx*ny*nz} "
                         f"(ElementType={et}); check dtype/compression.")
    return arr.reshape(nz, ny, nx).astype(np.float32, copy=False), spacing
