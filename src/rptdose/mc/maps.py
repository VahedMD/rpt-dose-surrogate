# rptdose v0.2.1 | src/rptdose/mc/maps.py | file v0.2.1 | SPDX-License-Identifier: MIT
"""Phantom variants + activity basis for the superposition data engine (WP1).
v0.2.1: phantom() returns (hu, meta) only — activity is supplied separately by the runner.
Deterministic per (phantom_id, map_id). Lu-177 base maps; multi-isotope added later."""
import hashlib
import numpy as np
from .phantom import generate

def _seed(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)

def phantom(phantom_id, n=64, vox_mm=3.0):
    """Return (hu, meta). Geometry only; default activity/lesion from generate() are discarded."""
    hu, _act, _lesion, meta = generate(n=n, vox_mm=vox_mm, seed=_seed("phantom", phantom_id))
    return hu, meta

def activity(phantom_id, map_id, n=64, kind="blob", bg=0.05):
    rng = np.random.default_rng(_seed("act", phantom_id, map_id, kind))
    act = np.full((n, n, n), bg, dtype=np.float32)
    if kind == "uniform":
        act[:] = 1.0
    else:
        zz, yy, xx = np.mgrid[0:n, 0:n, 0:n]
        for _ in range(int(rng.integers(1, 4))):
            c = rng.integers(n // 4, 3 * n // 4, size=3)
            s = rng.uniform(n * 0.06, n * 0.16)
            amp = rng.uniform(0.5, 1.5)
            r2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 + (zz - c[2]) ** 2
            act += (amp * np.exp(-r2 / (2 * s * s))).astype(np.float32)
    return act

def basis(phantom_id, k=30, n=64, vox_mm=3.0):
    hu, meta = phantom(phantom_id, n, vox_mm)
    maps = []
    for j in range(k):
        kind = "uniform" if j == 0 else "blob"
        maps.append({"map_id": f"m{j:03d}", "kind": kind,
                     "act": activity(phantom_id, f"m{j:03d}", n, kind)})
    return hu, maps, meta
