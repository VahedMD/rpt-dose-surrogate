# rptdose v0.4.1 | src/rptdose/mc/stress.py | file v0.4.1 | SPDX-License-Identifier: MIT
"""Interface-adjacent activity: place a hot blob AT a lung/bone boundary so the
interface dose is stressed (this is where DVK fails and our surrogate must win)."""
import hashlib
import numpy as np
from ..mc import maps

def _seed(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:8], 16)

def stress_activity(phantom_id, map_id, n=64, vox_mm=3.0, bg=0.05):
    hu, meta = maps.phantom(phantom_id, n, vox_mm)
    rng = np.random.default_rng(_seed("stress", phantom_id, map_id))
    lz = meta.get("lung_z", [n // 8, 3 * n // 16])
    bz = meta.get("bone_z", [11 * n // 16, 7 * n // 8])
    zb = lz[1] if (_seed(map_id) % 2 == 0) else bz[0]      # lung-top or bone-bottom boundary
    cx = n // 2 + int(rng.integers(-n // 8, n // 8))
    cy = n // 2 + int(rng.integers(-n // 8, n // 8))
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n]
    s = n * 0.08
    act = bg + 1.2 * np.exp(-((xx - cx)**2 + (yy - cy)**2 + (zz - zb)**2) / (2 * s * s))
    return act.astype(np.float32), hu
