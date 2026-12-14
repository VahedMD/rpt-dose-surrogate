# rptdose v0.1.0 | src/rptdose/mc/phantom.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""Deterministic synthetic heterogeneous phantom (water/lung/bone + spherical lesion)."""
import numpy as np

def generate(n=64, vox_mm=3.0, lesion_r=6, seed=0):
    rng = np.random.default_rng(seed)
    hu = np.zeros((n, n, n), dtype=np.float32)
    hu[:, :, 8:20] = -800.0     # lung slab
    hu[:, :, 44:56] = 1200.0    # bone slab
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n]
    c = n // 2
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2)
    lesion = r <= lesion_r
    hu[lesion] = 60.0
    act = np.full((n, n, n), 0.05, dtype=np.float32)
    act[lesion] = 1.0
    meta = {"n": n, "vox_mm": vox_mm, "lesion_r": lesion_r, "seed": seed,
            "classes": ["water", "lung", "bone", "lesion"]}
    return hu, act, lesion, meta
