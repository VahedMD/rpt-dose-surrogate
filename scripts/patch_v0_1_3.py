# scripts/patch_v0_1_3.py | project v0.1.3 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.1.3"
def hdr(p, fv="0.1.3"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

PHANTOM = hdr("src/rptdose/mc/phantom.py") + r'''"""Deterministic synthetic heterogeneous phantom (water/lung/bone + spherical lesion).
v0.1.3: slab/lesion positions scale with n -> works for any grid size (was n=64-only)."""
import numpy as np

def generate(n=64, vox_mm=3.0, lesion_r=None, seed=0):
    """Return (hu, act, lesion_mask, meta). Deterministic in seed. Slabs scale with n.
    Note: for very small n the lesion could approach a slab; default sizing keeps them clear."""
    if lesion_r is None:
        lesion_r = max(2, int(round(n * 0.09)))      # ~6 for n=64, ~3 for n=32
    hu = np.zeros((n, n, n), dtype=np.float32)
    lung_z0, lung_z1 = int(round(n * 0.125)), int(round(n * 0.3125))   # 8..20 @64
    bone_z0, bone_z1 = int(round(n * 0.6875)), int(round(n * 0.875))   # 44..56 @64
    hu[:, :, lung_z0:lung_z1] = -800.0
    hu[:, :, bone_z0:bone_z1] = 1200.0
    c = n // 2
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n]
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2)
    lesion = r <= lesion_r
    hu[lesion] = 60.0
    act = np.full((n, n, n), 0.05, dtype=np.float32)
    act[lesion] = 1.0
    meta = {"n": n, "vox_mm": vox_mm, "lesion_r": lesion_r, "seed": seed,
            "lung_z": [lung_z0, lung_z1], "bone_z": [bone_z0, bone_z1],
            "classes": ["water", "lung", "bone", "lesion"]}
    return hu, act, lesion, meta
'''

def main():
    (ROOT / "src/rptdose/mc/phantom.py").write_text(PHANTOM)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- Fix: phantom slabs/lesion scale with n (was hardcoded for n=64; test n=32 failed).\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()