# scripts/patch_v0_2_1.py | project v0.2.1 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.1"
def hdr(p, fv="0.2.1"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

MAPS = hdr("src/rptdose/mc/maps.py") + r'''"""Phantom variants + activity basis for the superposition data engine (WP1).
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
'''

def main():
    (ROOT / "src/rptdose/mc/maps.py").write_text(MAPS)

    r = ROOT / "src/rptdose/mc/runner.py"
    t = r.read_text()
    old = "hu, _, _ = maps.phantom(pid, n, vox_mm)"
    new = "hu, _ = maps.phantom(pid, n, vox_mm)"
    if old not in t:
        raise SystemExit(f"runner.py: expected line not found — check version. Looking for:\n  {old}")
    r.write_text(t.replace(old, new))

    tf = ROOT / "tests/test_maps.py"
    t = tf.read_text()
    t = t.replace('hu1, _, _ = maps.phantom("p000", n=32)', 'hu1, _ = maps.phantom("p000", n=32)')
    t = t.replace('hu2, _, _ = maps.phantom("p000", n=32)', 'hu2, _ = maps.phantom("p000", n=32)')
    tf.write_text(t)

    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- Fix: maps.phantom() returns (hu, meta); runner/test unpack corrected (was 3-vs-4 tuple).\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()