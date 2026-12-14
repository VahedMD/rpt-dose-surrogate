# scripts/patch_v0_1_2.py | project v0.1.2 | file v0.1.0 | SPDX-License-Identifier: MIT
# Run from repo root (local) or via %%writefile into the Kaggle clone, then execute.
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.1.2"
def hdr(p, fv="0.1.2"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

IO = hdr("src/rptdose/data/io.py") + r'''"""Pure-python MetaImage IO. Arrays [z,y,x]. Honors ElementType (GATE writes MET_DOUBLE)."""
import pathlib, zlib
import numpy as np
_MET = {"MET_CHAR": np.int8, "MET_UCHAR": np.uint8, "MET_SHORT": np.int16,
        "MET_USHORT": np.uint16, "MET_INT": np.int32, "MET_UINT": np.uint32,
        "MET_LONG": np.int64, "MET_ULONG": np.uint64,
        "MET_FLOAT": np.float32, "MET_DOUBLE": np.float64}

def write_mhd(path, arr, spacing_mm):
    path = pathlib.Path(path)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    raw = path.with_suffix(".raw"); nz, ny, nx = arr.shape; sx, sy, sz = spacing_mm
    path.write_text("ObjectType = Image\nNDims = 3\nBinaryData = True\n"
        "BinaryDataByteOrderMSB = False\nCompressedData = False\n"
        "TransformMatrix = 1 0 0 0 1 0 0 0 1\nOffset = 0 0 0\nCenterOfRotation = 0 0 0\n"
        "AnatomicalOrientation = RAI\n"
        f"ElementSpacing = {sx} {sy} {sz}\nDimSize = {nx} {ny} {nz}\n"
        "ElementType = MET_FLOAT\n" + f"ElementDataFile = {raw.name}\n")
    arr.tofile(raw); return path

def read_mhd(path):
    path = pathlib.Path(path); meta = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1); meta[k.strip()] = v.strip()
    nx, ny, nz = (int(x) for x in meta["DimSize"].split())
    spacing = tuple(float(x) for x in meta.get("ElementSpacing", "1 1 1").split())
    et = meta.get("ElementType", "MET_FLOAT")
    if et not in _MET: raise ValueError(f"Unsupported ElementType {et!r}")
    dtype = np.dtype(_MET[et])
    if meta.get("BinaryDataByteOrderMSB", "False").lower() == "true": dtype = dtype.newbyteorder(">")
    edf = meta["ElementDataFile"]
    if edf == "LOCAL": raise ValueError("ElementDataFile=LOCAL not supported")
    data = (path.parent / edf).read_bytes()
    if meta.get("CompressedData", "False").lower() == "true": data = zlib.decompress(data)
    arr = np.frombuffer(data, dtype=dtype)
    if arr.size != nx * ny * nz:
        raise ValueError(f"{path.name}: {arr.size} vs {nx*ny*nz} (ElementType={et})")
    return arr.reshape(nz, ny, nx).astype(np.float32, copy=False), spacing
'''

SEED = hdr("src/rptdose/mc/gate_seed.py") + r'''"""WP1 seed. v0.1.2: run in a fresh subprocess (start_new_process=True) so repeated
runs in one notebook/kernel are allowed (GATE = one SimulationEngine per process).
Also: MET_DOUBLE-safe reader, version-safe optional params, robust output discovery."""
import argparse, time, pathlib, json
import numpy as np
from ..data.io import write_mhd, read_mhd
from ..mc.phantom import generate
from ..env import report

def _try_set(obj, name, value):
    ui = getattr(obj, "user_info", None)
    if ui is not None:
        try:
            if name in ui: setattr(obj, name, value)
        except Exception: pass
        return
    try: setattr(obj, name, value)
    except Exception: pass

def _find(out, *names):
    for n in names:
        p = out / n
        if p.exists(): return p
    c = sorted(out.glob("*dose.mhd"))
    if c: return c[0]
    raise FileNotFoundError(f"No dose output in {out}; looked for {names}")

def run(out="outputs/seed", primaries=200_000, threads=4, seed=12345, n=64, vox_mm=3.0,
        new_process=True):
    import opengate as gate
    from opengate.utility import g4_units, get_data_folder
    from opengate.image import get_translation_between_images_center, read_image_info
    try:
        from opengate.geometry.materials import HounsfieldUnit_to_material
    except Exception:
        HounsfieldUnit_to_material = None

    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    hu, act, lesion, meta = generate(n=n, vox_mm=vox_mm, seed=seed)
    write_mhd(out / "phantom.mhd", hu, [vox_mm] * 3)
    write_mhd(out / "activity.mhd", act, [vox_mm] * 3)

    mm = g4_units.mm; m = g4_units.m; keV = g4_units.keV; s = g4_units.s; gcm3 = g4_units.g_cm3
    sim = gate.Simulation()
    sim.random_seed = int(seed); sim.number_of_threads = int(threads)
    sim.visu = False; sim.progress_bar = True; sim.output_dir = str(out)
    sim.world.size = [1 * m, 1 * m, 1 * m]; sim.world.material = "G4_AIR"

    ct = sim.add_volume("Image", "ct"); ct.image = str(out / "phantom.mhd"); ct.material = "G4_AIR"
    if HounsfieldUnit_to_material is not None:
        try:
            ct.voxel_materials, _ = HounsfieldUnit_to_material(
                sim, 0.05 * gcm3,
                str(get_data_folder() / "Schneider2000MaterialsTable.txt"),
                str(get_data_folder() / "Schneider2000DensitiesTable.txt"))
        except Exception:
            ct.voxel_materials = [[-2000, -500, "G4_AIR"], [-500, 100, "G4_WATER"],
                                  [100, 3000, "G4_BONE_COMPACT_ICRU"]]
    else:
        ct.voxel_materials = [[-2000, -500, "G4_AIR"], [-500, 100, "G4_WATER"],
                              [100, 3000, "G4_BONE_COMPACT_ICRU"]]
    ct.dump_label_image = str(out / "labels.mhd")
    _try_set(ct, "voxel_navigation", "nested")

    src = sim.add_source("VoxelSource", "vox"); src.attached_to = "ct"
    src.image = str(out / "activity.mhd"); src.particle = "ion"
    src.ion.Z = 71; src.ion.A = 177; src.ion.E = 0 * keV
    src.number_of_primaries = int(primaries); src.direction.type = "iso"
    src.position.translation = get_translation_between_images_center(
        str(out / "phantom.mhd"), str(out / "activity.mhd"))

    sim.physics_manager.physics_list_name = "G4EmStandardPhysics_option4"
    sim.physics_manager.enable_decay = True
    sim.physics_manager.set_production_cut("world", "all", 1 * m)
    sim.physics_manager.set_production_cut("ct", "all", 1 * mm)
    sim.run_timing_intervals = [[0, 1 * s]]

    info = read_image_info(str(out / "activity.mhd"))
    dose = sim.add_actor("DoseActor", "dose"); dose.attached_to = "ct"
    dose.size = info.size; dose.spacing = info.spacing
    dose.translation = src.position.translation
    dose.output_coordinate_system = "attached_to_image"; dose.hit_type = "random"
    dose.output_filename = "output.mhd"
    dose.dose.active = True; dose.dose_uncertainty.active = True
    if hasattr(dose, "dose_squared"): dose.dose_squared.active = True
    stats = sim.add_actor("SimulationStatisticsActor", "stats")
    stats.track_types_flag = True; stats.output_filename = "stats.txt"

    t0 = time.time()
    if new_process:
        try:
            sim.run(start_new_process=True)   # fresh engine per run -> notebook-safe
        except TypeError:
            sim.run()                          # very old opengate fallback
    else:
        sim.run()
    dt = time.time() - t0

    d, _ = read_mhd(_find(out, "output_dose.mhd", "dose_dose.mhd"))
    u, _ = read_mhd(_find(out, "output_dose_uncertainty.mhd", "dose_dose_uncertainty.mhd"))
    res = {"runtime_s": dt, "primaries": int(primaries),
           "primaries_per_s": primaries / dt if dt > 0 else None,
           "lesion_mean_dose": float(d[lesion].mean()),
           "lesion_median_rel_unc": float(np.median(u[lesion])),
           "max_rel_unc": float(np.nanmax(u)),
           "threads": int(threads), "seed": int(seed), "new_process": bool(new_process),
           "env": report(), "meta": meta}
    (out / "seed_result.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "seed_result.npz", dose=d, unc=u, hu=hu, act=act, lesion=lesion)
    return res

def main(argv=None):
    ap = argparse.ArgumentParser(description="rptdose WP1 GATE10 Lu-177 seed (v0.1.2)")
    ap.add_argument("--out", default="outputs/seed")
    ap.add_argument("--primaries", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--vox-mm", type=float, default=3.0)
    ap.add_argument("--in-process", action="store_true", help="disable subprocess (single-run CLI)")
    a = ap.parse_args(argv)
    res = run(a.out, a.primaries, a.threads, a.seed, a.n, a.vox_mm, new_process=not a.in_process)
    print(json.dumps({k: res[k] for k in
          ("runtime_s", "primaries_per_s", "lesion_mean_dose", "lesion_median_rel_unc")}, indent=2))

if __name__ == "__main__":
    main()
'''

def main():
    (ROOT / "src/rptdose/data/io.py").write_text(IO)
    (ROOT / "src/rptdose/mc/gate_seed.py").write_text(SEED)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- Run GATE in a fresh subprocess (start_new_process=True) -> repeated notebook runs allowed.\n"
             "- Includes v0.1.1 fixes: MET_DOUBLE reader, version-safe params, output discovery.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()