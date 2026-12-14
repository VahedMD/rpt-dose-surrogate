# scripts/patch_v0_1_4.py | project v0.1.4 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.1.4"
def hdr(p, fv="0.1.4"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

SEED = hdr("src/rptdose/mc/gate_seed.py") + r'''"""WP1 seed. v0.1.4: run() launches a FRESH OS interpreter (subprocess/exec) per run.
Why: opengate start_new_process uses fork on Linux, which inherits the parent's
SimulationEngine singleton -> child fatal. exec gives a clean process every time.
--in-process runs in the current interpreter (use only in a fresh process / single-run CLI)."""
import argparse, time, pathlib, json, os, sys, subprocess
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

def _run_in_process(out, primaries, threads, seed, n, vox_mm):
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

    t0 = time.time(); sim.run(); dt = time.time() - t0
    d, _ = read_mhd(_find(out, "output_dose.mhd", "dose_dose.mhd"))
    u, _ = read_mhd(_find(out, "output_dose_uncertainty.mhd", "dose_dose_uncertainty.mhd"))
    res = {"runtime_s": dt, "primaries": int(primaries),
           "primaries_per_s": primaries / dt if dt > 0 else None,
           "lesion_mean_dose": float(d[lesion].mean()),
           "lesion_median_rel_unc": float(np.median(u[lesion])),
           "max_rel_unc": float(np.nanmax(u)),
           "threads": int(threads), "seed": int(seed), "mode": "in_process",
           "env": report(), "meta": meta}
    (out / "seed_result.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "seed_result.npz", dose=d, unc=u, hu=hu, act=act, lesion=lesion)
    return res

def _run_fresh_process(out, primaries, threads, seed, n, vox_mm):
    out = pathlib.Path(out)
    src_dir = pathlib.Path(__file__).resolve().parents[2]   # .../src
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "rptdose.mc.gate_seed",
           "--out", str(out), "--primaries", str(int(primaries)),
           "--threads", str(int(threads)), "--seed", str(int(seed)),
           "--n", str(int(n)), "--vox-mm", str(float(vox_mm)), "--in-process"]
    subprocess.run(cmd, env=env, check=True)   # fresh interpreter -> no inherited engine
    return json.loads((out / "seed_result.json").read_text())

def run(out="outputs/seed", primaries=200_000, threads=4, seed=12345, n=64, vox_mm=3.0,
        new_process=True):
    if new_process:
        return _run_fresh_process(out, primaries, threads, seed, n, vox_mm)
    return _run_in_process(out, primaries, threads, seed, n, vox_mm)

def main(argv=None):
    ap = argparse.ArgumentParser(description="rptdose WP1 GATE10 Lu-177 seed (v0.1.4)")
    ap.add_argument("--out", default="outputs/seed")
    ap.add_argument("--primaries", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--vox-mm", type=float, default=3.0)
    ap.add_argument("--in-process", action="store_true", help="run in current interpreter (fresh process only)")
    a = ap.parse_args(argv)
    res = run(a.out, a.primaries, a.threads, a.seed, a.n, a.vox_mm, new_process=not a.in_process)
    print(json.dumps({k: res[k] for k in
          ("runtime_s", "primaries_per_s", "lesion_mean_dose", "lesion_median_rel_unc")}, indent=2))

if __name__ == "__main__":
    main()
'''

def main():
    (ROOT / "src/rptdose/mc/gate_seed.py").write_text(SEED)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- run() now uses a fresh OS interpreter (subprocess/exec) instead of opengate fork,\n"
             "  avoiding inherited SimulationEngine singleton in notebooks. --in-process for fresh CLI.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()