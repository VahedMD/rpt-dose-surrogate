# rptdose v0.2.0 | src/rptdose/mc/gate_seed.py | file v0.2.0 | SPDX-License-Identifier: MIT
"""GATE10 Lu-177 voxel dosimetry. v0.2.0: accept precomputed HU/activity maps (--hu/--act)
so the batch runner can supply a phantom+activity basis. Fresh-interpreter subprocess per run."""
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

def _in_process(out, primaries, threads, seed, n, vox_mm, hu_path=None, act_path=None):
    import opengate as gate
    from opengate.utility import g4_units, get_data_folder
    from opengate.image import get_translation_between_images_center, read_image_info
    try:
        from opengate.geometry.materials import HounsfieldUnit_to_material
    except Exception:
        HounsfieldUnit_to_material = None
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)

    if hu_path and act_path:
        hu, _ = read_mhd(hu_path); act, _ = read_mhd(act_path)
        n = hu.shape[0]; meta = {"n": n, "vox_mm": vox_mm, "source": "precomputed"}
        write_mhd(out / "phantom.mhd", hu, [vox_mm] * 3)
        write_mhd(out / "activity.mhd", act, [vox_mm] * 3)
    else:
        hu, act, _, meta = generate(n=n, vox_mm=vox_mm, seed=seed)
        write_mhd(out / "phantom.mhd", hu, [vox_mm] * 3)
        write_mhd(out / "activity.mhd", act, [vox_mm] * 3)
    lesion = act >= 0.5 * float(act.max())   # hot-region mask for reporting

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
           "lesion_mean_dose": float(d[lesion].mean()) if lesion.any() else None,
           "lesion_median_rel_unc": float(np.median(u[lesion])) if lesion.any() else None,
           "max_rel_unc": float(np.nanmax(u)),
           "threads": int(threads), "seed": int(seed), "mode": "in_process",
           "env": report(), "meta": meta}
    (out / "seed_result.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "seed_result.npz", dose=d, unc=u, hu=hu, act=act, lesion=lesion)
    return res

def _fresh(out, primaries, threads, seed, n, vox_mm, hu_path=None, act_path=None):
    out = pathlib.Path(out)
    src_dir = pathlib.Path(__file__).resolve().parents[2]
    env = dict(os.environ); env["PYTHONPATH"] = str(src_dir) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "rptdose.mc.gate_seed", "--out", str(out),
           "--primaries", str(int(primaries)), "--threads", str(int(threads)),
           "--seed", str(int(seed)), "--n", str(int(n)), "--vox-mm", str(float(vox_mm)), "--in-process"]
    if hu_path: cmd += ["--hu", str(hu_path)]
    if act_path: cmd += ["--act", str(act_path)]
    subprocess.run(cmd, env=env, check=True)
    return json.loads((out / "seed_result.json").read_text())

def run(out="outputs/seed", primaries=200_000, threads=4, seed=12345, n=64, vox_mm=3.0,
        new_process=True, hu_path=None, act_path=None):
    if new_process:
        return _fresh(out, primaries, threads, seed, n, vox_mm, hu_path, act_path)
    return _in_process(out, primaries, threads, seed, n, vox_mm, hu_path, act_path)

def main(argv=None):
    ap = argparse.ArgumentParser(description="rptdose GATE10 Lu-177 voxel dosimetry (v0.2.0)")
    ap.add_argument("--out", default="outputs/seed")
    ap.add_argument("--primaries", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--vox-mm", type=float, default=3.0)
    ap.add_argument("--hu", default=None); ap.add_argument("--act", default=None)
    ap.add_argument("--in-process", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.out, a.primaries, a.threads, a.seed, a.n, a.vox_mm,
              new_process=not a.in_process, hu_path=a.hu, act_path=a.act)
    print(json.dumps({k: res[k] for k in
          ("runtime_s", "primaries_per_s", "lesion_mean_dose", "lesion_median_rel_unc")}, indent=2))

if __name__ == "__main__":
    main()
