# scripts/patch_v0_2_6.py | project v0.2.6 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.6"
def hdr(p, fv="0.2.6"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

# --- gate_seed: identical to v0.2.5 except random_seed clamped to >=1 ---
GATE = hdr("src/rptdose/mc/gate_seed.py") + r'''"""GATE10 Lu-177 voxel dosimetry. Accepts precomputed HU/activity (--hu/--act).
Fresh-interpreter subprocess per run. v0.2.6: random_seed clamped >=1 (Geant4 rejects seed 0)."""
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
    else:
        hu, act, _, meta = generate(n=n, vox_mm=vox_mm, seed=seed)
    write_mhd(out / "phantom.mhd", hu, [vox_mm] * 3)
    write_mhd(out / "activity.mhd", act, [vox_mm] * 3)
    lesion = act >= 0.5 * float(act.max())

    mm = g4_units.mm; m = g4_units.m; keV = g4_units.keV; s = g4_units.s; gcm3 = g4_units.g_cm3
    sim = gate.Simulation()
    sim.random_seed = max(1, int(seed))     # Geant4 setTheSeed requires nonzero
    sim.number_of_threads = int(threads)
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
    ap = argparse.ArgumentParser(description="rptdose GATE10 Lu-177 voxel dosimetry (v0.2.6)")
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
'''

# --- runner: identical to v0.2.5 except populate seed +1 and requeue failed maps ---
RUNNER = hdr("src/rptdose/mc/runner.py") + r'''"""Manifest-driven, session-resumable, shardable MC batch runner (WP1).
v0.2.6: nonzero seeds (1000*p+j+1); requeue 'failed' maps on start so fixed bugs retry."""
import argparse, time, pathlib, json
from ..manifest import connect, add_run, claim_next, requeue_running, set_status
from ..mc import maps
from ..mc.gate_seed import run as run_map
from ..data.io import write_mhd

def populate(db, phantoms, k=30, n=64, primaries=2_000_000, isotope="Lu177",
             shard=0, num_shards=1):
    con = connect(db); added = 0
    for p in range(phantoms):
        if p % num_shards != shard:
            continue
        pid = f"p{p:03d}"
        for j in range(k):
            add_run(con, pid, f"m{j:03d}", isotope, seed=1000 * p + j + 1,   # >=1 (Geant4 rejects 0)
                    primaries=primaries, notes=f"n={n};shard={shard}/{num_shards}")
            added += 1
    return added

def migrate_from_single(single_db, single_out, shard_db, shard_out, shard, num_shards):
    import sqlite3, shutil
    single_out = pathlib.Path(single_out); shard_out = pathlib.Path(shard_out)
    shard_out.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(single_db); dst = connect(shard_db)
    n_rows = 0; n_copied = 0
    for row in src.execute("SELECT phantom_id,map_id,isotope,seed,primaries,status,out_dir,"
                           "runtime_s,created_at,notes FROM runs"):
        pid = row[0]
        try: p = int(pid[1:])
        except Exception: continue
        if p % num_shards != shard: continue
        if dst.execute("SELECT 1 FROM runs WHERE phantom_id=? AND map_id=?", (pid, row[1])).fetchone():
            continue
        dst.execute("INSERT INTO runs(phantom_id,map_id,isotope,seed,primaries,status,out_dir,"
                    "runtime_s,created_at,notes) VALUES(?,?,?,?,?,?,?,?,?,?)", row)
        n_rows += 1
        sdir = single_out / pid / row[1]; ddir = shard_out / pid / row[1]
        if sdir.exists() and not ddir.exists():
            shutil.copytree(sdir, ddir); n_copied += 1
    dst.commit(); src.close()
    print(f"migrated shard {shard}/{num_shards}: {n_rows} rows, {n_copied} output dirs")
    return n_rows

def run_batch(db, out_root="outputs/batch", threads=4, budget_h=10.0, n=64, vox_mm=3.0):
    out_root = pathlib.Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    con = connect(db)
    rq = requeue_running(con)
    if rq: print(f"requeued {rq} stale 'running' maps")
    fq = con.execute("UPDATE runs SET status='pending' WHERE status='failed'").rowcount
    con.commit()
    if fq: print(f"requeued {fq} 'failed' maps (will retry)")
    t0 = time.time(); budget_s = budget_h * 3600; done = 0
    while True:
        if time.time() - t0 > budget_s:
            print("Time budget reached; stopping (resume next session)."); break
        row = claim_next(con)
        if row is None:
            print("No pending maps."); break
        rid, pid, mid, iso, seed, primaries, _ = row
        od = out_root / pid / mid; od.mkdir(parents=True, exist_ok=True)
        hu, _ = maps.phantom(pid, n, vox_mm)
        act = maps.activity(pid, mid, n)
        write_mhd(od / "phantom.mhd", hu, [vox_mm] * 3)
        write_mhd(od / "activity.mhd", act, [vox_mm] * 3)
        try:
            res = run_map(out=str(od), primaries=primaries, threads=threads, seed=seed,
                          n=n, vox_mm=vox_mm, hu_path=str(od / "phantom.mhd"),
                          act_path=str(od / "activity.mhd"))
            set_status(con, rid, "done", res.get("runtime_s"))
            (od / "run.json").write_text(json.dumps(res, indent=2))
            done += 1
            print(f"[{pid}/{mid}] done {res.get('runtime_s', 0):.0f}s (elapsed {time.time()-t0:.0f}s)")
        except Exception as e:
            set_status(con, rid, "failed"); (od / "error.txt").write_text(str(e))
            print(f"[{pid}/{mid}] FAILED: {e}")
    print(f"Batch finished: {done} maps this session.")
    return done

def main(argv=None):
    ap = argparse.ArgumentParser(description="rptdose MC batch runner (v0.2.6)")
    ap.add_argument("cmd", choices=["populate", "run", "status"])
    ap.add_argument("--db", default="data/manifests/mc.sqlite")
    ap.add_argument("--phantoms", type=int, default=20); ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--primaries", type=int, default=2_000_000)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--out", default="outputs/batch")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "populate":
        n = populate(a.db, a.phantoms, a.k, a.n, a.primaries, shard=a.shard, num_shards=a.num_shards)
        print(f"populated {n} maps (shard {a.shard}/{a.num_shards}) in {a.db}")
    elif a.cmd == "run":
        run_batch(a.db, a.out, a.threads, a.budget_h, a.n)
    else:
        con = connect(a.db)
        for r in con.execute("SELECT status, COUNT(*) FROM runs GROUP BY status"): print(r)

if __name__ == "__main__":
    main()
'''

def main():
    for rel, content in {
        "src/rptdose/mc/gate_seed.py": GATE,
        "src/rptdose/mc/runner.py": RUNNER,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- Fix: Geant4 rejects seed 0 -> populate uses 1000*p+j+1 and gate_seed clamps random_seed>=1.\n"
             "- run_batch requeues 'failed' maps on start so the seed-0 map retries. Physics warning is benign.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()