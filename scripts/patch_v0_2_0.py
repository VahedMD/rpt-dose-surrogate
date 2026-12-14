# scripts/patch_v0_2_0.py | project v0.2.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.0"
def hdr(p, fv="0.2.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

GATE = hdr("src/rptdose/mc/gate_seed.py") + r'''"""GATE10 Lu-177 voxel dosimetry. v0.2.0: accept precomputed HU/activity maps (--hu/--act)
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
'''

MAPS = hdr("src/rptdose/mc/maps.py") + r'''"""Phantom variants + activity basis for the superposition data engine (WP1).
Deterministic per (phantom_id, map_id). Lu-177 base maps; multi-isotope added later."""
import hashlib
import numpy as np
from .phantom import generate

def _seed(*parts):
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)

def phantom(phantom_id, n=64, vox_mm=3.0):
    return generate(n=n, vox_mm=vox_mm, seed=_seed("phantom", phantom_id))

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
    hu, _, _, meta = phantom(phantom_id, n, vox_mm)
    maps = []
    for j in range(k):
        kind = "uniform" if j == 0 else "blob"
        maps.append({"map_id": f"m{j:03d}", "kind": kind,
                     "act": activity(phantom_id, f"m{j:03d}", n, kind)})
    return hu, maps, meta
'''

RUNNER = hdr("src/rptdose/mc/runner.py") + r'''"""Manifest-driven, session-resumable MC batch runner (WP1).
Fresh interpreter per map (GATE one-engine-per-process). Checkpoints after each map;
stops before the session time budget. Resume by re-running with the same manifest."""
import argparse, time, pathlib, json
from ..manifest import connect, add_run, next_pending, set_status
from ..mc import maps
from ..mc.gate_seed import run as run_map
from ..data.io import write_mhd

def populate(db, phantoms, k=30, n=64, primaries=2_000_000, isotope="Lu177"):
    con = connect(db)
    for p in range(phantoms):
        pid = f"p{p:03d}"
        for j in range(k):
            add_run(con, pid, f"m{j:03d}", isotope, seed=1000 * p + j,
                    primaries=primaries, notes=f"n={n}")
    return con

def run_batch(db, out_root="outputs/batch", threads=4, budget_h=10.0, n=64, vox_mm=3.0):
    out_root = pathlib.Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    con = connect(db); t0 = time.time(); budget_s = budget_h * 3600
    done = 0
    while True:
        if time.time() - t0 > budget_s:
            print("Time budget reached; stopping (resume next session)."); break
        rows = next_pending(con, 1)
        if not rows:
            print("No pending maps."); break
        rid, pid, mid, iso, seed, primaries, _ = rows[0]
        od = out_root / pid / mid; od.mkdir(parents=True, exist_ok=True)
        hu, _, _ = maps.phantom(pid, n, vox_mm)
        act = maps.activity(pid, mid, n)
        write_mhd(od / "phantom.mhd", hu, [vox_mm] * 3)
        write_mhd(od / "activity.mhd", act, [vox_mm] * 3)
        set_status(con, rid, "running")
        try:
            res = run_map(out=str(od), primaries=primaries, threads=threads, seed=seed,
                          n=n, vox_mm=vox_mm, hu_path=str(od / "phantom.mhd"),
                          act_path=str(od / "activity.mhd"))
            set_status(con, rid, "done", res.get("runtime_s"))
            (od / "run.json").write_text(json.dumps(res, indent=2))
            done += 1
            print(f"[{pid}/{mid}] done in {res.get('runtime_s', 0):.0f}s "
                  f"(elapsed {time.time() - t0:.0f}s)")
        except Exception as e:
            set_status(con, rid, "failed")
            (od / "error.txt").write_text(str(e))
            print(f"[{pid}/{mid}] FAILED: {e}")
    print(f"Batch finished: {done} maps this session.")
    return done

def main(argv=None):
    ap = argparse.ArgumentParser(description="rptdose MC batch runner (v0.2.0)")
    ap.add_argument("cmd", choices=["populate", "run", "status"])
    ap.add_argument("--db", default="data/manifests/mc.sqlite")
    ap.add_argument("--phantoms", type=int, default=20)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--primaries", type=int, default=2_000_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--out", default="outputs/batch")
    a = ap.parse_args(argv)
    if a.cmd == "populate":
        populate(a.db, a.phantoms, a.k, a.n, a.primaries)
        print(f"populated {a.phantoms}x{a.k} maps in {a.db}")
    elif a.cmd == "run":
        run_batch(a.db, a.out, a.threads, a.budget_h, a.n)
    else:
        con = connect(a.db)
        for row in con.execute("SELECT status, COUNT(*) FROM runs GROUP BY status"):
            print(row)

if __name__ == "__main__":
    main()
'''

NOTEBOOK = hdr("notebooks/kaggle/02_wp1_batch.py") + r'''# %% [markdown]
# # WP1 batch MC on Kaggle (CPU). Settings: Accelerator=None, Internet=On.
# # Use "Save & Run All" (commit) for a full ~12h run. Outputs + manifest persist in /kaggle/working.
# # Resume across sessions by re-running this notebook with the SAME manifest (attach previous output).
# %%
import sys, subprocess, pathlib
REPO = "/kaggle/working/rpt-dose-surrogate"
if not pathlib.Path(REPO).exists():
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/<YOUR_USER>/rpt-dose-surrogate", REPO], check=False)
sys.path.insert(0, REPO + "/src")
# %%
from rptdose.env import print_report; print_report()
from rptdose.mc.runner import populate, run_batch
DB = "/kaggle/working/outputs/mc.sqlite"
# Populate once (idempotent-ish: skip if already populated). 20 phantoms x 30 maps, 2e6 primaries.
import os
if not pathlib.Path(DB).exists():
    populate(DB, phantoms=20, k=30, n=64, primaries=2_000_000)
# %%
# Run until ~10h budget (leaves margin under the 12h session cap). Fresh interpreter per map.
run_batch(DB, out_root="/kaggle/working/outputs/batch", threads=4, budget_h=10.0, n=64)
# %%
# Status + capture lock. Save Version -> reuse /kaggle/working as a Dataset next session.
import subprocess as sp
sp.run([sys.executable, "-c",
        "from rptdose.manifest import connect; c=connect('" + DB + "');"
        "print(list(c.execute('SELECT status,COUNT(*) FROM runs GROUP BY status')))"], check=False)
sp.run([sys.executable, REPO + "/scripts/export_env.py"], check=False)
print("Save Version now. Next session: attach this output, re-run to resume pending maps.")
'''

TEST = hdr("tests/test_maps.py") + r'''import numpy as np
from rptdose.mc import maps
def test_maps_deterministic():
    hu1, _, _ = maps.phantom("p000", n=32)
    hu2, _, _ = maps.phantom("p000", n=32)
    assert np.array_equal(hu1, hu2)
    a1 = maps.activity("p000", "m001", n=32)
    a2 = maps.activity("p000", "m001", n=32)
    assert np.array_equal(a1, a2)
    assert a1.shape == (32, 32, 32) and a1.min() >= 0
'''

def main():
    for rel, content in {
        "src/rptdose/mc/gate_seed.py": GATE,
        "src/rptdose/mc/maps.py": MAPS,
        "src/rptdose/mc/runner.py": RUNNER,
        "notebooks/kaggle/02_wp1_batch.py": NOTEBOOK,
        "tests/test_maps.py": TEST,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- WP1 batch: maps.py (phantom+activity basis), runner.py (manifest-driven, session-resumable,\n"
             "  fresh-interpreter per map, time-budgeted). gate_seed accepts --hu/--act. Kaggle batch notebook.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()