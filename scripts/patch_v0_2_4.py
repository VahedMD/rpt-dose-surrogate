# scripts/patch_v0_2_4.py | project v0.2.4 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.4"
def hdr(p, fv="0.2.4"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

MIGRATE_FUNC = '''
def migrate_from_single(single_db, single_out, shard_db, shard_out, shard, num_shards):
    """One-time: split a single-DB run into this shard, preserving done status + copying outputs.
    Avoids redoing completed maps when switching from serial (02) to parallel (03)."""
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

'''

NB03 = hdr("notebooks/kaggle/03_wp1_shard.py") + r'''# %% [markdown]
# # WP1 SHARD worker. Copy NUM_SHARDS times; set SHARD=0..NUM_SHARDS-1. CPU, Internet On.
# # To avoid redoing completed maps: attach the PREVIOUS single-DB (02) output as an Input Dataset.
# # To resume a shard later: attach THAT shard's own previous output instead.
# %%
SHARD = 0          # <-- EDIT per notebook: 0,1,2,3
NUM_SHARDS = 4     # <-- same everywhere (<=5 concurrent CPU batch cap)
import sys, subprocess, pathlib
REPO = "/kaggle/working/rpt-dose-surrogate"
if not pathlib.Path(REPO).exists():
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/<YOUR_USER>/rpt-dose-surrogate", REPO], check=False)
sys.path.insert(0, REPO + "/src")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "opengate>=10.1.1,<10.2", "SimpleITK>=2.3", "numpy>=1.26,<3",
                "scipy>=1.11", "pyyaml>=6", "tqdm", "rich"], check=False)
# %%
# Restore attached previous outputs (single-DB run and/or this shard's prior run)
subprocess.run([sys.executable, REPO + "/scripts/restore_outputs.py"], check=False)
# %%
from rptdose.env import print_report; print_report()
from rptdose.mc.runner import populate, run_batch, migrate_from_single
DB  = f"/kaggle/working/outputs/mc_shard{SHARD}.sqlite"
OUT = f"/kaggle/working/outputs/batch_shard{SHARD}"
SINGLE_DB  = "/kaggle/working/outputs/mc.sqlite"
SINGLE_OUT = "/kaggle/working/outputs/batch"
# One-time migration from the serial run (only if shard DB absent and single DB present)
if not pathlib.Path(DB).exists() and pathlib.Path(SINGLE_DB).exists():
    migrate_from_single(SINGLE_DB, SINGLE_OUT, DB, OUT, SHARD, NUM_SHARDS)
if not pathlib.Path(DB).exists():
    n = populate(DB, phantoms=20, k=30, n=64, primaries=2_000_000,
                 shard=SHARD, num_shards=NUM_SHARDS)
    print(f"shard {SHARD}/{NUM_SHARDS}: populated {n} maps")
# %%
run_batch(DB, out_root=OUT, threads=4, budget_h=10.0, n=64)
# %%
subprocess.run([sys.executable, REPO + "/scripts/status.py", DB], check=False)
subprocess.run([sys.executable, REPO + "/scripts/export_env.py"], check=False)
print(f"Shard {SHARD}: Save Version. If unfinished, re-commit with THIS output attached to resume.")
'''

TEST = hdr("tests/test_migrate.py") + r'''from rptdose.manifest import connect, add_run, set_status
from rptdose.mc.runner import migrate_from_single
def test_migrate(tmp_path):
    single = tmp_path / "mc.sqlite"; con = connect(single)
    for p in range(4):
        for j in range(2):
            add_run(con, f"p{p:03d}", f"m{j:03d}", "Lu177", 1000 * p + j, 1000)
    rid = con.execute("SELECT id FROM runs WHERE phantom_id='p000' AND map_id='m000'").fetchone()[0]
    set_status(con, rid, "done", 1.0)
    sout = tmp_path / "batch"; (sout / "p000" / "m000").mkdir(parents=True)
    (sout / "p000" / "m000" / "run.json").write_text("{}")
    sdb = tmp_path / "shard0.sqlite"; sout0 = tmp_path / "batch_shard0"
    migrate_from_single(single, sout, sdb, sout0, shard=0, num_shards=2)  # phantoms 0,2
    c = connect(sdb)
    ph = set(r[0] for r in c.execute("SELECT DISTINCT phantom_id FROM runs"))
    assert ph == {"p000", "p002"}
    st = c.execute("SELECT status FROM runs WHERE phantom_id='p000' AND map_id='m000'").fetchone()[0]
    assert st == "done"
    assert (sout0 / "p000" / "m000" / "run.json").exists()
'''

def main():
    r = ROOT / "src/rptdose/mc/runner.py"
    t = r.read_text()
    marker = "\ndef main(argv=None):"
    if "def migrate_from_single(" not in t:
        if marker not in t:
            raise SystemExit("runner.py: main() marker not found — check version")
        t = t.replace(marker, MIGRATE_FUNC + marker, 1)
        r.write_text(t)
    for rel, content in {
        "notebooks/kaggle/03_wp1_shard.py": NB03,
        "tests/test_migrate.py": TEST,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- Option B waste-free: migrate_from_single() splits the serial run into shards, preserving\n"
             "  done status + copying outputs. Notebook 03 self-migrates when the single-DB output is attached.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()