# scripts/patch_v0_2_3.py | project v0.2.3 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.3"
def hdr(p, fv="0.2.3"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

STATUS = hdr("scripts/status.py") + r'''"""Manifest status CLI (fixes its own sys.path; safe to call from a subprocess)."""
import sys, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect
ap = argparse.ArgumentParser(); ap.add_argument("db"); a = ap.parse_args()
con = connect(a.db)
for r in con.execute("SELECT status, COUNT(*) FROM runs GROUP BY status"):
    print(r)
tot = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
done = con.execute("SELECT COUNT(*) FROM runs WHERE status='done'").fetchone()[0]
print(f"progress: {done}/{tot} ({100.0*done/max(tot,1):.1f}%)")
'''

RESTORE = hdr("scripts/restore_outputs.py") + r'''"""Restore previous outputs (manifest DBs + batch dirs) from an attached Kaggle Input Dataset
into /kaggle/working/outputs so populate() sees the existing DB and resumes instead of restarting."""
import pathlib, shutil
INPUT = pathlib.Path("/kaggle/input")
WORK = pathlib.Path("/kaggle/working/outputs")
found = False
if INPUT.exists():
    for ds in sorted(INPUT.iterdir()):
        cands = []
        if (ds / "outputs").exists():
            cands.append(ds / "outputs")
        elif list(ds.glob("mc*.sqlite")) or (ds / "batch").exists() or list(ds.glob("batch_shard*")):
            cands.append(ds)                      # dataset root IS the outputs folder
        for src in cands:
            shutil.copytree(src, WORK, dirs_exist_ok=True)
            found = True
            print(f"restored {src} -> {WORK}")
if not found:
    print("no previous outputs under /kaggle/input; starting fresh")
'''

NB02 = hdr("notebooks/kaggle/02_wp1_batch.py") + r'''# %% [markdown]
# # WP1 serial batch (single DB). CPU, Internet On, "Save & Run All".
# # RESUME: attach the PREVIOUS version's output as an Input Dataset before re-running.
# %%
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
# Restore previous outputs (manifest + maps) from the attached input dataset
subprocess.run([sys.executable, REPO + "/scripts/restore_outputs.py"], check=False)
# %%
from rptdose.env import print_report; print_report()
from rptdose.mc.runner import populate, run_batch
DB = "/kaggle/working/outputs/mc.sqlite"
if not pathlib.Path(DB).exists():
    populate(DB, phantoms=20, k=30, n=64, primaries=2_000_000)
run_batch(DB, out_root="/kaggle/working/outputs/batch", threads=4, budget_h=10.0, n=64)
# %%
subprocess.run([sys.executable, REPO + "/scripts/status.py", DB], check=False)
subprocess.run([sys.executable, REPO + "/scripts/export_env.py"], check=False)
print("Save Version. Next session: attach THIS output as Input, then re-run to restore+resume.")
'''

NB03 = hdr("notebooks/kaggle/03_wp1_shard.py") + r'''# %% [markdown]
# # WP1 SHARD worker. Copy NUM_SHARDS times; set SHARD=0..NUM_SHARDS-1. CPU, Internet On.
# # RESUME: attach the SAME shard's previous output as an Input Dataset before re-running.
# %%
SHARD = 0          # <-- EDIT per notebook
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
subprocess.run([sys.executable, REPO + "/scripts/restore_outputs.py"], check=False)
# %%
from rptdose.env import print_report; print_report()
from rptdose.mc.runner import populate, run_batch
DB  = f"/kaggle/working/outputs/mc_shard{SHARD}.sqlite"
OUT = f"/kaggle/working/outputs/batch_shard{SHARD}"
if not pathlib.Path(DB).exists():
    n = populate(DB, phantoms=20, k=30, n=64, primaries=2_000_000,
                 shard=SHARD, num_shards=NUM_SHARDS)
    print(f"shard {SHARD}/{NUM_SHARDS}: populated {n} maps")
run_batch(DB, out_root=OUT, threads=4, budget_h=10.0, n=64)
# %%
subprocess.run([sys.executable, REPO + "/scripts/status.py", DB], check=False)
subprocess.run([sys.executable, REPO + "/scripts/export_env.py"], check=False)
print(f"Shard {SHARD}: Save Version. Re-commit (with this output attached) to resume. Merge later.")
'''

def main():
    for rel, content in {
        "scripts/status.py": STATUS,
        "scripts/restore_outputs.py": RESTORE,
        "notebooks/kaggle/02_wp1_batch.py": NB02,
        "notebooks/kaggle/03_wp1_shard.py": NB03,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-10\n"
             "- Resume fix: restore_outputs.py copies attached Input Dataset outputs -> /kaggle/working/outputs\n"
             "  so populate() sees the existing DB and resumes. status.py fixes subprocess sys.path.\n"
             "- Notebooks 02/03 updated: restore cell + repo-script status (no inline -c import).\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()