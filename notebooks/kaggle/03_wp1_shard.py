# rptdose v0.2.5 | notebooks/kaggle/03_wp1_shard.py | file v0.2.5 | SPDX-License-Identifier: MIT
# %% [markdown]
# # WP1 SHARD worker. Copy NUM_SHARDS times; set SHARD=0..NUM_SHARDS-1. CPU, Internet On.
# # Attach the PREVIOUS single-DB (02) output to reuse done maps (migration). To resume a shard,
# # attach THAT shard's own previous output. Code is force-synced to GitHub each run.
# %%
SHARD = 0          # <-- EDIT per notebook: 0,1,2,3
NUM_SHARDS = 4     # <-- same everywhere (<=5 concurrent CPU batch cap)
import sys, subprocess, pathlib
REPO = "/kaggle/working/rpt-dose-surrogate"
URL = "https://github.com/<YOUR_USER>/rpt-dose-surrogate"
if not pathlib.Path(REPO).exists():
    subprocess.run(["git", "clone", "--depth", "1", URL, REPO], check=False)
else:
    subprocess.run(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "main"], check=False)
    subprocess.run(["git", "-C", REPO, "reset", "--hard", "origin/main"], check=False)
sys.path.insert(0, REPO + "/src")
for m in [k for k in list(sys.modules) if k.startswith("rptdose")]:
    del sys.modules[m]                      # purge cached modules -> load synced code
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "opengate>=10.1.1,<10.2", "SimpleITK>=2.3", "numpy>=1.26,<3",
                "scipy>=1.11", "pyyaml>=6", "tqdm", "rich"], check=False)
import rptdose; print("rptdose version:", rptdose.__version__)
# %%
subprocess.run([sys.executable, REPO + "/scripts/restore_outputs.py"], check=False)
# %%
from rptdose.env import print_report; print_report()
from rptdose.mc.runner import populate, run_batch, migrate_from_single
DB  = f"/kaggle/working/outputs/mc_shard{SHARD}.sqlite"
OUT = f"/kaggle/working/outputs/batch_shard{SHARD}"
SINGLE_DB  = "/kaggle/working/outputs/mc.sqlite"
SINGLE_OUT = "/kaggle/working/outputs/batch"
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
