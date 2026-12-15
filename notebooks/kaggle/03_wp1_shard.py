# rptdose v0.2.3 | notebooks/kaggle/03_wp1_shard.py | file v0.2.3 | SPDX-License-Identifier: MIT
# %% [markdown]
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
