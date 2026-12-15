# rptdose v0.2.3 | notebooks/kaggle/02_wp1_batch.py | file v0.2.3 | SPDX-License-Identifier: MIT
# %% [markdown]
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
