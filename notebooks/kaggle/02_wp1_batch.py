# rptdose v0.2.0 | notebooks/kaggle/02_wp1_batch.py | file v0.2.0 | SPDX-License-Identifier: MIT
# %% [markdown]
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
