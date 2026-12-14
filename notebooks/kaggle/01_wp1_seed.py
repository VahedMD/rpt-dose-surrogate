# rptdose v0.1.0 | notebooks/kaggle/01_wp1_seed.py | file v0.1.0 | SPDX-License-Identifier: MIT
# %% [markdown]
# # WP1 seed on Kaggle (CPU). Settings: Accelerator=None, Internet=On.
# # Use "Save & Run All" for a full 12h batch; outputs persist in /kaggle/working.
# %%
# Cell 1 — setup (installs opengate ~2GB Geant4 data on first run; cache afterwards)
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "opengate>=10.1.1,<10.2", "SimpleITK>=2.3", "numpy>=1.26,<3",
                "scipy>=1.11", "pyyaml>=6", "tqdm", "rich"], check=False)
# If your repo is attached as a Kaggle Dataset, point REPO to it; else clone:
REPO = "/kaggle/working/rpt-dose-surrogate"
subprocess.run(["git", "clone", "--depth", "1",
                "https://github.com/<YOUR_USER>/rpt-dose-surrogate", REPO], check=False)
sys.path.insert(0, REPO + "/src")
# %%
# Cell 2 — environment report (record this into requirements/locks/kaggle.txt)
from rptdose.env import print_report
print_report()
# %%
# Cell 3 — run the Lu-177 seed (4 CPU cores on Kaggle)
from rptdose.mc.gate_seed import run
res = run(out="/kaggle/working/outputs/seed", primaries=200_000, threads=4, seed=12345)
print({k: res[k] for k in ("runtime_s","primaries_per_s","lesion_mean_dose","lesion_median_rel_unc")})
# %%
# Cell 4 — capture lock + persist artifacts (Save Version keeps /kaggle/working)
import subprocess, sys
subprocess.run([sys.executable, REPO + "/scripts/export_env.py"], check=False)
print("Artifacts in /kaggle/working/outputs/seed. Save Version -> reuse as Dataset next session.")
