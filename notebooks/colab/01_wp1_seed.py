# rptdose v0.1.0 | notebooks/colab/01_wp1_seed.py | file v0.1.0 | SPDX-License-Identifier: MIT
# %% [markdown]
# # WP1 seed on Colab (CPU runtime; threads=2). Runtime -> Change runtime type -> CPU.
# %%
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "opengate>=10.1.1,<10.2", "SimpleITK>=2.3", "numpy>=1.26,<3",
                "scipy>=1.11", "pyyaml>=6", "tqdm", "rich"], check=False)
REPO = "/content/rpt-dose-surrogate"
subprocess.run(["git", "clone", "--depth", "1",
                "https://github.com/<YOUR_USER>/rpt-dose-surrogate", REPO], check=False)
sys.path.insert(0, REPO + "/src")
# %%
from rptdose.env import print_report; print_report()
from rptdose.mc.gate_seed import run
res = run(out="/content/outputs/seed", primaries=200_000, threads=2, seed=12345)
print({k: res[k] for k in ("runtime_s","primaries_per_s","lesion_mean_dose","lesion_median_rel_unc")})
# %%
# Optional: mount Drive to persist outputs across sessions
from google.colab import drive; drive.mount("/content/drive")
import shutil; shutil.copytree("/content/outputs", "/content/drive/MyDrive/rptdose/outputs", dirs_exist_ok=True)
