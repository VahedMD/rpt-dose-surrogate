# notebooks/kaggle/04_anchors_shard.py | project v0.4.2 | file v0.1.0 | SPDX-License-Identifier: MIT
# %% [markdown]
# # High-stat interface-stress ANCHORS (validation). CPU, Internet On, Save & Run All.
# # No base maps or kernel needed here (phantoms regenerated deterministically).
# # First run: attach nothing. To RESUME: attach THIS shard's previous anchors output.
# %%
SHARD = 0          # <-- EDIT per notebook: 0,1,2,3
NUM_SHARDS = 4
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
    del sys.modules[m]
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "opengate>=10.1.1,<10.2", "SimpleITK>=2.3", "numpy>=1.26,<3",
                "scipy>=1.11", "pyyaml>=6", "tqdm", "rich"], check=False)
import rptdose; print("rptdose version:", rptdose.__version__)
# %%
# Restore previous anchors output if attached (resume). First run: prints "starting fresh".
subprocess.run([sys.executable, REPO + "/scripts/restore_outputs.py"], check=False)
# %%
# Run anchors: 10 phantoms x 1 stress map, 5e7 primaries (~2.9h each), sharded.
subprocess.run([sys.executable, REPO + "/scripts/run_anchors.py",
                "--out", "/kaggle/working/outputs/anchors",
                "--primaries", "50000000",
                "--num-phantoms", "10", "--maps-per-phantom", "1",
                "--shard", str(SHARD), "--num-shards", str(NUM_SHARDS),
                "--threads", "4", "--budget-h", "10"], check=False)
# %%
import sqlite3
db = "/kaggle/working/outputs/anchors/anchors.sqlite"
if pathlib.Path(db).exists():
    con = sqlite3.connect(db)
    print("anchor status:", list(con.execute("SELECT status,COUNT(*) FROM runs GROUP BY status")))
print(f"Shard {SHARD}: Save Version. To resume, attach THIS output and re-run.")