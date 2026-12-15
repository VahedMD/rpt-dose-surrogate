# rptdose v0.2.3 | scripts/restore_outputs.py | file v0.2.3 | SPDX-License-Identifier: MIT
"""Restore previous outputs (manifest DBs + batch dirs) from an attached Kaggle Input Dataset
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
