# rptdose v0.1.0 | scripts/export_env.py | file v0.1.0 | SPDX-License-Identifier: MIT
"""Capture exact platform environment into requirements/locks/<platform>.txt."""
import sys, pathlib, subprocess, datetime
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.env import detect, report
root = pathlib.Path(__file__).resolve().parents[1]
lock = root / "requirements" / "locks"; lock.mkdir(parents=True, exist_ok=True)
plat = detect()
txt = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
hdr = f"# platform={plat} date={datetime.datetime.now().isoformat()} python={sys.version.split()[0]}\n"
(lock / f"{plat}.txt").write_text(hdr + txt)
print(hdr); print(f"wrote {lock / (plat + '.txt')}")
