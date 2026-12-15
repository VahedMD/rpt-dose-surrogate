# rptdose v0.2.3 | scripts/status.py | file v0.2.3 | SPDX-License-Identifier: MIT
"""Manifest status CLI (fixes its own sys.path; safe to call from a subprocess)."""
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
