# rptdose v0.3.0 | src/rptdose/data/dataset.py | file v0.3.0 | SPDX-License-Identifier: MIT
"""Path-independent dataset access. Maps resolve as <data_root>/maps/<phantom>/<map>.
data_root can be a local dir, a Kaggle input mount, or a Zenodo download — no absolute paths."""
import json, pathlib
from .io import read_mhd

def map_dir(data_root, phantom_id, map_id):
    return pathlib.Path(data_root) / "maps" / phantom_id / map_id

def load_map(data_root, phantom_id, map_id):
    d = map_dir(data_root, phantom_id, map_id)
    dose, sp = read_mhd(d / "output_dose.mhd")
    unc, _ = read_mhd(d / "output_dose_uncertainty.mhd")
    hu, _ = read_mhd(d / "phantom.mhd")
    act, _ = read_mhd(d / "activity.mhd")
    run = {}
    for name in ("run.json", "seed_result.json"):
        if (d / name).exists():
            run = json.loads((d / name).read_text()); break
    return {"dose": dose, "unc": unc, "hu": hu, "act": act, "spacing": sp, "run": run}

def iter_maps(data_root, db_name="mc_master.sqlite", status="done"):
    import sqlite3
    con = sqlite3.connect(str(pathlib.Path(data_root) / db_name))
    q = "SELECT phantom_id,map_id,isotope,seed,primaries FROM runs"
    if status: q += f" WHERE status='{status}'"
    for row in con.execute(q):
        yield row
