# scripts/patch_v0_3_0.py | project v0.3.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.3.0"
def hdr(p, fv="0.3.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

DATASET = hdr("src/rptdose/data/dataset.py") + r'''"""Path-independent dataset access. Maps resolve as <data_root>/maps/<phantom>/<map>.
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
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    return {"dose": dose, "unc": unc, "hu": hu, "act": act, "spacing": sp, "run": run}

def iter_maps(data_root, db_name="mc_master.sqlite", status="done"):
    import sqlite3
    con = sqlite3.connect(str(pathlib.Path(data_root) / db_name))
    q = "SELECT phantom_id,map_id,isotope,seed,primaries FROM runs"
    if status: q += f" WHERE status='{status}'"
    for row in con.execute(q):
        yield row
'''

CONSOLIDATE = hdr("scripts/consolidate_dataset.py") + r'''"""Gather the 600 map folders from the shard batch dirs into ONE portable dataset root.
Rewrites manifest out_dir to RELATIVE paths; writes dataset.json descriptor.
Usage:
  python scripts/consolidate_dataset.py --master mc_master.sqlite \
     --src /path/batch_shard0 --src /path/batch_shard1 --src /path/batch_shard2 --src /path/batch_shard3 \
     --out /path/rptdose_dataset_v0.3.0"""
import argparse, shutil, json, pathlib, sys, datetime
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect

def find_src(srcs, pid, mid):
    for s in srcs:
        p = pathlib.Path(s) / pid / mid
        if p.exists(): return p
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); maps = out / "maps"; maps.mkdir(parents=True, exist_ok=True)
    con = connect(a.master)
    rows = con.execute("SELECT id,phantom_id,map_id,status FROM runs").fetchall()
    n = 0; missing = []
    for rid, pid, mid, status in rows:
        if status != "done": continue
        src = find_src(a.src, pid, mid)
        if src is None: missing.append((pid, mid)); continue
        dst = maps / pid / mid
        if not dst.exists(): shutil.copytree(src, dst)
        con.execute("UPDATE runs SET out_dir=? WHERE id=?", (f"maps/{pid}/{mid}", rid))
        n += 1
    con.commit(); con.close()
    master_path = pathlib.Path(a.master)
    if master_path.resolve() != (out / master_path.name).resolve():
        shutil.copy(master_path, out / master_path.name)
    idx = master_path.with_suffix(".index.json")
    if idx.exists(): shutil.copy(idx, out / idx.name)
    desc = {"n_maps": n, "layout": "maps/<phantom_id>/<map_id>",
            "created": datetime.datetime.now().isoformat(), "project_version": "0.3.0",
            "files": ["phantom.mhd", "activity.mhd", "output_dose.mhd",
                      "output_dose_uncertainty.mhd", "run.json"]}
    (out / "dataset.json").write_text(json.dumps(desc, indent=2))
    print(f"consolidated {n} maps -> {out}; missing={len(missing)}")
    if missing: print("MISSING (first 20):", missing[:20])

if __name__ == "__main__":
    main()
'''

TEST = hdr("tests/test_dataset.py") + r'''import json
import numpy as np
from rptdose.data.io import write_mhd
from rptdose.data.dataset import map_dir, load_map
def test_load_map(tmp_path):
    d = map_dir(tmp_path, "p000", "m000"); d.mkdir(parents=True)
    a = np.ones((4, 4, 4), dtype=np.float32)
    for name in ["output_dose.mhd", "output_dose_uncertainty.mhd", "phantom.mhd", "activity.mhd"]:
        write_mhd(d / name, a, [3, 3, 3])
    (d / "run.json").write_text(json.dumps({"runtime_s": 1.0}))
    r = load_map(tmp_path, "p000", "m000")
    assert r["dose"].shape == (4, 4, 4) and r["run"]["runtime_s"] == 1.0
'''

def main():
    for rel, content in {
        "src/rptdose/data/dataset.py": DATASET,
        "scripts/consolidate_dataset.py": CONSOLIDATE,
        "tests/test_dataset.py": TEST,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- Portable dataset: consolidate_dataset.py gathers 600 maps into one root with RELATIVE out_dir;\n"
             "  data/dataset.py resolves maps against a configurable data_root (local/Kaggle/Zenodo).\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()