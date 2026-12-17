# rptdose v0.3.0 | scripts/consolidate_dataset.py | file v0.3.0 | SPDX-License-Identifier: MIT
"""Gather the 600 map folders from the shard batch dirs into ONE portable dataset root.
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
