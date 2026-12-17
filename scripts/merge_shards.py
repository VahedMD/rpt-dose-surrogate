# rptdose v0.2.7 | scripts/merge_shards.py | file v0.2.7 | SPDX-License-Identifier: MIT
"""Merge per-shard manifests into a master + index. Run after all shards complete.
Usage: python scripts/merge_shards.py --db <shard0.sqlite> --db <shard1.sqlite> ... --master mc_master.sqlite"""
import argparse, sqlite3, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect

COLS = "phantom_id,map_id,isotope,seed,primaries,status,out_dir,runtime_s,created_at,notes"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", action="append", required=True)
    ap.add_argument("--master", default="data/manifests/mc_master.sqlite")
    a = ap.parse_args()
    m = connect(a.master)
    seen = set(m.execute("SELECT phantom_id,map_id FROM runs").fetchall())
    n = 0
    for db in a.db:
        c = sqlite3.connect(db)
        for row in c.execute(f"SELECT {COLS} FROM runs"):
            key = (row[0], row[1])
            if key in seen:
                continue
            seen.add(key)
            m.execute(f"INSERT INTO runs({COLS}) VALUES(?,?,?,?,?,?,?,?,?,?)", row)
            n += 1
        c.close()
    m.commit()
    counts = dict(m.execute("SELECT status,COUNT(*) FROM runs GROUP BY status").fetchall())
    idx = [{"phantom_id": r[0], "map_id": r[1], "status": r[2], "runtime_s": r[3]}
           for r in m.execute("SELECT phantom_id,map_id,status,runtime_s FROM runs")]
    pathlib.Path(a.master).with_suffix(".index.json").write_text(json.dumps(idx, indent=2))
    total = sum(counts.values())
    print(f"merged {n} new rows -> {a.master}; total={total}; status={counts}")
    if counts.get("done", 0) != total:
        print("WARNING: not all maps are 'done' — resume the incomplete shards before training.")

if __name__ == "__main__":
    main()
