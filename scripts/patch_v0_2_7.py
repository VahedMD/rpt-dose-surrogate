# scripts/patch_v0_2_7.py | project v0.2.7 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.2.7"
def hdr(p, fv="0.2.7"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

MERGE = hdr("scripts/merge_shards.py") + r'''"""Merge per-shard manifests into a master + index. Run after all shards complete.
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
'''

TEST = hdr("tests/test_shard.py") + r'''from rptdose.manifest import connect, claim_next, requeue_running, set_status
from rptdose.mc.runner import populate
def test_shard_and_claim(tmp_path):
    db = tmp_path / "s.sqlite"
    n0 = populate(db, phantoms=4, k=2, shard=0, num_shards=2)   # phantoms 0,2
    n1 = populate(db, phantoms=4, k=2, shard=1, num_shards=2)   # phantoms 1,3
    assert n0 == 4 and n1 == 4
    con = connect(db)
    assert claim_next(con) is not None
    assert claim_next(con) is not None
    assert requeue_running(con) == 2
    r2 = claim_next(con); set_status(con, r2[0], "done", 1.0)
    assert requeue_running(con) == 1
'''

def main():
    for rel, content in {"scripts/merge_shards.py": MERGE, "tests/test_shard.py": TEST}.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- Restore merge_shards.py + test_shard.py (originally in skipped v0.2.2). Merge dedups by\n"
             "  (phantom,map), writes index.json, warns if any maps are not 'done'.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()