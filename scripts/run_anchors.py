# rptdose v0.4.1 | scripts/run_anchors.py | file v0.4.1 | SPDX-License-Identifier: MIT
"""Generate HIGH-STAT interface-stress anchor maps for validation (shardable, resumable).
Default 5e7 primaries -> ~2.8% hot noise (vs 14% at 2e6). Writes a mini-dataset (maps/ + anchors.sqlite).
Usage: python scripts/run_anchors.py --out outputs/anchors --primaries 50000000 \
         --num-phantoms 10 --maps-per-phantom 1 --shard 0 --num-shards 4 --budget-h 10"""
import argparse, time, pathlib, sys, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect, add_run, claim_next, requeue_running, set_status
from rptdose.mc.stress import stress_activity
from rptdose.mc.gate_seed import run as run_map
from rptdose.data.io import write_mhd

def populate(db, num_phantoms, maps_per, primaries, shard, num_shards):
    con = connect(db); added = 0
    for p in range(num_phantoms):
        if p % num_shards != shard: continue
        pid = f"p{p:03d}"
        for j in range(maps_per):
            add_run(con, pid, f"s{j:03d}", "Lu177", seed=900000 + 1000 * p + j + 1,
                    primaries=primaries, notes="anchor;stress")
            added += 1
    return added

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/anchors"); ap.add_argument("--primaries", type=int, default=50_000_000)
    ap.add_argument("--num-phantoms", type=int, default=10); ap.add_argument("--maps-per-phantom", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--vox", type=float, default=3.0)
    a = ap.parse_args()
    root = pathlib.Path(a.out); root.mkdir(parents=True, exist_ok=True)
    db = root / "anchors.sqlite"
    if not db.exists():
        print("populated", populate(db, a.num_phantoms, a.maps_per_phantom, a.primaries, a.shard, a.num_shards))
    con = connect(db); requeue_running(con)
    con.execute("UPDATE runs SET status='pending' WHERE status='failed'"); con.commit()
    t0 = time.time(); done = 0
    while time.time() - t0 < a.budget_h * 3600:
        row = claim_next(con)
        if row is None: print("no pending anchors"); break
        rid, pid, mid, iso, seed, primaries, _ = row
        od = root / "maps" / pid / mid; od.mkdir(parents=True, exist_ok=True)
        act, hu = stress_activity(pid, mid, a.n, a.vox)
        write_mhd(od / "phantom.mhd", hu, [a.vox] * 3); write_mhd(od / "activity.mhd", act, [a.vox] * 3)
        try:
            res = run_map(out=str(od), primaries=primaries, threads=a.threads, seed=seed,
                          n=a.n, vox_mm=a.vox, hu_path=str(od / "phantom.mhd"), act_path=str(od / "activity.mhd"))
            set_status(con, rid, "done", res.get("runtime_s")); done += 1
            print(f"[{pid}/{mid}] anchor done {res.get('runtime_s',0):.0f}s")
        except Exception as e:
            set_status(con, rid, "failed"); (od / "error.txt").write_text(str(e)); print(f"[{pid}/{mid}] FAILED {e}")
    print(f"anchors this session: {done}")

if __name__ == "__main__":
    main()
