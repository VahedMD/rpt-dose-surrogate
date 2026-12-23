# rptdose v0.5.5 | scripts/run_anchors.py | file v0.5.5 | SPDX-License-Identifier: MIT
"""Generate HIGH-STAT interface-stress anchors. v0.5.5: --phantoms targets specific phantom IDs
(e.g. the held-out test phantoms) so evaluation has no train/test leakage.
Usage: python scripts/run_anchors.py --out outputs/anchors_test --phantoms p010,p013,p017 \
         --maps-per-phantom 3 --primaries 50000000 --shard 0 --num-shards 3"""
import argparse, time, pathlib, sys, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect, add_run, claim_next, requeue_running, set_status
from rptdose.mc.stress import stress_activity
from rptdose.mc.gate_seed import run as run_map
from rptdose.data.io import write_mhd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/anchors"); ap.add_argument("--primaries", type=int, default=50_000_000)
    ap.add_argument("--phantoms", default=""); ap.add_argument("--num-phantoms", type=int, default=10)
    ap.add_argument("--maps-per-phantom", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--vox", type=float, default=3.0)
    a = ap.parse_args()
    plist = ([s.strip() for s in a.phantoms.split(",") if s.strip()] if a.phantoms
             else [f"p{i:03d}" for i in range(a.num_phantoms)])
    mine = [p for i, p in enumerate(plist) if i % a.num_shards == a.shard]
    root = pathlib.Path(a.out); root.mkdir(parents=True, exist_ok=True)
    db = root / "anchors.sqlite"
    con = connect(db)
    for pid in mine:
        for j in range(a.maps_per_phantom):
            mid = f"s{j:03d}"
            if con.execute("SELECT 1 FROM runs WHERE phantom_id=? AND map_id=?", (pid, mid)).fetchone():
                continue
            add_run(con, pid, mid, "Lu177", seed=900000 + int(pid[1:]) * 1000 + j + 1,
                    primaries=a.primaries, notes="anchor;stress")
    requeue_running(con); con.execute("UPDATE runs SET status='pending' WHERE status='failed'"); con.commit()
    print(f"shard {a.shard}/{a.num_shards} phantoms {mine}")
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
            set_status(con, rid, "done", res.get("runtime_s"))
            (od / "run.json").write_text(json.dumps(res, indent=2)); done += 1
            print(f"[{pid}/{mid}] anchor done {res.get('runtime_s',0):.0f}s")
        except Exception as e:
            set_status(con, rid, "failed"); (od / "error.txt").write_text(str(e)); print(f"[{pid}/{mid}] FAILED {e}")
    print(f"anchors this session: {done}")

if __name__ == "__main__":
    main()
