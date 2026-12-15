# rptdose v0.2.6 | src/rptdose/mc/runner.py | file v0.2.6 | SPDX-License-Identifier: MIT
"""Manifest-driven, session-resumable, shardable MC batch runner (WP1).
v0.2.6: nonzero seeds (1000*p+j+1); requeue 'failed' maps on start so fixed bugs retry."""
import argparse, time, pathlib, json
from ..manifest import connect, add_run, claim_next, requeue_running, set_status
from ..mc import maps
from ..mc.gate_seed import run as run_map
from ..data.io import write_mhd

def populate(db, phantoms, k=30, n=64, primaries=2_000_000, isotope="Lu177",
             shard=0, num_shards=1):
    con = connect(db); added = 0
    for p in range(phantoms):
        if p % num_shards != shard:
            continue
        pid = f"p{p:03d}"
        for j in range(k):
            add_run(con, pid, f"m{j:03d}", isotope, seed=1000 * p + j + 1,   # >=1 (Geant4 rejects 0)
                    primaries=primaries, notes=f"n={n};shard={shard}/{num_shards}")
            added += 1
    return added

def migrate_from_single(single_db, single_out, shard_db, shard_out, shard, num_shards):
    import sqlite3, shutil
    single_out = pathlib.Path(single_out); shard_out = pathlib.Path(shard_out)
    shard_out.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(single_db); dst = connect(shard_db)
    n_rows = 0; n_copied = 0
    for row in src.execute("SELECT phantom_id,map_id,isotope,seed,primaries,status,out_dir,"
                           "runtime_s,created_at,notes FROM runs"):
        pid = row[0]
        try: p = int(pid[1:])
        except Exception: continue
        if p % num_shards != shard: continue
        if dst.execute("SELECT 1 FROM runs WHERE phantom_id=? AND map_id=?", (pid, row[1])).fetchone():
            continue
        dst.execute("INSERT INTO runs(phantom_id,map_id,isotope,seed,primaries,status,out_dir,"
                    "runtime_s,created_at,notes) VALUES(?,?,?,?,?,?,?,?,?,?)", row)
        n_rows += 1
        sdir = single_out / pid / row[1]; ddir = shard_out / pid / row[1]
        if sdir.exists() and not ddir.exists():
            shutil.copytree(sdir, ddir); n_copied += 1
    dst.commit(); src.close()
    print(f"migrated shard {shard}/{num_shards}: {n_rows} rows, {n_copied} output dirs")
    return n_rows

def run_batch(db, out_root="outputs/batch", threads=4, budget_h=10.0, n=64, vox_mm=3.0):
    out_root = pathlib.Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    con = connect(db)
    rq = requeue_running(con)
    if rq: print(f"requeued {rq} stale 'running' maps")
    fq = con.execute("UPDATE runs SET status='pending' WHERE status='failed'").rowcount
    con.commit()
    if fq: print(f"requeued {fq} 'failed' maps (will retry)")
    t0 = time.time(); budget_s = budget_h * 3600; done = 0
    while True:
        if time.time() - t0 > budget_s:
            print("Time budget reached; stopping (resume next session)."); break
        row = claim_next(con)
        if row is None:
            print("No pending maps."); break
        rid, pid, mid, iso, seed, primaries, _ = row
        od = out_root / pid / mid; od.mkdir(parents=True, exist_ok=True)
        hu, _ = maps.phantom(pid, n, vox_mm)
        act = maps.activity(pid, mid, n)
        write_mhd(od / "phantom.mhd", hu, [vox_mm] * 3)
        write_mhd(od / "activity.mhd", act, [vox_mm] * 3)
        try:
            res = run_map(out=str(od), primaries=primaries, threads=threads, seed=seed,
                          n=n, vox_mm=vox_mm, hu_path=str(od / "phantom.mhd"),
                          act_path=str(od / "activity.mhd"))
            set_status(con, rid, "done", res.get("runtime_s"))
            (od / "run.json").write_text(json.dumps(res, indent=2))
            done += 1
            print(f"[{pid}/{mid}] done {res.get('runtime_s', 0):.0f}s (elapsed {time.time()-t0:.0f}s)")
        except Exception as e:
            set_status(con, rid, "failed"); (od / "error.txt").write_text(str(e))
            print(f"[{pid}/{mid}] FAILED: {e}")
    print(f"Batch finished: {done} maps this session.")
    return done

def main(argv=None):
    ap = argparse.ArgumentParser(description="rptdose MC batch runner (v0.2.6)")
    ap.add_argument("cmd", choices=["populate", "run", "status"])
    ap.add_argument("--db", default="data/manifests/mc.sqlite")
    ap.add_argument("--phantoms", type=int, default=20); ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--primaries", type=int, default=2_000_000)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--out", default="outputs/batch")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "populate":
        n = populate(a.db, a.phantoms, a.k, a.n, a.primaries, shard=a.shard, num_shards=a.num_shards)
        print(f"populated {n} maps (shard {a.shard}/{a.num_shards}) in {a.db}")
    elif a.cmd == "run":
        run_batch(a.db, a.out, a.threads, a.budget_h, a.n)
    else:
        con = connect(a.db)
        for r in con.execute("SELECT status, COUNT(*) FROM runs GROUP BY status"): print(r)

if __name__ == "__main__":
    main()
