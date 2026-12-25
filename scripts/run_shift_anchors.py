# scripts/run_shift_anchors.py | v0.9.0 | SPDX-License-Identifier: MIT
"""Anchors with the stress activity ROLLED by N voxels -> tests whether act_shift causes real error."""
import argparse, time, pathlib, sys, json
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.manifest import connect, add_run, claim_next, requeue_running, set_status
from rptdose.mc.stress import stress_activity
from rptdose.mc.gate_seed import run as run_map
from rptdose.data.io import write_mhd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/anchors_shift"); ap.add_argument("--phantoms", required=True)
ap.add_argument("--roll", type=int, default=3); ap.add_argument("--primaries", type=int, default=50_000_000)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--budget-h", type=float, default=10.0)
ap.add_argument("--n", type=int, default=64); ap.add_argument("--vox", type=float, default=3.0)
a = ap.parse_args()
pl = [s.strip() for s in a.phantoms.split(",") if s.strip()]
mine = [p for i, p in enumerate(pl) if i % a.num_shards == a.shard]
root = pathlib.Path(a.out); root.mkdir(parents=True, exist_ok=True)
con = connect(root / "anchors.sqlite")
for pid in mine:
    mid = "r000"
    if not con.execute("SELECT 1 FROM runs WHERE phantom_id=? AND map_id=?", (pid, mid)).fetchone():
        add_run(con, pid, mid, "Lu177", seed=950000 + int(pid[1:]), primaries=a.primaries,
                notes=f"stress;roll={a.roll}")
requeue_running(con); con.commit()
t0 = time.time()
while time.time() - t0 < a.budget_h * 3600:
    row = claim_next(con)
    if row is None: break
    rid, pid, mid, iso, seed, prim, _ = row
    od = root / "maps" / pid / mid; od.mkdir(parents=True, exist_ok=True)
    act, hu = stress_activity(pid, "s000", a.n, a.vox)
    act = np.roll(act, a.roll, axis=0)                      # the act_shift perturbation
    write_mhd(od / "phantom.mhd", hu, [a.vox] * 3); write_mhd(od / "activity.mhd", act, [a.vox] * 3)
    try:
        res = run_map(out=str(od), primaries=prim, threads=a.threads, seed=seed, n=a.n,
                      vox_mm=a.vox, hu_path=str(od / "phantom.mhd"), act_path=str(od / "activity.mhd"))
        set_status(con, rid, "done", res.get("runtime_s"))
        (od / "run.json").write_text(json.dumps(res, indent=2)); print(pid, mid, "done")
    except Exception as e:
        set_status(con, rid, "failed"); print(pid, mid, "FAILED", e)