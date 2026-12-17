# scripts/patch_v0_4_1.py | project v0.4.1 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.4.1"
def hdr(p, fv="0.4.1"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

MASKS = hdr("src/rptdose/eval/masks.py") + r'''"""Anatomical + interface evaluation masks (the regions where heterogeneity matters)."""
import numpy as np
from scipy.ndimage import binary_dilation

def tissue_masks(hu):
    hu = np.asarray(hu, float)
    return {"lung": hu < -500, "bone": hu > 300, "soft": (hu >= -500) & (hu <= 300)}

def interface_band(hu, width=2, thresh=100.0):
    hu = np.asarray(hu, float)
    g = np.gradient(hu); gm = np.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
    return binary_dilation(gm > thresh, iterations=width)

def hot_mask(act, frac=0.5):
    return np.asarray(act) >= frac * np.max(act)

def low_uptake(act, ref, frac=0.1, eps=1e-12):
    return (np.asarray(act) < frac * np.max(act)) & (np.asarray(ref) > eps)
'''

STRESS = hdr("src/rptdose/mc/stress.py") + r'''"""Interface-adjacent activity: place a hot blob AT a lung/bone boundary so the
interface dose is stressed (this is where DVK fails and our surrogate must win)."""
import hashlib
import numpy as np
from ..mc import maps

def _seed(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:8], 16)

def stress_activity(phantom_id, map_id, n=64, vox_mm=3.0, bg=0.05):
    hu, meta = maps.phantom(phantom_id, n, vox_mm)
    rng = np.random.default_rng(_seed("stress", phantom_id, map_id))
    lz = meta.get("lung_z", [n // 8, 3 * n // 16])
    bz = meta.get("bone_z", [11 * n // 16, 7 * n // 8])
    zb = lz[1] if (_seed(map_id) % 2 == 0) else bz[0]      # lung-top or bone-bottom boundary
    cx = n // 2 + int(rng.integers(-n // 8, n // 8))
    cy = n // 2 + int(rng.integers(-n // 8, n // 8))
    zz, yy, xx = np.mgrid[0:n, 0:n, 0:n]
    s = n * 0.08
    act = bg + 1.2 * np.exp(-((xx - cx)**2 + (yy - cy)**2 + (zz - zb)**2) / (2 * s * s))
    return act.astype(np.float32), hu
'''

ANCHORS = hdr("scripts/run_anchors.py") + r'''"""Generate HIGH-STAT interface-stress anchor maps for validation (shardable, resumable).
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
'''

EVALA = hdr("scripts/eval_anchors.py") + r'''"""Stratified baseline-vs-MC evaluation on high-stat anchors: lung/bone/soft/interface/hot/low.
This is where the DVK interface failure must appear. Usage:
  python scripts/eval_anchors.py --anchor_root outputs/anchors --kernel kernels/lu177_3mm/kernel.npy"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import ldm_dose, dvk_dose, het_dvk_dose, rel_error, mean_bias, dvh_metric
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor_root", required=True); ap.add_argument("--kernel", required=True)
    ap.add_argument("--out", default="outputs/anchor_eval.json"); a = ap.parse_args()
    kernel = np.load(a.kernel); rows = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        m = load_map(a.anchor_root, pid, mid)
        P = m["run"].get("primaries", prim); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        preds = {"ldm": ldm_dose(act, hu, P, vox), "dvk": dvk_dose(act, kernel, P),
                 "het": het_dvk_dose(act, kernel, P, hu)}
        for name, pred in preds.items():
            for mname, mask in masks.items():
                if not mask.any(): continue
                re = rel_error(pred, ref, mask)
                rows.append({"phantom": pid, "map": mid, "method": name, "region": mname,
                             "median_rel_err": float(np.median(re)) if re.size else None,
                             "mean_bias": float(mean_bias(pred, ref, mask)),
                             "D70_bias": float((dvh_metric(pred, mask, 70) - dvh_metric(ref, mask, 70))
                                                / max(dvh_metric(ref, mask, 70), 1e-12))})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(rows, indent=2))
    print("=== median rel-err by method x region (across anchors) ===")
    for meth in ["ldm", "dvk", "het"]:
        for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
            v = [r["median_rel_err"] for r in rows if r["method"] == meth and r["region"] == reg
                 and r["median_rel_err"] is not None]
            if v: print(f"{meth:4s} {reg:9s}: {np.median(v):.3f}")

if __name__ == "__main__":
    main()
'''

TEST = hdr("tests/test_masks_stress.py") + r'''import numpy as np
from rptdose.mc.phantom import generate
from rptdose.eval.masks import tissue_masks, interface_band
from rptdose.mc.stress import stress_activity
def test_masks_and_stress():
    hu, _, _, meta = generate(n=32, seed=1)
    tm = tissue_masks(hu)
    assert tm["lung"].any() and tm["bone"].any()
    assert interface_band(hu).any()
    act, hu2 = stress_activity("p000", "s000", n=32)
    assert act.shape == (32, 32, 32) and act.max() > 1.0
    zb = int(np.unravel_index(np.argmax(act), act.shape)[2])
    lz, bz = meta["lung_z"], meta["bone_z"]
    assert abs(zb - lz[1]) <= 4 or abs(zb - bz[0]) <= 4   # blob near a boundary
'''

def main():
    for rel, content in {
        "src/rptdose/eval/masks.py": MASKS,
        "src/rptdose/mc/stress.py": STRESS,
        "scripts/run_anchors.py": ANCHORS,
        "scripts/eval_anchors.py": EVALA,
        "tests/test_masks_stress.py": TEST,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- Course-correction: pilot was noise-dominated (14% hot) AND hot-mask missed interfaces.\n"
             "  Added interface/anatomical masks, interface-stress activity, high-stat anchor runner (shardable),\n"
             "  stratified anchor evaluation. Base 2e6 maps remain valid for training via superposition.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()