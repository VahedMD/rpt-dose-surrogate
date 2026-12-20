# scripts/patch_v0_5_5.py | project v0.5.5 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.5.5"
def hdr(p, fv="0.5.5"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

DIAG = hdr("scripts/diagnose_surrogate.py") + r'''"""Diagnose a trained surrogate using the RESOLVED config (numeric dose_scale) + positivity.
Usage: python scripts/diagnose_surrogate.py --out outputs/surrogate_mean_v0.5.4 [--ckpt best.pt]"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn.functional as F
from rptdose.data.superposition import load_base_maps, compose
from rptdose.models.unet3d import UNet3D

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="best.pt"); a = ap.parse_args()
    out = pathlib.Path(a.out)
    cfg = json.loads((out / "config_resolved.json").read_text())   # numeric dose_scale
    split = json.loads((out / "split.json").read_text())
    maps = load_base_maps(cfg["data_root"], split["val"][0])
    s = compose(maps, cfg["k"], np.random.default_rng(10**6))
    hu = np.clip(s["hu"] / 1000.0, -1, 2); act = s["act_frac"] * s["act_frac"].size
    x = np.stack([hu, act], 0).astype(np.float32)
    t = (s["dose_per_decay"] * float(cfg["dose_scale"])).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"]); model.eval()
    with torch.no_grad():
        mean, lv = model(torch.from_numpy(x)[None].to(dev))
        if cfg.get("positivity", True): mean = F.softplus(mean)
    p = mean[0, 0].cpu().numpy()
    hot = act >= 0.5 * act.max(); m = hot & (t > 0.05 * t.max())
    corr = float(np.corrcoef(p[m], t[m])[0, 1]) if m.sum() > 2 else float("nan")
    print(f"dose_scale (resolved): {cfg['dose_scale']:.6g}   hot voxels: {int(m.sum())}")
    print(f"pred   mean/std: {p[m].mean():.4g} {p[m].std():.4g}")
    print(f"target mean/std: {t[m].mean():.4g} {t[m].std():.4g}")
    print(f"corr(pred,target): {corr:.4f}")
    print(f"median rel-err hot: {np.median(np.abs((p[m]-t[m])/t[m])):.4f}")
    print(f"label rel-unc hot (composed): {np.median(s['rel_unc'][m]):.4f}  <- compare to rel-err")

if __name__ == "__main__":
    main()
'''

EVALNN = hdr("scripts/eval_surrogate_anchors.py") + r'''"""G1 equivalence test: surrogate vs LDM/DVK/het/mvsv on HIGH-STAT anchors, stratified regions.
LEAKAGE GUARD: restricts to phantoms in the training split's TEST (or val) set.
Usage: python scripts/eval_surrogate_anchors.py --out outputs/surrogate_mean_v0.5.4 \
         --anchor_root outputs/anchors_all --kernel-dir kernels/lu177_3mm --split test"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn.functional as F
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import (ldm_dose, dvk_dose, het_dvk_dose, multivsv_dose,
                               rel_error, mean_bias)
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.models.unet3d import UNet3D

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--kernel-dir", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="best.pt"); ap.add_argument("--report", default="outputs/g1_eval.json")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    cfg = json.loads((out / "config_resolved.json").read_text())
    split = json.loads((out / "split.json").read_text())
    allowed = set(split[a.split])
    kd = pathlib.Path(a.kernel_dir)
    kernels = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kernels["water"], "lung": kernels["lung"], "bone": kernels["bone"]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"]); model.eval()
    scale = float(cfg["dose_scale"]); rows = []; used = []; skipped = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed:
            skipped.append(pid); continue
        used.append(f"{pid}/{mid}")
        m = load_map(a.anchor_root, pid, mid)
        P = float(m["run"].get("primaries", prim)); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        s = act.sum(); f = act / s if s > 0 else act
        x = np.stack([np.clip(hu / 1000.0, -1, 2), f * f.size], 0).astype(np.float32)
        with torch.no_grad():
            mean, _ = model(torch.from_numpy(x)[None].to(dev))
            if cfg.get("positivity", True): mean = F.softplus(mean)
        nn = (mean[0, 0].cpu().numpy() / scale) * P        # -> Gy for this anchor's N decays
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        preds = {"ldm": ldm_dose(act, hu, P, vox), "dvk": dvk_dose(act, kernels["water"], P),
                 "het": het_dvk_dose(act, kernels["water"], P, hu),
                 "mvsv": multivsv_dose(act, kv, P, hu), "nn": nn}
        for name, pred in preds.items():
            for rn, mask in masks.items():
                if not mask.any(): continue
                re = rel_error(pred, ref, mask)
                rows.append({"phantom": pid, "map": mid, "method": name, "region": rn,
                             "median_rel_err": float(np.median(re)) if re.size else None,
                             "mean_bias": float(mean_bias(pred, ref, mask))})
    print(f"split={a.split}; anchors used: {len(used)} {used}; skipped (not in split): {len(set(skipped))}")
    if not used:
        print("NO anchors in this split -> generate anchors for these phantoms first:"); print(sorted(allowed))
        return
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(rows, indent=2))
    print("=== median rel-err by method x region (held-out anchors) ===")
    for meth in ["ldm", "dvk", "het", "mvsv", "nn"]:
        for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
            v = [r["median_rel_err"] for r in rows if r["method"] == meth and r["region"] == reg
                 and r["median_rel_err"] is not None]
            if v: print(f"{meth:5s} {reg:9s}: {np.median(v):.4f}")

if __name__ == "__main__":
    main()
'''

ANCH = hdr("scripts/run_anchors.py") + r'''"""Generate HIGH-STAT interface-stress anchors. v0.5.5: --phantoms targets specific phantom IDs
(e.g. the held-out test phantoms) so evaluation has no train/test leakage.
Usage: python scripts/run_anchors.py --out outputs/anchors_test --phantoms p010,p013,p017 \
         --maps-per-phantom 3 --primaries 50000000 --shard 0 --num-shards 3"""
import argparse, time, pathlib, sys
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
            set_status(con, rid, "done", res.get("runtime_s")); done += 1
            print(f"[{pid}/{mid}] anchor done {res.get('runtime_s',0):.0f}s")
        except Exception as e:
            set_status(con, rid, "failed"); (od / "error.txt").write_text(str(e)); print(f"[{pid}/{mid}] FAILED {e}")
    print(f"anchors this session: {done}")

if __name__ == "__main__":
    main()
'''

def main():
    for rel, content in {
        "scripts/diagnose_surrogate.py": DIAG,
        "scripts/eval_surrogate_anchors.py": EVALNN,
        "scripts/run_anchors.py": ANCH,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- WP3 CONVERGED (tgt_mean 1.344, pred 1.34, val_hot_relerr ~5.9% stable = composed-label noise floor).\n"
             "- Fix diagnose: use config_resolved.json (numeric dose_scale) + positivity.\n"
             "- Add eval_surrogate_anchors.py (G1 test, LEAKAGE GUARD by split) and run_anchors --phantoms.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()