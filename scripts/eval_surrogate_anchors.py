# rptdose v0.6.0 | scripts/eval_surrogate_anchors.py | file v0.6.0 | SPDX-License-Identifier: MIT
"""G1 equivalence: surrogate vs baselines on held-out high-stat anchors, stratified.
Also prints NOISE-DECONVOLVED real error: sqrt((obs/0.674)^2 - floor^2)."""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn.functional as F
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import ldm_dose, dvk_dose, het_dvk_dose, multivsv_dose, rel_error, mean_bias
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.models.unet3d import UNet3D

FLOOR = {"soft": 0.086, "lung": 0.078, "bone": 0.083, "interface": 0.083, "hot": 0.023, "low": 0.084}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--kernel-dir", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--phantoms", default=""); ap.add_argument("--report", default="outputs/g1_eval.json")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    cfg = json.loads((out / "config_resolved.json").read_text())
    split = json.loads((out / "split.json").read_text())
    if a.phantoms:
        allowed = set(s.strip() for s in a.phantoms.split(",") if s.strip())
        print("confirmatory phantoms (override):", sorted(allowed))
    else:
        allowed = set(split[a.split])
    kd = pathlib.Path(a.kernel_dir)
    kernels = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kernels["water"], "lung": kernels["lung"], "bone": kernels["bone"]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"]); model.eval()
    scale = float(cfg["dose_scale"]); rows = []; used = []; skipped = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: skipped.append(pid); continue
        used.append(f"{pid}/{mid}")
        m = load_map(a.anchor_root, pid, mid)
        P = float(m["run"].get("primaries", prim)); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        s = act.sum(); f = act / s if s > 0 else act
        x = np.stack([np.clip(hu / 1000.0, -1, 2), f * f.size], 0).astype(np.float32)
        with torch.no_grad():
            mean, _ = model(torch.from_numpy(x)[None].to(dev))
            if cfg.get("positivity", True): mean = F.softplus(mean)
        nn = (mean[0, 0].cpu().numpy() / scale) * P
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
    print(f"split={a.split}; anchors used: {len(used)} {used}; skipped phantoms: {sorted(set(skipped))}")
    if not used:
        print("NO anchors in this split; need anchors for:", sorted(allowed)); return
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(rows, indent=2))
    print("=== median rel-err (observed) ===")
    agg = {}
    for meth in ["ldm", "dvk", "het", "mvsv", "nn"]:
        for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
            v = [r["median_rel_err"] for r in rows if r["method"] == meth and r["region"] == reg
                 and r["median_rel_err"] is not None]
            if v:
                agg[(meth, reg)] = float(np.median(v)); print(f"{meth:5s} {reg:9s}: {agg[(meth,reg)]:.4f}")
    print("=== noise-deconvolved REAL error (mvsv vs nn) ===")
    for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
        line = f"{reg:9s} floor {FLOOR[reg]:.3f} |"
        for meth in ["mvsv", "nn"]:
            o = agg.get((meth, reg))
            if o is None: continue
            e = np.sqrt(max((o / 0.674) ** 2 - FLOOR[reg] ** 2, 0.0))
            line += f" {meth} {e:.4f}"
        print(line)

if __name__ == "__main__":
    main()
