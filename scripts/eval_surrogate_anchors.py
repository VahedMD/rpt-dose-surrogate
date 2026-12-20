# rptdose v0.5.5 | scripts/eval_surrogate_anchors.py | file v0.5.5 | SPDX-License-Identifier: MIT
"""G1 equivalence test: surrogate vs LDM/DVK/het/mvsv on HIGH-STAT anchors, stratified regions.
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
