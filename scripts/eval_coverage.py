# rptdose v0.7.0 | scripts/eval_coverage.py | file v0.7.0 | SPDX-License-Identifier: MIT
"""Coverage on held-out anchors: voxel PICP/MPIW per region + region-mean coverage.
Usage: python scripts/eval_coverage.py --out <model_dir> --anchor_root <anchors> --phantoms p020,p021,p022"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.models.unet3d import UNet3D
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.uq.predict import map_to_input, predict_uq, sigma_eff

REG = ["soft", "lung", "bone", "interface", "hot", "low"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--K", type=int, default=30)
    ap.add_argument("--ckpt", default="best.pt"); ap.add_argument("--report", default="outputs/coverage.json")
    a = ap.parse_args()
    out = pathlib.Path(a.out); cfg = json.loads((out / "config_resolved.json").read_text())
    cal = json.loads((out / "conformal.json").read_text()); q = cal["q"]
    allowed = set(s.strip() for s in a.phantoms.split(","))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"])
    scale = float(cfg["dose_scale"]); acc = {r: [] for r in REG}; width = {r: [] for r in REG}
    regmean = {r: [] for r in REG}; rows = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        r = predict_uq(model, map_to_input(m), a.K, cfg.get("positivity", True), dev)
        pred = r["mean"] / scale * P; sig = sigma_eff(r, cal["floor_frac"]) / scale * P
        lo, hi = pred - q * sig, pred + q * sig
        ref = m["dose"]; hu, act = m["hu"], m["act"]
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        for rn in REG:
            mk = masks[rn] & (ref > 0)
            if not mk.any(): continue
            cov = float(((ref[mk] >= lo[mk]) & (ref[mk] <= hi[mk])).mean())
            mw = float(np.mean((hi[mk] - lo[mk]) / np.maximum(ref[mk], 1e-30)))
            acc[rn].append(cov); width[rn].append(mw)
            rm = float(lo[masks[rn]].mean() <= ref[masks[rn]].mean() <= hi[masks[rn]].mean())
            regmean[rn].append(rm)
            rows.append({"phantom": pid, "map": mid, "region": rn, "picp": cov, "mpiw_rel": mw,
                         "region_mean_covered": rm})
        print(f"{pid}/{mid} done (dropout layers={r['n_dropout_layers']})")
    print(f"target PICP = {1-cal['alpha']:.2f}   q={q:.3f}")
    print(f"{'region':10s} {'PICP':>7s} {'MPIW_rel':>9s} {'regMeanCov':>11s}")
    for rn in REG:
        if acc[rn]:
            print(f"{rn:10s} {np.mean(acc[rn]):7.3f} {np.mean(width[rn]):9.3f} {np.mean(regmean[rn]):11.3f}")
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps({"q": q, "rows": rows}, indent=2))

if __name__ == "__main__":
    main()
