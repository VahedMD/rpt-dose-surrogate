# rptdose v0.8.0 | scripts/eval_ensemble.py | file v0.8.0 | SPDX-License-Identifier: MIT
"""Ensemble accuracy (mean + members) vs mvsv on anchors, stratified, PLUS diversity diagnostic.
Usage: python scripts/eval_ensemble.py --models d0,d1,d2 --anchor_root <anchors> \
    --kernel-dir kernels/lu177_3mm --phantoms p004,p006,p019 [--ckpt best_val.pt]"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import multivsv_dose, rel_error, mean_bias
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.uq.ensemble import load_ensemble, predict_ensemble, diversity
from rptdose.uq.predict import map_to_input

REG = ["soft", "lung", "bone", "interface", "hot", "low"]
FLOOR = {"soft": .086, "lung": .078, "bone": .083, "interface": .083, "hot": .023, "low": .084}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--kernel-dir", required=True); ap.add_argument("--phantoms", required=True)
    ap.add_argument("--ckpt", default="best.pt"); ap.add_argument("--report", default="outputs/ens_eval.json")
    a = ap.parse_args()
    dirs = [s.strip() for s in a.models.split(",") if s.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfgs = load_ensemble(dirs, a.ckpt, dev); cfg = cfgs[0]; scale = float(cfg["dose_scale"])
    allowed = set(s.strip() for s in a.phantoms.split(","))
    kd = pathlib.Path(a.kernel_dir)
    kv = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kv["water"], "lung": kv["lung"], "bone": kv["bone"]}
    acc = {k: {r: [] for r in REG} for k in ["ens", "mvsv"] + [f"m{i}" for i in range(len(models))]}
    bias = {k: {r: [] for r in REG} for k in acc}
    div = {r: [] for r in REG}; rows = []; used = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        used.append(f"{pid}/{mid}")
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        hu, act, ref = m["hu"], m["act"], m["dose"]
        r = predict_ensemble(models, map_to_input(m), cfg.get("positivity", True), dev)
        preds = {"ens": r["mean"] / scale * P,
                 "mvsv": multivsv_dose(act, kv, P, hu)}
        for i in range(len(models)):
            preds[f"m{i}"] = r["members"][i] / scale * P
        mk = tissue_masks(hu); mk["interface"] = interface_band(hu)
        mk["hot"] = hot_mask(act); mk["low"] = low_uptake(act, ref)
        for rn in REG:
            if not mk[rn].any(): continue
            div[rn].append(diversity(r["members"], mk[rn] & (ref > 0)))
            for k, p in preds.items():
                e = rel_error(p, ref, mk[rn])
                if e.size:
                    acc[k][rn].append(float(np.median(e))); bias[k][rn].append(float(mean_bias(p, ref, mk[rn])))
        rows.append({"phantom": pid, "map": mid})
        print(f"{pid}/{mid} done")
    print(f"anchors used: {len(used)} {used} | members: {len(models)} | ckpt: {a.ckpt}")
    print("=== median rel-err ===")
    for k in acc:
        print(" ".join(f"{k}:{r[:4]} {np.median(acc[k][r]):.4f}" for r in REG if acc[k][r]))
    print("=== ensemble bias ===")
    print(" ".join(f"{r[:4]} {np.mean(bias['ens'][r]):+.4f}" for r in REG if bias["ens"][r]))
    print("=== DIVERSITY (epistemic signal) ===")
    for rn in REG:
        if div[rn]:
            rs = np.median([d["median_rel_std"] for d in div[rn]])
            pd = np.median([d["median_pairwise_reldiff"] for d in div[rn]])
            print(f"{rn:10s} rel_std {rs:.4f}  pairwise_reldiff {pd:.4f}")
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(
        {"used": used, "acc": {k: {r: acc[k][r] for r in REG} for k in acc},
         "bias": {k: {r: bias[k][r] for r in REG} for k in acc},
         "diversity": {r: div[r] for r in REG}}, indent=2))

if __name__ == "__main__":
    main()
