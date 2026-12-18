# rptdose v0.4.2 | scripts/eval_anchors.py | file v0.4.2 | SPDX-License-Identifier: MIT
"""Stratified baseline-vs-MC on high-stat anchors, now including multiple-VSV (credible baseline).
Usage: python scripts/eval_anchors.py --anchor_root outputs/anchors_all --kernel-dir kernels/lu177_3mm"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import (ldm_dose, dvk_dose, het_dvk_dose, multivsv_dose,
                               rel_error, mean_bias, dvh_metric)
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor_root", required=True); ap.add_argument("--kernel-dir", required=True)
    ap.add_argument("--out", default="outputs/anchor_eval.json"); a = ap.parse_args()
    kd = pathlib.Path(a.kernel_dir)
    kernels = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kernels["water"], "lung": kernels["lung"], "bone": kernels["bone"]}
    rows = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        m = load_map(a.anchor_root, pid, mid)
        P = m["run"].get("primaries", prim); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        preds = {"ldm": ldm_dose(act, hu, P, vox), "dvk": dvk_dose(act, kernels["water"], P),
                 "het": het_dvk_dose(act, kernels["water"], P, hu),
                 "mvsv": multivsv_dose(act, kv, P, hu)}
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
    for meth in ["ldm", "dvk", "het", "mvsv"]:
        for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
            v = [r["median_rel_err"] for r in rows if r["method"] == meth and r["region"] == reg
                 and r["median_rel_err"] is not None]
            if v: print(f"{meth:4s} {reg:9s}: {np.median(v):.3f}")

if __name__ == "__main__":
    main()
