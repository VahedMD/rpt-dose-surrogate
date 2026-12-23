# rptdose v0.8.0 | scripts/eval_coverage.py | file v0.8.0 | SPDX-License-Identifier: MIT
"""Coverage of ensemble+conformal intervals on held-out anchors (voxel PICP/MPIW + region-mean).
Usage: python scripts/eval_coverage.py --cal <cal_dir> --anchor_root <anchors> --phantoms p023,p024,p025"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.uq.ensemble import load_ensemble, predict_ensemble, sigma_ens
from rptdose.uq.predict import map_to_input

REG = ["soft", "lung", "bone", "interface", "hot", "low"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--report", default="outputs/coverage.json")
    a = ap.parse_args()
    cal = json.loads((pathlib.Path(a.cal) / "conformal.json").read_text()); q = cal["q"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, _ = load_ensemble(cal["models"], cal["ckpt"], dev)
    scale = float(cal["dose_scale"]); allowed = set(s.strip() for s in a.phantoms.split(","))
    acc = {r: [] for r in REG}; wid = {r: [] for r in REG}; rmc = {r: [] for r in REG}; rows = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        r = predict_ensemble(models, map_to_input(m), cal["positivity"], dev)
        pred = r["mean"] / scale * P; sig = sigma_ens(r, cal["floor_frac"]) / scale * P
        lo, hi = pred - q * sig, pred + q * sig
        ref = m["dose"]; hu, act = m["hu"], m["act"]
        mk = tissue_masks(hu); mk["interface"] = interface_band(hu)
        mk["hot"] = hot_mask(act); mk["low"] = low_uptake(act, ref)
        for rn in REG:
            mm = mk[rn] & (ref > 0)
            if not mm.any(): continue
            cov = float(((ref[mm] >= lo[mm]) & (ref[mm] <= hi[mm])).mean())
            w = float(np.mean((hi[mm] - lo[mm]) / np.maximum(ref[mm], 1e-30)))
            rm = float(lo[mk[rn]].mean() <= ref[mk[rn]].mean() <= hi[mk[rn]].mean())
            acc[rn].append(cov); wid[rn].append(w); rmc[rn].append(rm)
            rows.append({"phantom": pid, "map": mid, "region": rn, "picp": cov, "mpiw_rel": w,
                         "region_mean_covered": rm})
        print(f"{pid}/{mid} done")
    print(f"target PICP {1-cal['alpha']:.2f} | q={q:.3f}")
    print(f"{'region':10s} {'PICP':>7s} {'MPIW_rel':>9s} {'regMeanCov':>11s}")
    for rn in REG:
        if acc[rn]:
            print(f"{rn:10s} {np.mean(acc[rn]):7.3f} {np.mean(wid[rn]):9.3f} {np.mean(rmc[rn]):11.3f}")
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps({"q": q, "rows": rows}, indent=2))

if __name__ == "__main__":
    main()
