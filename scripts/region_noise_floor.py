# rptdose v0.4.3 | scripts/region_noise_floor.py | file v0.4.3 | SPDX-License-Identifier: MIT
"""Per-region MC noise floor from anchor dose_uncertainty. Confirms whether mvsv is noise-limited.
Usage: python scripts/region_noise_floor.py --anchor_root outputs/anchors_all"""
import argparse, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--anchor_root", required=True); a = ap.parse_args()
    agg = {}
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        m = load_map(a.anchor_root, pid, mid)
        u, hu, act, ref = m["unc"], m["hu"], m["act"], m["dose"]
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        for name, mask in masks.items():
            vals = u[mask & (ref > 0)]
            if vals.size:
                agg.setdefault(name, []).append(float(np.median(vals)))
    print("=== MC noise floor (median rel-unc) by region ===")
    for name in ["soft", "lung", "bone", "interface", "hot", "low"]:
        if name in agg:
            print(f"{name:9s}: {np.nanmedian(agg[name]):.3f}")

if __name__ == "__main__":
    main()
