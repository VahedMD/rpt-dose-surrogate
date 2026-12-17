# rptdose v0.4.0 | scripts/qc_dataset.py | file v0.4.0 | SPDX-License-Identifier: MIT
"""QC the consolidated dataset: count maps, dose range, MC noise floor in high-uptake region.
Usage: python scripts/qc_dataset.py --data_root /path/rptdose_dataset_v0.3.0"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="outputs/qc_report.json"); a = ap.parse_args()
    n = 0; med_unc = []; maxd = []; les_unc = []
    for pid, mid, iso, seed, prim in iter_maps(a.data_root):
        m = load_map(a.data_root, pid, mid)
        d, u, act = m["dose"], m["unc"], m["act"]
        hot = act >= 0.5 * act.max()
        n += 1; maxd.append(float(d.max()))
        med_unc.append(float(np.median(u[d > 0])) if (d > 0).any() else None)
        les_unc.append(float(np.median(u[hot])) if hot.any() else None)
    rep = {"n_maps": n,
           "max_dose_Gy": {"min": min(maxd), "max": max(maxd)},
           "median_rel_unc_all": float(np.nanmedian(med_unc)),
           "median_rel_unc_hot": float(np.nanmedian(les_unc))}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
