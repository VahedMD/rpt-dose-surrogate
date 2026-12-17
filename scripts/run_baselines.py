# rptdose v0.4.0 | scripts/run_baselines.py | file v0.4.0 | SPDX-License-Identifier: MIT
"""Compute LDM/DVK/het-DVK on the dataset and compare to MC. Pilot with --limit 5 first.
Usage: python scripts/run_baselines.py --data_root <root> --kernel kernels/lu177_3mm/kernel.npy \
         --out outputs/baselines --limit 5"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.data.io import write_mhd
from rptdose.baselines import (ldm_dose, dvk_dose, het_dvk_dose, rel_error, mean_bias, dvh_metric)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True); ap.add_argument("--kernel", required=True)
    ap.add_argument("--out", default="outputs/baselines"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    kernel = np.load(a.kernel); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (pid, mid, iso, seed, prim) in enumerate(iter_maps(a.data_root)):
        if a.limit and i >= a.limit: break
        m = load_map(a.data_root, pid, mid)
        P = m["run"].get("primaries", prim); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        hot = act >= 0.5 * act.max()
        preds = {"ldm": ldm_dose(act, hu, P, vox),
                 "dvk": dvk_dose(act, kernel, P),
                 "het": het_dvk_dose(act, kernel, P, hu)}
        od = out / pid / mid; od.mkdir(parents=True, exist_ok=True)
        for name, pred in preds.items():
            write_mhd(od / f"{name}.mhd", pred, [vox] * 3)
            re = rel_error(pred, ref, hot)
            rows.append({"phantom": pid, "map": mid, "method": name,
                         "median_rel_err_hot": float(np.median(re)) if re.size else None,
                         "mean_bias_hot": float(mean_bias(pred, ref, hot)),
                         "D70_bias": float((dvh_metric(pred, hot, 70) - dvh_metric(ref, hot, 70))
                                            / max(dvh_metric(ref, hot, 70), 1e-12))})
        print(f"[{pid}/{mid}] done")
    (out / "baselines_report.json").write_text(json.dumps(rows, indent=2))
    for meth in ["ldm", "dvk", "het"]:
        v = [r["median_rel_err_hot"] for r in rows if r["method"] == meth and r["median_rel_err_hot"] is not None]
        if v: print(f"{meth}: median rel-err(hot) across maps = {np.median(v):.3f}")

if __name__ == "__main__":
    main()
