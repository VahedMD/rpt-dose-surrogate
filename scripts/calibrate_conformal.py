# rptdose v0.8.0 | scripts/calibrate_conformal.py | file v0.8.0 | SPDX-License-Identifier: MIT
"""Split-conformal on VAL anchors using ENSEMBLE epistemic sigma.
Usage: python scripts/calibrate_conformal.py --models d0,d1,d2 --anchor_root <val_anchors> \
    --phantoms p002,p013,p016 --save <cal_dir> [--ckpt best_val.pt] [--alpha 0.05]"""
import argparse, json, pathlib, sys, hashlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.uq.ensemble import load_ensemble, predict_ensemble, sigma_ens
from rptdose.uq.predict import map_to_input

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--save", required=True)
    ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--floor-frac", type=float, default=0.01)
    ap.add_argument("--ckpt", default="best.pt"); a = ap.parse_args()
    dirs = [s.strip() for s in a.models.split(",") if s.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfgs = load_ensemble(dirs, a.ckpt, dev); cfg = cfgs[0]; scale = float(cfg["dose_scale"])
    allowed = set(s.strip() for s in a.phantoms.split(",")); scores = []; used = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        r = predict_ensemble(models, map_to_input(m), cfg.get("positivity", True), dev)
        pred = r["mean"] / scale * P; sig = sigma_ens(r, a.floor_frac) / scale * P
        ref = m["dose"]; ok = ref > 0
        scores.append((np.abs(pred[ok] - ref[ok]) / (sig[ok] + 1e-30)).astype(np.float32))
        used.append(f"{pid}/{mid}"); print(f"calib {pid}/{mid}: {int(ok.sum())} voxels")
    assert scores, "no calibration anchors"
    s = np.concatenate(scores); n = s.size
    level = min(np.ceil((n + 1) * (1 - a.alpha)) / n, 1.0)
    q = float(np.quantile(s, level, method="higher"))
    save = pathlib.Path(a.save); save.mkdir(parents=True, exist_ok=True)
    cal = {"q": q, "alpha": a.alpha, "n_scores": int(n), "level": float(level),
           "floor_frac": a.floor_frac, "ckpt": a.ckpt, "models": dirs, "maps": used,
           "model_sha256": [hashlib.sha256((pathlib.Path(d) / a.ckpt).read_bytes()).hexdigest() for d in dirs],
           "dose_scale": scale, "base": cfg["base"], "dropout": cfg["dropout"],
           "positivity": cfg.get("positivity", True),
           "note": "voxel-level marginal conformal; within-map correlation -> approximate guarantee"}
    (save / "conformal.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps(cal, indent=2))

if __name__ == "__main__":
    main()
