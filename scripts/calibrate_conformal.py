# rptdose v0.7.0 | scripts/calibrate_conformal.py | file v0.7.0 | SPDX-License-Identifier: MIT
"""Split-conformal calibration on VAL anchors. Score = |pred-ref| / sigma_eff (Gy space).
Usage: python scripts/calibrate_conformal.py --out <model_dir> --anchor_root <val_anchors> \
         --phantoms p002,p013,p016 --alpha 0.05 --K 30"""
import argparse, json, pathlib, sys, hashlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.models.unet3d import UNet3D
from rptdose.uq.predict import map_to_input, predict_uq, sigma_eff

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--K", type=int, default=30); ap.add_argument("--floor-frac", type=float, default=0.01)
    ap.add_argument("--ckpt", default="best.pt"); a = ap.parse_args()
    out = pathlib.Path(a.out); cfg = json.loads((out / "config_resolved.json").read_text())
    allowed = set(s.strip() for s in a.phantoms.split(","))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"])
    scale = float(cfg["dose_scale"]); scores = []; used = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        r = predict_uq(model, map_to_input(m), a.K, cfg.get("positivity", True), dev)
        pred = r["mean"] / scale * P; sig = sigma_eff(r, a.floor_frac) / scale * P
        ref = m["dose"]; ok = ref > 0
        scores.append((np.abs(pred[ok] - ref[ok]) / (sig[ok] + 1e-30)).astype(np.float32))
        used.append(f"{pid}/{mid}")
        print(f"calibrated on {pid}/{mid} ({int(ok.sum())} voxels)")
    assert scores, "no calibration anchors found for those phantoms"
    s = np.concatenate(scores); n = s.size
    level = min(np.ceil((n + 1) * (1 - a.alpha)) / n, 1.0)
    q = float(np.quantile(s, level, method="higher"))
    cal = {"q": q, "alpha": a.alpha, "n_scores": int(n), "level": float(level),
           "K": a.K, "floor_frac": a.floor_frac, "maps": used,
           "model_sha256": hashlib.sha256((out / a.ckpt).read_bytes()).hexdigest(),
           "note": "voxel-level marginal conformal; voxels correlated within map -> approximate guarantee"}
    (out / "conformal.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps(cal, indent=2))

if __name__ == "__main__":
    main()
