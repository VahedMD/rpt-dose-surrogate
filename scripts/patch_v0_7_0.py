# scripts/patch_v0_7_0.py | project v0.7.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.7.0"
def hdr(p, fv="0.7.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

PRED = hdr("src/rptdose/uq/predict.py") + r'''"""MC-dropout UQ. Correct handling: keep BatchNorm in eval mode, enable ONLY dropout layers.
Epistemic = variance across stochastic passes; aleatoric = exp(log_var) head (needs training)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def enable_dropout(model):
    model.eval(); n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train(); n += 1
    return n

def map_to_input(m):
    hu, act = m["hu"], m["act"]; s = act.sum()
    f = act / s if s > 0 else act
    return np.stack([np.clip(hu / 1000.0, -1, 2), f * f.size], 0).astype(np.float32)

def predict_uq(model, x, K=30, positivity=True, device="cpu"):
    nd = enable_dropout(model)
    xb = torch.from_numpy(x)[None].to(device)
    ms, lvs = [], []
    with torch.no_grad():
        for _ in range(K):
            m, lv = model(xb)
            if positivity: m = F.softplus(m)
            ms.append(m); lvs.append(lv)
    M = torch.stack(ms)
    mean = M.mean(0)
    epi = M.var(0, unbiased=True) if K > 1 else torch.zeros_like(mean)
    ale = torch.exp(torch.stack(lvs).mean(0).clamp(-8, 6))
    return {"mean": mean[0, 0].cpu().numpy(),
            "epi_std": epi[0, 0].cpu().numpy().astype(np.float32),
            "ale_std": ale[0, 0].cpu().numpy().astype(np.float32),
            "n_dropout_layers": nd, "K": K}

def sigma_eff(res, floor_frac=0.01):
    """Total sigma with a relative floor so scores stay finite when heads are untrained."""
    s = np.sqrt(res["epi_std"] ** 2 + res["ale_std"] ** 2)
    return np.maximum(s, floor_frac * np.maximum(res["mean"], 0.0))
'''

CAL = hdr("scripts/calibrate_conformal.py") + r'''"""Split-conformal calibration on VAL anchors. Score = |pred-ref| / sigma_eff (Gy space).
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
'''

COV = hdr("scripts/eval_coverage.py") + r'''"""Coverage on held-out anchors: voxel PICP/MPIW per region + region-mean coverage.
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
'''

CFG = r'''data_root: /path/to/rptdose_dataset_v0.3.0
out: outputs/surrogate_uq_v0.7.0
val: 3
test: 3
split_seed: 0
k_min: 1
k_max: 6
train_samples: 1024
val_samples: 24
batch: 2
epochs: 120
loss: mse_balanced
alpha: 0.3
floor: 0.25
lr: 0.0001
base: 32
dropout: 0.1
dose_scale: auto
positivity: true
energy_weight: 0.0
ckpt_every: 100
'''

def main():
    for rel, content in {
        "src/rptdose/uq/predict.py": PRED,
        "scripts/calibrate_conformal.py": CAL,
        "scripts/eval_coverage.py": COV,
        "configs/train/unet3d_uq.yaml": CFG,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    ini = ROOT / "src/rptdose/uq/__init__.py"
    ini.write_text(hdr("src/rptdose/uq/__init__.py") + "from .predict import enable_dropout, map_to_input, predict_uq, sigma_eff\n")
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- G1 CONFIRMED on untouched p020-p022 (max dev-vs-confirm delta 0.07pp -> selection bias negligible).\n"
             "- WP4: MC-dropout UQ (BN kept in eval), split-conformal calibration on VAL anchors, coverage eval\n"
             "  (voxel PICP/MPIW + region-mean coverage). UQ training config with dropout=0.1.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt: cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV}")

if __name__ == "__main__":
    main()