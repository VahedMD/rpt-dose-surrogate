# rptdose v0.5.5 | scripts/diagnose_surrogate.py | file v0.5.5 | SPDX-License-Identifier: MIT
"""Diagnose a trained surrogate using the RESOLVED config (numeric dose_scale) + positivity.
Usage: python scripts/diagnose_surrogate.py --out outputs/surrogate_mean_v0.5.4 [--ckpt best.pt]"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn.functional as F
from rptdose.data.superposition import load_base_maps, compose
from rptdose.models.unet3d import UNet3D

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="best.pt"); a = ap.parse_args()
    out = pathlib.Path(a.out)
    cfg = json.loads((out / "config_resolved.json").read_text())   # numeric dose_scale
    split = json.loads((out / "split.json").read_text())
    maps = load_base_maps(cfg["data_root"], split["val"][0])
    s = compose(maps, cfg["k"], np.random.default_rng(10**6))
    hu = np.clip(s["hu"] / 1000.0, -1, 2); act = s["act_frac"] * s["act_frac"].size
    x = np.stack([hu, act], 0).astype(np.float32)
    t = (s["dose_per_decay"] * float(cfg["dose_scale"])).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"]); model.eval()
    with torch.no_grad():
        mean, lv = model(torch.from_numpy(x)[None].to(dev))
        if cfg.get("positivity", True): mean = F.softplus(mean)
    p = mean[0, 0].cpu().numpy()
    hot = act >= 0.5 * act.max(); m = hot & (t > 0.05 * t.max())
    corr = float(np.corrcoef(p[m], t[m])[0, 1]) if m.sum() > 2 else float("nan")
    print(f"dose_scale (resolved): {cfg['dose_scale']:.6g}   hot voxels: {int(m.sum())}")
    print(f"pred   mean/std: {p[m].mean():.4g} {p[m].std():.4g}")
    print(f"target mean/std: {t[m].mean():.4g} {t[m].std():.4g}")
    print(f"corr(pred,target): {corr:.4f}")
    print(f"median rel-err hot: {np.median(np.abs((p[m]-t[m])/t[m])):.4f}")
    print(f"label rel-unc hot (composed): {np.median(s['rel_unc'][m]):.4f}  <- compare to rel-err")

if __name__ == "__main__":
    main()
