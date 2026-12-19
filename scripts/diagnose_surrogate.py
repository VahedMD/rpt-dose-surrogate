# rptdose v0.5.2 | scripts/diagnose_surrogate.py | file v0.5.2 | SPDX-License-Identifier: MIT
"""Diagnose a trained surrogate: is the hot-region error a SCALE problem or a SPATIAL problem?
Usage: python scripts/diagnose_surrogate.py --config configs/train/unet3d.yaml --ckpt outputs/.../best.pt"""
import argparse, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
from rptdose.data.superposition import phantom_ids, split_phantoms, load_base_maps, compose
from rptdose.models.unet3d import UNet3D

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    ids = phantom_ids(cfg["data_root"]); split = split_phantoms(ids, cfg["val"], cfg["test"], cfg.get("split_seed", 0))
    maps = load_base_maps(cfg["data_root"], split["val"][0])
    s = compose(maps, cfg["k"], np.random.default_rng(10**6))
    hu = np.clip(s["hu"] / 1000.0, -1, 2); act = s["act_frac"] * s["act_frac"].size
    x = np.stack([hu, act], 0).astype(np.float32)
    t = (s["dose_per_decay"] * cfg["dose_scale"]).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"]); model.eval()
    with torch.no_grad():
        mean, lv = model(torch.from_numpy(x)[None].to(dev))
    p = mean[0, 0].cpu().numpy()
    hot = act >= 0.5 * act.max(); m = hot & (t > 0.05 * t.max())
    corr = float(np.corrcoef(p[m], t[m])[0, 1]) if m.sum() > 2 else float("nan")
    print(f"hot voxels: {int(m.sum())}")
    print(f"pred  mean/std/min/max: {p[m].mean():.3f} {p[m].std():.3f} {p[m].min():.3f} {p[m].max():.3f}")
    print(f"target mean/std/min/max: {t[m].mean():.3f} {t[m].std():.3f} {t[m].min():.3f} {t[m].max():.3f}")
    print(f"corr(pred,target) in hot: {corr:.3f}")
    print(f"median rel-err hot: {np.median(np.abs((p[m]-t[m])/t[m])):.3f}")
    print("INTERPRET: pred_mean~0 & corr~0 -> not learning/scale; pred_mean~target & corr high -> spatial/edge error.")

if __name__ == "__main__":
    main()
