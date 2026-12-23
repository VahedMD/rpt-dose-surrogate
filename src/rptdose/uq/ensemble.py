# rptdose v0.8.0 | src/rptdose/uq/ensemble.py | file v0.8.0 | SPDX-License-Identifier: MIT
"""Deep-ensemble UQ: mean = member average, epistemic std = std across members.
Includes a DIVERSITY diagnostic (members trained on identical compositions may collapse)."""
import json, pathlib
import numpy as np
import torch
import torch.nn.functional as F
from ..models.unet3d import UNet3D
from .predict import map_to_input

def load_ensemble(dirs, ckpt="best.pt", device="cpu"):
    models, cfgs = [], []
    for d in dirs:
        d = pathlib.Path(d)
        cfg = json.loads((d / "config_resolved.json").read_text())
        m = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(device)
        m.load_state_dict(torch.load(d / ckpt, map_location=device)["model"]); m.eval()
        models.append(m); cfgs.append(cfg)
    sc = [float(c["dose_scale"]) for c in cfgs]
    assert max(sc) - min(sc) <= 1e-6 * max(sc), f"dose_scale mismatch across members: {sc}"
    return models, cfgs

def predict_ensemble(models, x, positivity=True, device="cpu"):
    xb = torch.from_numpy(x)[None].to(device); outs = []
    with torch.no_grad():
        for m in models:
            mu, _ = m(xb)
            if positivity: mu = F.softplus(mu)
            outs.append(mu[0, 0].cpu().numpy())
    A = np.stack(outs)
    return {"mean": A.mean(0), "epi_std": A.std(0, ddof=1) if len(A) > 1 else np.zeros_like(A[0]),
            "members": A, "n": len(A)}

def diversity(A, mask=None):
    """A: [n,D,H,W]. Returns median relative std and median pairwise relative difference."""
    mu = A.mean(0); rel = A.std(0, ddof=1) / np.maximum(mu, 1e-30)
    pairs = []
    for i in range(A.shape[0]):
        for j in range(i + 1, A.shape[0]):
            d = np.abs(A[i] - A[j]) / np.maximum(0.5 * (A[i] + A[j]), 1e-30)
            pairs.append((d[mask] if mask is not None else d).ravel())
    return {"median_rel_std": float(np.median(rel[mask] if mask is not None else rel)),
            "median_pairwise_reldiff": float(np.median(np.concatenate(pairs))) if pairs else 0.0}

def sigma_ens(res, floor_frac=0.01):
    return np.maximum(res["epi_std"], floor_frac * np.maximum(res["mean"], 0.0))
