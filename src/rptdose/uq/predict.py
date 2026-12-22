# rptdose v0.7.0 | src/rptdose/uq/predict.py | file v0.7.0 | SPDX-License-Identifier: MIT
"""MC-dropout UQ. Correct handling: keep BatchNorm in eval mode, enable ONLY dropout layers.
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

def sigma_eff(res, floor_frac=0.01, use_ale=False):
    """Sigma for conformal scores. Default EPISTEMIC-ONLY: the aleatoric log_var head is
    untrained under mse_balanced, so including it would calibrate against noise.
    Set use_ale=True only after the variance head has been fine-tuned."""
    v = res["epi_std"] ** 2
    if use_ale:
        v = v + res["ale_std"] ** 2
    s = np.sqrt(v)
    return np.maximum(s, floor_frac * np.maximum(res["mean"], 0.0))
