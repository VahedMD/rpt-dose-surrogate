# rptdose v0.6.1 | src/rptdose/models/losses.py | file v0.6.1 | SPDX-License-Identifier: MIT
"""Losses. mse_balanced: TEMPERED inverse-relative-variance (alpha) + raised dose floor so
low-dose interface/lung/bone regions are not starved (v0.6.0 full ivar over-weighted hot ~600x)."""
import torch

def noise_aware_nll(mean, log_var, target, label_rel_unc, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-10, 10)); var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    return 0.5 * torch.mean((target - mean) ** 2 / var_t + torch.log(var_t))

def mse_dose_weighted(mean, target, eps=1e-8, floor=0.05):
    w = target.detach() / (target.detach().amax() + eps) + floor
    return torch.mean(w * (mean - target) ** 2)

def mse_ivar(mean, target, label_rel_unc, eps=1e-3):
    w = 1.0 / (label_rel_unc ** 2 + eps); w = w / (w.mean() + 1e-12)
    dw = target.detach() / (target.detach().amax() + 1e-8) + 0.05
    return torch.mean(w * dw * (mean - target) ** 2)

def mse_balanced(mean, target, label_rel_unc, alpha=0.3, floor=0.25, eps=1e-3):
    """alpha=0 -> plain dose-weighted; alpha=1 -> full ivar. floor protects low-dose regions."""
    wv = (1.0 / (label_rel_unc ** 2 + eps)) ** alpha
    wv = wv / (wv.mean() + 1e-12)
    dw = target.detach() / (target.detach().amax() + 1e-8) + floor
    return torch.mean(wv * dw * (mean - target) ** 2)

def beta_nll(mean, log_var, target, label_rel_unc, beta=0.5, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-8, 6)); var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    nll = 0.5 * ((target - mean) ** 2 / var_t + torch.log(var_t))
    w = var_t.detach() ** beta
    dw = target.detach() / (target.detach().amax() + eps) + 0.05
    return torch.mean(w * dw * nll)

def energy_penalty(mean, target, hu_norm, eps=1e-8):
    from ..baselines.core import density_from_hu
    import numpy as np
    hu = hu_norm.detach().cpu().numpy() * 1000.0
    rho = torch.from_numpy(np.asarray(density_from_hu(hu), dtype=np.float32)).to(mean.device)
    if rho.dim() == 3: rho = rho[None, None]
    ep = (mean * rho).sum(dim=(1, 2, 3, 4)); et = (target * rho).sum(dim=(1, 2, 3, 4))
    return torch.mean(((ep - et) / (et.abs() + eps)) ** 2)
