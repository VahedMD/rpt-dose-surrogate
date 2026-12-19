# rptdose v0.5.1 | src/rptdose/models/losses.py | file v0.5.1 | SPDX-License-Identifier: MIT
"""Losses for noise-aware dose surrogate.
beta-NLL (Seitzer 2022) counteracts heteroscedastic variance collapse; dose-weighting stops
near-zero background voxels from dominating; MSE warm-up stabilizes the mean head."""
import torch

def noise_aware_nll(mean, log_var, target, label_rel_unc, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-10, 10))
    var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    return 0.5 * torch.mean((target - mean) ** 2 / var_t + torch.log(var_t))

def mse_dose_weighted(mean, target, eps=1e-8):
    w = target.detach() / (target.detach().amax() + eps) + 0.05
    return torch.mean(w * (mean - target) ** 2)

def beta_nll(mean, log_var, target, label_rel_unc, beta=0.5, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-8, 6))
    var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    nll = 0.5 * ((target - mean) ** 2 / var_t + torch.log(var_t))
    w = var_t.detach() ** beta                       # beta-NLL: undo collapse incentive
    dw = target.detach() / (target.detach().amax() + eps) + 0.05   # emphasize dose
    return torch.mean(w * dw * nll)
