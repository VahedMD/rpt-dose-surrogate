# rptdose v0.5.0 | src/rptdose/models/losses.py | file v0.5.0 | SPDX-License-Identifier: MIT
"""Noise-aware heteroscedastic NLL: total variance = model aleatoric + KNOWN MC label variance.
Noisy labels are down-weighted automatically; the model learns its own aleatoric uncertainty."""
import torch

def noise_aware_nll(mean, log_var, target, label_rel_unc, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-10, 10))
    var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    return 0.5 * torch.mean((target - mean) ** 2 / var_t + torch.log(var_t))
