# rptdose v0.4.1 | src/rptdose/eval/masks.py | file v0.4.1 | SPDX-License-Identifier: MIT
"""Anatomical + interface evaluation masks (the regions where heterogeneity matters)."""
import numpy as np
from scipy.ndimage import binary_dilation

def tissue_masks(hu):
    hu = np.asarray(hu, float)
    return {"lung": hu < -500, "bone": hu > 300, "soft": (hu >= -500) & (hu <= 300)}

def interface_band(hu, width=2, thresh=100.0):
    hu = np.asarray(hu, float)
    g = np.gradient(hu); gm = np.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
    return binary_dilation(gm > thresh, iterations=width)

def hot_mask(act, frac=0.5):
    return np.asarray(act) >= frac * np.max(act)

def low_uptake(act, ref, frac=0.1, eps=1e-12):
    return (np.asarray(act) < frac * np.max(act)) & (np.asarray(ref) > eps)
