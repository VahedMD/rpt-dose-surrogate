# rptdose v0.4.0 | src/rptdose/baselines/core.py | file v0.4.0 | SPDX-License-Identifier: MIT
"""WP2 baselines + metrics (pure Python/NumPy/SciPy; no GATE needed at inference).
Conventions: activity maps are relative; decays(i)=primaries*a(i)/sum(a). Dose in Gy.
LDM: local deposition of charged-particle energy (E_local~0.147 MeV/decay for Lu-177).
DVK: FFT convolution with a water kernel (Gy/decay). het-DVK: first-order target-density scaling.
Density: analytic HU->rho approximation of the Schneider map (documented approximation)."""
import numpy as np
from scipy.signal import fftconvolve

MEV_TO_J = 1.602176634e-13

def density_from_hu(hu):
    hu = np.asarray(hu, float)
    rho = np.where(hu <= 0, 1.0 + hu / 1000.0, 1.0 + 0.8 * hu / 1000.0)
    return np.clip(rho, 0.05, 2.5)

def decays_from_activity(act, primaries):
    a = np.asarray(act, float); s = a.sum()
    return primaries * a / s if s > 0 else np.zeros_like(a)

def ldm_dose(act, hu, primaries, vox_mm, E_local_MeV=0.147):
    dec = decays_from_activity(act, primaries)
    rho = density_from_hu(hu); V = (vox_mm / 10.0) ** 3      # cm3
    mass_kg = rho * V / 1000.0
    return dec * E_local_MeV * MEV_TO_J / np.maximum(mass_kg, 1e-12)

def crop_kernel(kernel, half=15):
    c = np.array(np.unravel_index(np.argmax(kernel), kernel.shape))
    lo = c - half; hi = c + half + 1
    pad = [(max(0, -l), max(0, h - s)) for l, h, s in zip(lo, hi, kernel.shape)]
    kp = np.pad(kernel, pad)
    off = np.array([p[0] for p in pad]); lo = lo + off; hi = hi + off
    return kp[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

def dvk_dose(act, kernel, primaries):
    dec = decays_from_activity(act, primaries)
    return fftconvolve(dec, crop_kernel(kernel), mode="same")

def het_dvk_dose(act, kernel, primaries, hu):
    d = dvk_dose(act, kernel, primaries)
    rho = density_from_hu(hu)
    return d * (1.0 / np.maximum(rho, 1e-6))     # rho_water=1; first-order target-density scaling

def rel_error(pred, ref, mask=None, eps=1e-12):
    p = np.asarray(pred, float); r = np.asarray(ref, float)
    m = (r > eps) if mask is None else (mask & (r > eps))
    return np.abs((p[m] - r[m]) / r[m])

def mean_bias(pred, ref, mask=None, eps=1e-12):
    p = np.asarray(pred, float); r = np.asarray(ref, float)
    m = (r > eps) if mask is None else (mask & (r > eps))
    return (p[m].mean() - r[m].mean()) / max(r[m].mean(), eps)

def dvh_metric(dose, mask, q):
    return float(np.percentile(np.asarray(dose)[mask], 100 - q))   # Dq
