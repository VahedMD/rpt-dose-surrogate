# scripts/patch_v0_4_2.py | project v0.4.2 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.4.2"
def hdr(p, fv="0.4.2"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

CORE = hdr("src/rptdose/baselines/core.py") + r'''"""WP2 baselines + metrics. Adds multiple-VSV (medium-specific kernels, Lee 2018) as the
credible heterogeneity baseline. Dose in Gy; decays(i)=primaries*a(i)/sum(a)."""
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
    rho = density_from_hu(hu); V = (vox_mm / 10.0) ** 3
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
    return fftconvolve(decays_from_activity(act, primaries), crop_kernel(kernel), mode="same")

def het_dvk_dose(act, kernel, primaries, hu):
    return dvk_dose(act, kernel, primaries) * (1.0 / np.maximum(density_from_hu(hu), 1e-6))

def multivsv_dose(act, kernels, primaries, hu):
    """Credible heterogeneity baseline: density-binned convolution with MEDIUM-SPECIFIC kernels.
    kernels: {'lung':arr,'soft':arr,'bone':arr} (Gy/decay, each MC-simulated in that medium)."""
    from ..eval.masks import tissue_masks
    dec = decays_from_activity(act, primaries)
    dose = np.zeros_like(dec)
    for medium, mask in tissue_masks(hu).items():
        if not mask.any(): continue
        k = kernels.get(medium, kernels["soft"])
        conv = fftconvolve(dec, crop_kernel(k), mode="same")
        dose[mask] = conv[mask]
    return dose

def rel_error(pred, ref, mask=None, eps=1e-12):
    p = np.asarray(pred, float); r = np.asarray(ref, float)
    m = (r > eps) if mask is None else (mask & (r > eps))
    return np.abs((p[m] - r[m]) / r[m])

def mean_bias(pred, ref, mask=None, eps=1e-12):
    p = np.asarray(pred, float); r = np.asarray(ref, float)
    m = (r > eps) if mask is None else (mask & (r > eps))
    return (p[m].mean() - r[m].mean()) / max(r[m].mean(), eps)

def dvh_metric(dose, mask, q):
    return float(np.percentile(np.asarray(dose)[mask], 100 - q))
'''

KERNEL = hdr("scripts/make_kernel.py") + r'''"""Generate a Lu-177 DVK (Gy/decay) in a chosen MEDIUM (water/lung/bone) by reusing gate_seed.
Usage: python scripts/make_kernel.py --medium water --out kernels/lu177_3mm/water --primaries 10000000"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.io import write_mhd, read_mhd
from rptdose.mc.gate_seed import run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medium", choices=["water", "lung", "bone"], default="water")
    ap.add_argument("--out", default="kernels/lu177_3mm/water"); ap.add_argument("--primaries", type=int, default=10_000_000)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--vox", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    fill = {"water": 0.0, "lung": -800.0, "bone": 1200.0}[a.medium]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = a.n // 2
    hu = np.full((a.n, a.n, a.n), fill, dtype=np.float32)
    act = np.zeros((a.n, a.n, a.n), dtype=np.float32); act[c, c, c] = 1.0
    write_mhd(out / "phantom.mhd", hu, [a.vox] * 3); write_mhd(out / "activity.mhd", act, [a.vox] * 3)
    run(out=str(out / "sim"), primaries=a.primaries, threads=a.threads, seed=a.seed,
        n=a.n, vox_mm=a.vox, hu_path=str(out / "phantom.mhd"), act_path=str(out / "activity.mhd"))
    dose, _ = read_mhd(out / "sim" / "output_dose.mhd")
    kernel = dose / a.primaries
    np.save(out / "kernel.npy", kernel)
    (out / "kernel.json").write_text(json.dumps(
        {"isotope": "Lu177", "medium": a.medium, "primaries": a.primaries, "vox_mm": a.vox,
         "units": "Gy_per_decay", "peak": float(kernel.max())}, indent=2))
    print(f"kernel[{a.medium}] saved:", out / "kernel.npy", "peak:", float(kernel.max()))

if __name__ == "__main__":
    main()
'''

EVALA = hdr("scripts/eval_anchors.py") + r'''"""Stratified baseline-vs-MC on high-stat anchors, now including multiple-VSV (credible baseline).
Usage: python scripts/eval_anchors.py --anchor_root outputs/anchors_all --kernel-dir kernels/lu177_3mm"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import (ldm_dose, dvk_dose, het_dvk_dose, multivsv_dose,
                               rel_error, mean_bias, dvh_metric)
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor_root", required=True); ap.add_argument("--kernel-dir", required=True)
    ap.add_argument("--out", default="outputs/anchor_eval.json"); a = ap.parse_args()
    kd = pathlib.Path(a.kernel_dir)
    kernels = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kernels["water"], "lung": kernels["lung"], "bone": kernels["bone"]}
    rows = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        m = load_map(a.anchor_root, pid, mid)
        P = m["run"].get("primaries", prim); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        preds = {"ldm": ldm_dose(act, hu, P, vox), "dvk": dvk_dose(act, kernels["water"], P),
                 "het": het_dvk_dose(act, kernels["water"], P, hu),
                 "mvsv": multivsv_dose(act, kv, P, hu)}
        for name, pred in preds.items():
            for mname, mask in masks.items():
                if not mask.any(): continue
                re = rel_error(pred, ref, mask)
                rows.append({"phantom": pid, "map": mid, "method": name, "region": mname,
                             "median_rel_err": float(np.median(re)) if re.size else None,
                             "mean_bias": float(mean_bias(pred, ref, mask)),
                             "D70_bias": float((dvh_metric(pred, mask, 70) - dvh_metric(ref, mask, 70))
                                                / max(dvh_metric(ref, mask, 70), 1e-12))})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(rows, indent=2))
    print("=== median rel-err by method x region (across anchors) ===")
    for meth in ["ldm", "dvk", "het", "mvsv"]:
        for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
            v = [r["median_rel_err"] for r in rows if r["method"] == meth and r["region"] == reg
                 and r["median_rel_err"] is not None]
            if v: print(f"{meth:4s} {reg:9s}: {np.median(v):.3f}")

if __name__ == "__main__":
    main()
'''

TEST = hdr("tests/test_multivsv.py") + r'''import numpy as np
from rptdose.baselines import multivsv_dose
def test_multivsv_delta():
    act = np.zeros((8, 8, 8)); act[4, 4, 4] = 1.0
    k = np.zeros((8, 8, 8)); k[4, 4, 4] = 1.0
    hu = np.zeros((8, 8, 8))   # all soft
    kv = {"soft": k, "lung": k, "bone": k}
    d = multivsv_dose(act, kv, 100, hu)
    assert abs(d[4, 4, 4] - 100) < 1e-6
'''

def main():
    for rel, content in {
        "src/rptdose/baselines/core.py": CORE,
        "scripts/make_kernel.py": KERNEL,
        "scripts/eval_anchors.py": EVALA,
        "tests/test_multivsv.py": TEST,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    # export multivsv from baselines __init__
    init = ROOT / "src/rptdose/baselines/__init__.py"
    t = init.read_text()
    if "multivsv_dose" not in t:
        t = t.replace("het_dvk_dose, rel_error", "het_dvk_dose, multivsv_dose, rel_error")
        t = t.replace('"het_dvk_dose", "rel_error"', '"het_dvk_dose", "multivsv_dose", "rel_error"')
        init.write_text(t)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- Credible heterogeneity baseline: medium-specific kernels (water/lung/bone) + multiple-VSV\n"
             "  (density-binned convolution, Lee 2018). make_kernel --medium; eval_anchors includes mvsv.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()