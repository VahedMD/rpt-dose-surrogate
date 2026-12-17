# scripts/patch_v0_4_0.py | project v0.4.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.4.0"
def hdr(p, fv="0.4.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

CORE = hdr("src/rptdose/baselines/core.py") + r'''"""WP2 baselines + metrics (pure Python/NumPy/SciPy; no GATE needed at inference).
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
'''

INIT = hdr("src/rptdose/baselines/__init__.py") + r'''from .core import (density_from_hu, decays_from_activity, ldm_dose, crop_kernel,
                   dvk_dose, het_dvk_dose, rel_error, mean_bias, dvh_metric)
__all__ = ["density_from_hu", "decays_from_activity", "ldm_dose", "crop_kernel",
           "dvk_dose", "het_dvk_dose", "rel_error", "mean_bias", "dvh_metric"]
'''

QC = hdr("scripts/qc_dataset.py") + r'''"""QC the consolidated dataset: count maps, dose range, MC noise floor in high-uptake region.
Usage: python scripts/qc_dataset.py --data_root /path/rptdose_dataset_v0.3.0"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="outputs/qc_report.json"); a = ap.parse_args()
    n = 0; med_unc = []; maxd = []; les_unc = []
    for pid, mid, iso, seed, prim in iter_maps(a.data_root):
        m = load_map(a.data_root, pid, mid)
        d, u, act = m["dose"], m["unc"], m["act"]
        hot = act >= 0.5 * act.max()
        n += 1; maxd.append(float(d.max()))
        med_unc.append(float(np.median(u[d > 0])) if (d > 0).any() else None)
        les_unc.append(float(np.median(u[hot])) if hot.any() else None)
    rep = {"n_maps": n,
           "max_dose_Gy": {"min": min(maxd), "max": max(maxd)},
           "median_rel_unc_all": float(np.nanmedian(med_unc)),
           "median_rel_unc_hot": float(np.nanmedian(les_unc))}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
'''

KERNEL = hdr("scripts/make_kernel.py") + r'''"""Generate a Lu-177 water DVK (Gy/decay) at the dataset voxel size by reusing gate_seed
(single-voxel activity in a water box). One-time MC run.
Usage: python scripts/make_kernel.py --out kernels/lu177_3mm --primaries 10000000 --n 64 --vox 3 --threads 4"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.io import write_mhd, read_mhd
from rptdose.mc.gate_seed import run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kernels/lu177_3mm"); ap.add_argument("--primaries", type=int, default=10_000_000)
    ap.add_argument("--n", type=int, default=64); ap.add_argument("--vox", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    c = a.n // 2
    hu = np.zeros((a.n, a.n, a.n), dtype=np.float32)
    act = np.zeros((a.n, a.n, a.n), dtype=np.float32); act[c, c, c] = 1.0
    write_mhd(out / "phantom.mhd", hu, [a.vox] * 3)
    write_mhd(out / "activity.mhd", act, [a.vox] * 3)
    run(out=str(out / "sim"), primaries=a.primaries, threads=a.threads, seed=a.seed,
        n=a.n, vox_mm=a.vox, hu_path=str(out / "phantom.mhd"), act_path=str(out / "activity.mhd"))
    dose, _ = read_mhd(out / "sim" / "output_dose.mhd")
    kernel = dose / a.primaries
    np.save(out / "kernel.npy", kernel)
    (out / "kernel.json").write_text(json.dumps(
        {"isotope": "Lu177", "primaries": a.primaries, "vox_mm": a.vox, "n": a.n,
         "units": "Gy_per_decay", "peak": float(kernel.max())}, indent=2))
    print("kernel saved:", out / "kernel.npy", "peak Gy/decay:", float(kernel.max()))

if __name__ == "__main__":
    main()
'''

RUNBL = hdr("scripts/run_baselines.py") + r'''"""Compute LDM/DVK/het-DVK on the dataset and compare to MC. Pilot with --limit 5 first.
Usage: python scripts/run_baselines.py --data_root <root> --kernel kernels/lu177_3mm/kernel.npy \
         --out outputs/baselines --limit 5"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.data.io import write_mhd
from rptdose.baselines import (ldm_dose, dvk_dose, het_dvk_dose, rel_error, mean_bias, dvh_metric)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True); ap.add_argument("--kernel", required=True)
    ap.add_argument("--out", default="outputs/baselines"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    kernel = np.load(a.kernel); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (pid, mid, iso, seed, prim) in enumerate(iter_maps(a.data_root)):
        if a.limit and i >= a.limit: break
        m = load_map(a.data_root, pid, mid)
        P = m["run"].get("primaries", prim); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        hot = act >= 0.5 * act.max()
        preds = {"ldm": ldm_dose(act, hu, P, vox),
                 "dvk": dvk_dose(act, kernel, P),
                 "het": het_dvk_dose(act, kernel, P, hu)}
        od = out / pid / mid; od.mkdir(parents=True, exist_ok=True)
        for name, pred in preds.items():
            write_mhd(od / f"{name}.mhd", pred, [vox] * 3)
            re = rel_error(pred, ref, hot)
            rows.append({"phantom": pid, "map": mid, "method": name,
                         "median_rel_err_hot": float(np.median(re)) if re.size else None,
                         "mean_bias_hot": float(mean_bias(pred, ref, hot)),
                         "D70_bias": float((dvh_metric(pred, hot, 70) - dvh_metric(ref, hot, 70))
                                            / max(dvh_metric(ref, hot, 70), 1e-12))})
        print(f"[{pid}/{mid}] done")
    (out / "baselines_report.json").write_text(json.dumps(rows, indent=2))
    for meth in ["ldm", "dvk", "het"]:
        v = [r["median_rel_err_hot"] for r in rows if r["method"] == meth and r["median_rel_err_hot"] is not None]
        if v: print(f"{meth}: median rel-err(hot) across maps = {np.median(v):.3f}")

if __name__ == "__main__":
    main()
'''

TEST = hdr("tests/test_baselines.py") + r'''import numpy as np
from rptdose.baselines import ldm_dose, dvk_dose, het_dvk_dose, rel_error, mean_bias
def test_ldm_positive():
    act = np.zeros((8, 8, 8), dtype=np.float32); act[4, 4, 4] = 1.0
    hu = np.zeros((8, 8, 8), dtype=np.float32)
    d = ldm_dose(act, hu, 1000, 3.0)
    assert d.shape == (8, 8, 8) and d[4, 4, 4] > 0
def test_dvk_delta():
    act = np.zeros((8, 8, 8)); act[4, 4, 4] = 1.0
    k = np.zeros((8, 8, 8)); k[4, 4, 4] = 1.0
    d = dvk_dose(act, k, 100)
    assert abs(d[4, 4, 4] - 100) < 1e-6
def test_metrics_zero():
    a = np.ones((4, 4, 4))
    assert rel_error(a, a).max() == 0 and abs(mean_bias(a, a)) < 1e-12
def test_het_lung_gt_water():
    act = np.zeros((8, 8, 8)); act[4, 4, 4] = 1.0
    k = np.zeros((8, 8, 8)); k[4, 4, 4] = 1.0
    hu_w = np.zeros((8, 8, 8)); hu_l = np.full((8, 8, 8), -800.0)
    dw = het_dvk_dose(act, k, 100, hu_w); dl = het_dvk_dose(act, k, 100, hu_l)
    assert dl[4, 4, 4] > dw[4, 4, 4]
'''

def main():
    for rel, content in {
        "src/rptdose/baselines/core.py": CORE,
        "src/rptdose/baselines/__init__.py": INIT,
        "scripts/qc_dataset.py": QC,
        "scripts/make_kernel.py": KERNEL,
        "scripts/run_baselines.py": RUNBL,
        "tests/test_baselines.py": TEST,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- WP2: baselines core (LDM/DVK/het-DVK + metrics), qc_dataset.py, make_kernel.py (reuses gate_seed),\n"
             "  run_baselines.py (pilot --limit), tests. Additive; engine untouched.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()