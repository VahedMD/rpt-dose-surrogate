# rptdose v0.4.2 | scripts/make_kernel.py | file v0.4.2 | SPDX-License-Identifier: MIT
"""Generate a Lu-177 DVK (Gy/decay) in a chosen MEDIUM (water/lung/bone) by reusing gate_seed.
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
