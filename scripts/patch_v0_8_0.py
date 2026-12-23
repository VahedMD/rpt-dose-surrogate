# scripts/patch_v0_8_0.py | project v0.8.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.8.0"
def hdr(p, fv="0.8.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

ENS = hdr("src/rptdose/uq/ensemble.py") + r'''"""Deep-ensemble UQ: mean = member average, epistemic std = std across members.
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
'''

SEL = hdr("scripts/select_checkpoint.py") + r'''"""Select each member's checkpoint using HIGH-STAT VAL ANCHORS (not the noisy composed val).
Writes best_val.pt. Usage: python scripts/select_checkpoint.py --out <member_dir> \
    --anchor_root <val_anchors> --phantoms p002,p013,p016"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn.functional as F
from rptdose.data.dataset import load_map, iter_maps
from rptdose.models.unet3d import UNet3D
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.baselines import rel_error
from rptdose.uq.predict import map_to_input

REG = ["soft", "lung", "bone", "interface", "hot", "low"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--report", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.out); cfg = json.loads((out / "config_resolved.json").read_text())
    allowed = set(s.strip() for s in a.phantoms.split(","))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; scale = float(cfg["dose_scale"])
    data = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid in allowed:
            m = load_map(a.anchor_root, pid, mid)
            hu, act, ref = m["hu"], m["act"], m["dose"]
            mk = tissue_masks(hu); mk["interface"] = interface_band(hu)
            mk["hot"] = hot_mask(act); mk["low"] = low_uptake(act, ref)
            data.append((map_to_input(m), ref, float(m["run"].get("primaries", prim)), mk))
    assert data, "no val anchors for those phantoms"
    cks = sorted(out.glob("ckpt_ep*.pt")) + [out / "best.pt"]
    rows = []
    for ck in cks:
        if not ck.exists(): continue
        model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev)["model"]); model.eval()
        rv = {r: [] for r in REG}
        with torch.no_grad():
            for x, ref, P, mk in data:
                mu, _ = model(torch.from_numpy(x)[None].to(dev))
                if cfg.get("positivity", True): mu = F.softplus(mu)
                p = (mu[0, 0].cpu().numpy() / scale) * P
                for rn in REG:
                    if mk[rn].any():
                        e = rel_error(p, ref, mk[rn])
                        if e.size: rv[rn].append(float(np.median(e)))
        med = {r: (float(np.median(rv[r])) if rv[r] else None) for r in REG}
        vals = [v for v in med.values() if v is not None]
        comp = float(np.mean(vals)) if vals else 1e9
        rows.append({"ckpt": ck.name, "composite": comp, **med})
        print(f"{ck.name:16s} COMP {comp:.4f} | " +
              " ".join(f"{r[:4]} {med[r]:.3f}" if med[r] is not None else f"{r[:4]} -" for r in REG))
    best = min(rows, key=lambda r: r["composite"])
    torch.save({"model": torch.load(out / best["ckpt"], map_location="cpu")["model"], "cfg": cfg},
               out / "best_val.pt")
    (out / "checkpoint_selection.json").write_text(json.dumps(rows, indent=2))
    print("SELECTED:", best["ckpt"], "COMP", round(best["composite"], 4), "-> best_val.pt")

if __name__ == "__main__":
    main()
'''

EVAL = hdr("scripts/eval_ensemble.py") + r'''"""Ensemble accuracy (mean + members) vs mvsv on anchors, stratified, PLUS diversity diagnostic.
Usage: python scripts/eval_ensemble.py --models d0,d1,d2 --anchor_root <anchors> \
    --kernel-dir kernels/lu177_3mm --phantoms p004,p006,p019 [--ckpt best_val.pt]"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import multivsv_dose, rel_error, mean_bias
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.uq.ensemble import load_ensemble, predict_ensemble, diversity
from rptdose.uq.predict import map_to_input

REG = ["soft", "lung", "bone", "interface", "hot", "low"]
FLOOR = {"soft": .086, "lung": .078, "bone": .083, "interface": .083, "hot": .023, "low": .084}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--kernel-dir", required=True); ap.add_argument("--phantoms", required=True)
    ap.add_argument("--ckpt", default="best.pt"); ap.add_argument("--report", default="outputs/ens_eval.json")
    a = ap.parse_args()
    dirs = [s.strip() for s in a.models.split(",") if s.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfgs = load_ensemble(dirs, a.ckpt, dev); cfg = cfgs[0]; scale = float(cfg["dose_scale"])
    allowed = set(s.strip() for s in a.phantoms.split(","))
    kd = pathlib.Path(a.kernel_dir)
    kv = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kv["water"], "lung": kv["lung"], "bone": kv["bone"]}
    acc = {k: {r: [] for r in REG} for k in ["ens", "mvsv"] + [f"m{i}" for i in range(len(models))]}
    bias = {k: {r: [] for r in REG} for k in acc}
    div = {r: [] for r in REG}; rows = []; used = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        used.append(f"{pid}/{mid}")
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        hu, act, ref = m["hu"], m["act"], m["dose"]
        r = predict_ensemble(models, map_to_input(m), cfg.get("positivity", True), dev)
        preds = {"ens": r["mean"] / scale * P,
                 "mvsv": multivsv_dose(act, kv, P, hu)}
        for i in range(len(models)):
            preds[f"m{i}"] = r["members"][i] / scale * P
        mk = tissue_masks(hu); mk["interface"] = interface_band(hu)
        mk["hot"] = hot_mask(act); mk["low"] = low_uptake(act, ref)
        for rn in REG:
            if not mk[rn].any(): continue
            div[rn].append(diversity(r["members"], mk[rn] & (ref > 0)))
            for k, p in preds.items():
                e = rel_error(p, ref, mk[rn])
                if e.size:
                    acc[k][rn].append(float(np.median(e))); bias[k][rn].append(float(mean_bias(p, ref, mk[rn])))
        rows.append({"phantom": pid, "map": mid})
        print(f"{pid}/{mid} done")
    print(f"anchors used: {len(used)} {used} | members: {len(models)} | ckpt: {a.ckpt}")
    print("=== median rel-err ===")
    for k in acc:
        print(" ".join(f"{k}:{r[:4]} {np.median(acc[k][r]):.4f}" for r in REG if acc[k][r]))
    print("=== ensemble bias ===")
    print(" ".join(f"{r[:4]} {np.mean(bias['ens'][r]):+.4f}" for r in REG if bias["ens"][r]))
    print("=== DIVERSITY (epistemic signal) ===")
    for rn in REG:
        if div[rn]:
            rs = np.median([d["median_rel_std"] for d in div[rn]])
            pd = np.median([d["median_pairwise_reldiff"] for d in div[rn]])
            print(f"{rn:10s} rel_std {rs:.4f}  pairwise_reldiff {pd:.4f}")
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(
        {"used": used, "acc": {k: {r: acc[k][r] for r in REG} for k in acc},
         "bias": {k: {r: bias[k][r] for r in REG} for k in acc},
         "diversity": {r: div[r] for r in REG}}, indent=2))

if __name__ == "__main__":
    main()
'''

CAL = hdr("scripts/calibrate_conformal.py") + r'''"""Split-conformal on VAL anchors using ENSEMBLE epistemic sigma.
Usage: python scripts/calibrate_conformal.py --models d0,d1,d2 --anchor_root <val_anchors> \
    --phantoms p002,p013,p016 --save <cal_dir> [--ckpt best_val.pt] [--alpha 0.05]"""
import argparse, json, pathlib, sys, hashlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.uq.ensemble import load_ensemble, predict_ensemble, sigma_ens
from rptdose.uq.predict import map_to_input

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--save", required=True)
    ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--floor-frac", type=float, default=0.01)
    ap.add_argument("--ckpt", default="best.pt"); a = ap.parse_args()
    dirs = [s.strip() for s in a.models.split(",") if s.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfgs = load_ensemble(dirs, a.ckpt, dev); cfg = cfgs[0]; scale = float(cfg["dose_scale"])
    allowed = set(s.strip() for s in a.phantoms.split(",")); scores = []; used = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        r = predict_ensemble(models, map_to_input(m), cfg.get("positivity", True), dev)
        pred = r["mean"] / scale * P; sig = sigma_ens(r, a.floor_frac) / scale * P
        ref = m["dose"]; ok = ref > 0
        scores.append((np.abs(pred[ok] - ref[ok]) / (sig[ok] + 1e-30)).astype(np.float32))
        used.append(f"{pid}/{mid}"); print(f"calib {pid}/{mid}: {int(ok.sum())} voxels")
    assert scores, "no calibration anchors"
    s = np.concatenate(scores); n = s.size
    level = min(np.ceil((n + 1) * (1 - a.alpha)) / n, 1.0)
    q = float(np.quantile(s, level, method="higher"))
    save = pathlib.Path(a.save); save.mkdir(parents=True, exist_ok=True)
    cal = {"q": q, "alpha": a.alpha, "n_scores": int(n), "level": float(level),
           "floor_frac": a.floor_frac, "ckpt": a.ckpt, "models": dirs, "maps": used,
           "model_sha256": [hashlib.sha256((pathlib.Path(d) / a.ckpt).read_bytes()).hexdigest() for d in dirs],
           "dose_scale": scale, "base": cfg["base"], "dropout": cfg["dropout"],
           "positivity": cfg.get("positivity", True),
           "note": "voxel-level marginal conformal; within-map correlation -> approximate guarantee"}
    (save / "conformal.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps(cal, indent=2))

if __name__ == "__main__":
    main()
'''

COV = hdr("scripts/eval_coverage.py") + r'''"""Coverage of ensemble+conformal intervals on held-out anchors (voxel PICP/MPIW + region-mean).
Usage: python scripts/eval_coverage.py --cal <cal_dir> --anchor_root <anchors> --phantoms p023,p024,p025"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
from rptdose.data.dataset import load_map, iter_maps
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.uq.ensemble import load_ensemble, predict_ensemble, sigma_ens
from rptdose.uq.predict import map_to_input

REG = ["soft", "lung", "bone", "interface", "hot", "low"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--phantoms", required=True); ap.add_argument("--report", default="outputs/coverage.json")
    a = ap.parse_args()
    cal = json.loads((pathlib.Path(a.cal) / "conformal.json").read_text()); q = cal["q"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, _ = load_ensemble(cal["models"], cal["ckpt"], dev)
    scale = float(cal["dose_scale"]); allowed = set(s.strip() for s in a.phantoms.split(","))
    acc = {r: [] for r in REG}; wid = {r: [] for r in REG}; rmc = {r: [] for r in REG}; rows = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: continue
        m = load_map(a.anchor_root, pid, mid); P = float(m["run"].get("primaries", prim))
        r = predict_ensemble(models, map_to_input(m), cal["positivity"], dev)
        pred = r["mean"] / scale * P; sig = sigma_ens(r, cal["floor_frac"]) / scale * P
        lo, hi = pred - q * sig, pred + q * sig
        ref = m["dose"]; hu, act = m["hu"], m["act"]
        mk = tissue_masks(hu); mk["interface"] = interface_band(hu)
        mk["hot"] = hot_mask(act); mk["low"] = low_uptake(act, ref)
        for rn in REG:
            mm = mk[rn] & (ref > 0)
            if not mm.any(): continue
            cov = float(((ref[mm] >= lo[mm]) & (ref[mm] <= hi[mm])).mean())
            w = float(np.mean((hi[mm] - lo[mm]) / np.maximum(ref[mm], 1e-30)))
            rm = float(lo[mk[rn]].mean() <= ref[mk[rn]].mean() <= hi[mk[rn]].mean())
            acc[rn].append(cov); wid[rn].append(w); rmc[rn].append(rm)
            rows.append({"phantom": pid, "map": mid, "region": rn, "picp": cov, "mpiw_rel": w,
                         "region_mean_covered": rm})
        print(f"{pid}/{mid} done")
    print(f"target PICP {1-cal['alpha']:.2f} | q={q:.3f}")
    print(f"{'region':10s} {'PICP':>7s} {'MPIW_rel':>9s} {'regMeanCov':>11s}")
    for rn in REG:
        if acc[rn]:
            print(f"{rn:10s} {np.mean(acc[rn]):7.3f} {np.mean(wid[rn]):9.3f} {np.mean(rmc[rn]):11.3f}")
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps({"q": q, "rows": rows}, indent=2))

if __name__ == "__main__":
    main()
'''

def main():
    for rel, content in {
        "src/rptdose/uq/ensemble.py": ENS,
        "scripts/select_checkpoint.py": SEL,
        "scripts/eval_ensemble.py": EVAL,
        "scripts/calibrate_conformal.py": CAL,
        "scripts/eval_coverage.py": COV,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    ini = ROOT / "src/rptdose/uq/__init__.py"
    ini.write_text(hdr("src/rptdose/uq/__init__.py") +
                   "from .predict import enable_dropout, map_to_input, predict_uq, sigma_eff\n"
                   "from .ensemble import load_ensemble, predict_ensemble, diversity, sigma_ens\n")
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- 3 ensemble members trained (dropout 0, seeds 0/1/2; COMP 0.1274-0.1277). Val anchors p002/p013/p016 done.\n"
             "- WP4: ensemble load/predict + DIVERSITY diagnostic; checkpoint selection on HIGH-STAT VAL ANCHORS;\n"
             "  ensemble accuracy eval; conformal calibration + coverage now ensemble-based.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt: cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV}")

if __name__ == "__main__":
    main()