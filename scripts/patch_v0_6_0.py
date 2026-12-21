# scripts/patch_v0_6_0.py | project v0.6.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.6.0"
def hdr(p, fv="0.6.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

LOSSES = hdr("src/rptdose/models/losses.py") + r'''"""Losses: dose-weighted MSE, inverse-relative-variance MSE, beta-NLL, energy penalty."""
import torch

def noise_aware_nll(mean, log_var, target, label_rel_unc, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-10, 10)); var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    return 0.5 * torch.mean((target - mean) ** 2 / var_t + torch.log(var_t))

def mse_dose_weighted(mean, target, eps=1e-8):
    w = target.detach() / (target.detach().amax() + eps) + 0.05
    return torch.mean(w * (mean - target) ** 2)

def mse_ivar(mean, target, label_rel_unc, eps=1e-3):
    """Dose-weighted MSE, down-weighting voxels/samples with high RELATIVE label noise.
    Enables mixing k=1 (sharp, noisy) and k=6 (smooth, clean) compositions safely."""
    w = 1.0 / (label_rel_unc ** 2 + eps)
    w = w / (w.mean() + 1e-12)
    dw = target.detach() / (target.detach().amax() + 1e-8) + 0.05
    return torch.mean(w * dw * (mean - target) ** 2)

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
'''

TRAIN = hdr("scripts/train_surrogate.py") + r'''"""WP3 training v0.6.0: VARIABLE composition k in [k_min,k_max] (sharp k=1 .. smooth k=6),
inverse-relative-variance weighting, pre-flight scale guard, positivity, AMP, checkpoint/resume."""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
import torch.nn.functional as F
from rptdose.data.superposition import (phantom_ids, split_phantoms, load_base_maps, compose,
                                       compute_dose_scale)
from rptdose.models.unet3d import UNet3D
from rptdose.models.losses import beta_nll, mse_dose_weighted, mse_ivar, energy_penalty

class DS(torch.utils.data.Dataset):
    def __init__(self, data_root, pids, k_min, k_max, n, dose_scale, seed=0):
        self.maps = {p: load_base_maps(data_root, p) for p in pids}
        self.pids = pids; self.kmin = k_min; self.kmax = k_max
        self.n = n; self.scale = float(dose_scale); self.seed = seed
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed + i)
        pid = self.pids[i % len(self.pids)]
        k = int(rng.integers(self.kmin, self.kmax + 1))
        s = compose(self.maps[pid], k, rng)
        hu = np.clip(s["hu"] / 1000.0, -1, 2)
        act = s["act_frac"] * s["act_frac"].size
        x = np.stack([hu, act], 0).astype(np.float32)
        y = (s["dose_per_decay"] * self.scale).astype(np.float32)[None]
        lu = s["rel_unc"].astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(lu)

def hot_target_mean(ds, n=4):
    vals = []
    for i in range(min(n, len(ds))):
        x, y, _ = ds[i]
        hot = x[1:2] >= 0.5 * x[1:2].max(); m = hot & (y > 0.05 * y.max())
        if m.any(): vals.append(float(y[m].mean()))
    return float(np.mean(vals)) if vals else 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg["train_samples"] = 32; cfg["val_samples"] = 4; cfg["epochs"] = 3
        cfg["out"] = str(cfg["out"]) + "_smoke"; print("SMOKE MODE")
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = (dev == "cuda")
    out = pathlib.Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    ids = phantom_ids(cfg["data_root"]); split = split_phantoms(ids, cfg["val"], cfg["test"], cfg.get("split_seed", 0))
    (out / "split.json").write_text(json.dumps(split, indent=2))
    kmin = cfg.get("k_min", 1); kmax = cfg.get("k_max", cfg.get("k", 6))
    if isinstance(cfg["dose_scale"], str) and cfg["dose_scale"] == "auto":
        cfg["dose_scale"] = compute_dose_scale(cfg["data_root"], split["train"], kmax)
    print("dose_scale (initial):", cfg["dose_scale"], "| k range:", kmin, kmax)

    def build(scale):
        tr = DS(cfg["data_root"], split["train"], kmin, kmax, cfg["train_samples"], scale)
        va = DS(cfg["data_root"], split["val"], kmin, kmax, cfg["val_samples"], scale, seed=10**6)
        return tr, va
    tr, va = build(cfg["dose_scale"]); hm = hot_target_mean(tr)
    print(f"PRE-FLIGHT hot target mean = {hm:.6g}")
    if hm > 0 and not (0.2 <= hm <= 5.0):
        f = 1.0 / hm; cfg["dose_scale"] = float(cfg["dose_scale"]) * f
        print(f"AUTO-CORRECT dose_scale x{f:.4g} -> {cfg['dose_scale']:.6g}")
        tr, va = build(cfg["dose_scale"]); hm = hot_target_mean(tr)
        print(f"PRE-FLIGHT corrected = {hm:.6g}")
    if hm <= 0: raise SystemExit("PRE-FLIGHT FAILED: hot target mean 0.")
    (out / "config_resolved.json").write_text(json.dumps(cfg, indent=2))

    dl = torch.utils.data.DataLoader(tr, batch_size=cfg["batch"], shuffle=True, num_workers=0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False, num_workers=0)
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_kind = cfg.get("loss", "mse_ivar"); beta = cfg.get("beta", 0.5)
    positivity = cfg.get("positivity", True); ew = cfg.get("energy_weight", 0.0)
    e0 = 0; step = 0; best = 1e9; ck = out / "ckpt.pt"
    if a.resume and ck.exists():
        c = torch.load(ck, map_location=dev); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        e0 = c["epoch"] + 1; step = c["step"]; best = c.get("best", 1e9); print("resumed epoch", e0)
    for ep in range(e0, cfg["epochs"]):
        model.train(); t0 = time.time()
        for x, y, lu in dl:
            x, y, lu = x.to(dev), y.to(dev), lu.to(dev)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp):
                mean, lv = model(x)
                if positivity: mean = F.softplus(mean)
                if loss_kind == "mse": loss = mse_dose_weighted(mean, y)
                elif loss_kind == "beta_nll": loss = beta_nll(mean, lv, y, lu, beta)
                else: loss = mse_ivar(mean, y, lu)
                if ew > 0: loss = loss + ew * energy_penalty(mean, y, x[:, 0])
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); step += 1
            if step % cfg["ckpt_every"] == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                            "step": step, "best": best, "cfg": cfg}, ck)
        model.eval(); errs = []; pm = []; tm = []
        with torch.no_grad():
            for x, y, lu in vl:
                mean, _ = model(x.to(dev))
                if positivity: mean = F.softplus(mean)
                p = mean.cpu().numpy(); t = y.numpy()
                hot = x[:, 1:2].numpy() >= 0.5 * x[:, 1:2].numpy().max()
                m = hot & (t > 0.05 * t.max())
                if m.any():
                    errs.append(float(np.median(np.abs((p[m] - t[m]) / t[m]))))
                    pm.append(float(p[m].mean())); tm.append(float(t[m].mean()))
        ve = float(np.median(errs)) if errs else None
        pmm = float(np.mean(pm)) if pm else float("nan"); tmm = float(np.mean(tm)) if tm else float("nan")
        print(f"epoch {ep} loss {loss.item():.6f} val_hot_relerr {ve} pred_mean {pmm:.4g} tgt_mean {tmm:.4g} ({time.time()-t0:.0f}s)")
        if ve is not None and ve < best:
            best = ve; torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "step": step, "best": best, "cfg": cfg}, ck)
    print("done; best val_hot_relerr", best)

if __name__ == "__main__":
    main()
'''

EVAL = hdr("scripts/eval_surrogate_anchors.py") + r'''"""G1 equivalence: surrogate vs baselines on held-out high-stat anchors, stratified.
Also prints NOISE-DECONVOLVED real error: sqrt((obs/0.674)^2 - floor^2)."""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn.functional as F
from rptdose.data.dataset import load_map, iter_maps
from rptdose.baselines import ldm_dose, dvk_dose, het_dvk_dose, multivsv_dose, rel_error, mean_bias
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake
from rptdose.models.unet3d import UNet3D

FLOOR = {"soft": 0.086, "lung": 0.078, "bone": 0.083, "interface": 0.083, "hot": 0.023, "low": 0.084}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--anchor_root", required=True)
    ap.add_argument("--kernel-dir", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="best.pt"); ap.add_argument("--report", default="outputs/g1_eval.json")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    cfg = json.loads((out / "config_resolved.json").read_text())
    split = json.loads((out / "split.json").read_text()); allowed = set(split[a.split])
    kd = pathlib.Path(a.kernel_dir)
    kernels = {m: np.load(kd / m / "kernel.npy") for m in ["water", "lung", "bone"]}
    kv = {"soft": kernels["water"], "lung": kernels["lung"], "bone": kernels["bone"]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(out / a.ckpt, map_location=dev)["model"]); model.eval()
    scale = float(cfg["dose_scale"]); rows = []; used = []; skipped = []
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        if pid not in allowed: skipped.append(pid); continue
        used.append(f"{pid}/{mid}")
        m = load_map(a.anchor_root, pid, mid)
        P = float(m["run"].get("primaries", prim)); vox = m["spacing"][0]
        hu, act, ref = m["hu"], m["act"], m["dose"]
        s = act.sum(); f = act / s if s > 0 else act
        x = np.stack([np.clip(hu / 1000.0, -1, 2), f * f.size], 0).astype(np.float32)
        with torch.no_grad():
            mean, _ = model(torch.from_numpy(x)[None].to(dev))
            if cfg.get("positivity", True): mean = F.softplus(mean)
        nn = (mean[0, 0].cpu().numpy() / scale) * P
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        preds = {"ldm": ldm_dose(act, hu, P, vox), "dvk": dvk_dose(act, kernels["water"], P),
                 "het": het_dvk_dose(act, kernels["water"], P, hu),
                 "mvsv": multivsv_dose(act, kv, P, hu), "nn": nn}
        for name, pred in preds.items():
            for rn, mask in masks.items():
                if not mask.any(): continue
                re = rel_error(pred, ref, mask)
                rows.append({"phantom": pid, "map": mid, "method": name, "region": rn,
                             "median_rel_err": float(np.median(re)) if re.size else None,
                             "mean_bias": float(mean_bias(pred, ref, mask))})
    print(f"split={a.split}; anchors used: {len(used)} {used}; skipped phantoms: {sorted(set(skipped))}")
    if not used:
        print("NO anchors in this split; need anchors for:", sorted(allowed)); return
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(rows, indent=2))
    print("=== median rel-err (observed) ===")
    agg = {}
    for meth in ["ldm", "dvk", "het", "mvsv", "nn"]:
        for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
            v = [r["median_rel_err"] for r in rows if r["method"] == meth and r["region"] == reg
                 and r["median_rel_err"] is not None]
            if v:
                agg[(meth, reg)] = float(np.median(v)); print(f"{meth:5s} {reg:9s}: {agg[(meth,reg)]:.4f}")
    print("=== noise-deconvolved REAL error (mvsv vs nn) ===")
    for reg in ["soft", "lung", "bone", "interface", "hot", "low"]:
        line = f"{reg:9s} floor {FLOOR[reg]:.3f} |"
        for meth in ["mvsv", "nn"]:
            o = agg.get((meth, reg))
            if o is None: continue
            e = np.sqrt(max((o / 0.674) ** 2 - FLOOR[reg] ** 2, 0.0))
            line += f" {meth} {e:.4f}"
        print(line)

if __name__ == "__main__":
    main()
'''

CFG = r'''data_root: /path/to/rptdose_dataset_v0.3.0
out: outputs/surrogate_v0.6.0
val: 3
test: 3
split_seed: 0
k_min: 1
k_max: 6
train_samples: 1024
val_samples: 32
batch: 2
epochs: 120
loss: mse_ivar
lr: 0.0001
base: 32
dropout: 0.0
dose_scale: auto
positivity: true
energy_weight: 0.0
ckpt_every: 100
'''

def main():
    for rel, content in {
        "src/rptdose/models/losses.py": LOSSES,
        "scripts/train_surrogate.py": TRAIN,
        "scripts/eval_surrogate_anchors.py": EVAL,
        "configs/train/unet3d.yaml": CFG,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- G1: nn <= mvsv in soft/lung/bone/interface/low (all below noise floors); HOT deficit\n"
             "  (nn 3.68% vs mvsv 1.52%, floor 2.3%) from peak-sharpness shift (k=6 smooth vs anchor sharp blob).\n"
             "- Fix: variable k in [1,6] + inverse-relative-variance weighted MSE. Eval prints deconvolved real error.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()