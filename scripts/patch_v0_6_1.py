# scripts/patch_v0_6_1.py | project v0.6.1 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.6.1"
def hdr(p, fv="0.6.1"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

LOSSES = hdr("src/rptdose/models/losses.py") + r'''"""Losses. mse_balanced: TEMPERED inverse-relative-variance (alpha) + raised dose floor so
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
'''

TRAIN = hdr("scripts/train_surrogate.py") + r'''"""WP3 training v0.6.1.
KEY FIX: validation is REGION-STRATIFIED (soft/lung/bone/interface/hot/low), identical masks/metric
to eval_surrogate_anchors, and model selection uses the COMPOSITE (mean of region medians), not hot
alone. Loss mse_balanced (tempered ivar + raised dose floor) protects low-dose regions."""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
import torch.nn.functional as F
from rptdose.data.superposition import (phantom_ids, split_phantoms, load_base_maps, compose,
                                       compute_dose_scale)
from rptdose.models.unet3d import UNet3D
from rptdose.models.losses import (beta_nll, mse_dose_weighted, mse_ivar, mse_balanced, energy_penalty)
from rptdose.baselines import rel_error
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake

REGIONS = ["soft", "lung", "bone", "interface", "hot", "low"]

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
        cfg["train_samples"] = 32; cfg["val_samples"] = 6; cfg["epochs"] = 3
        cfg["out"] = str(cfg["out"]) + "_smoke"; print("SMOKE MODE")
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = (dev == "cuda")
    out = pathlib.Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    ids = phantom_ids(cfg["data_root"]); split = split_phantoms(ids, cfg["val"], cfg["test"], cfg.get("split_seed", 0))
    (out / "split.json").write_text(json.dumps(split, indent=2))
    kmin = cfg.get("k_min", 1); kmax = cfg.get("k_max", 6)
    if isinstance(cfg["dose_scale"], str) and cfg["dose_scale"] == "auto":
        cfg["dose_scale"] = compute_dose_scale(cfg["data_root"], split["train"], kmax)
    def build(scale):
        return (DS(cfg["data_root"], split["train"], kmin, kmax, cfg["train_samples"], scale),
                DS(cfg["data_root"], split["val"], kmin, kmax, cfg["val_samples"], scale, seed=10**6))
    tr, va = build(cfg["dose_scale"]); hm = hot_target_mean(tr)
    print(f"PRE-FLIGHT hot target mean = {hm:.6g}")
    if hm > 0 and not (0.2 <= hm <= 5.0):
        f = 1.0 / hm; cfg["dose_scale"] = float(cfg["dose_scale"]) * f
        print(f"AUTO-CORRECT dose_scale -> {cfg['dose_scale']:.6g}")
        tr, va = build(cfg["dose_scale"]); hm = hot_target_mean(tr)
    if hm <= 0: raise SystemExit("PRE-FLIGHT FAILED: hot target mean 0.")
    (out / "config_resolved.json").write_text(json.dumps(cfg, indent=2))

    dl = torch.utils.data.DataLoader(tr, batch_size=cfg["batch"], shuffle=True, num_workers=0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False, num_workers=0)
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    lk = cfg.get("loss", "mse_balanced"); alpha = cfg.get("alpha", 0.3); floor = cfg.get("floor", 0.25)
    positivity = cfg.get("positivity", True); ew = cfg.get("energy_weight", 0.0)
    e0 = 0; step = 0; best = 1e9; ck = out / "ckpt.pt"
    if a.resume and ck.exists():
        c = torch.load(ck, map_location=dev); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        e0 = c["epoch"] + 1; step = c["step"]; best = c.get("best", 1e9); print("resumed epoch", e0)
    hist = []
    for ep in range(e0, cfg["epochs"]):
        model.train(); t0 = time.time()
        for x, y, lu in dl:
            x, y, lu = x.to(dev), y.to(dev), lu.to(dev)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp):
                mean, lv = model(x)
                if positivity: mean = F.softplus(mean)
                if lk == "mse": loss = mse_dose_weighted(mean, y)
                elif lk == "mse_ivar": loss = mse_ivar(mean, y, lu)
                elif lk == "beta_nll": loss = beta_nll(mean, lv, y, lu, cfg.get("beta", 0.5))
                else: loss = mse_balanced(mean, y, lu, alpha, floor)
                if ew > 0: loss = loss + ew * energy_penalty(mean, y, x[:, 0])
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); step += 1
            if step % cfg["ckpt_every"] == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                            "step": step, "best": best, "cfg": cfg}, ck)
        model.eval(); rv = {r: [] for r in REGIONS}
        with torch.no_grad():
            for x, y, lu in vl:
                mean, _ = model(x.to(dev))
                if positivity: mean = F.softplus(mean)
                p = mean[0, 0].cpu().numpy(); t = y[0, 0].numpy()
                hu_np = x[0, 0].numpy() * 1000.0; act_np = x[0, 1].numpy()
                masks = tissue_masks(hu_np); masks["interface"] = interface_band(hu_np)
                masks["hot"] = hot_mask(act_np); masks["low"] = low_uptake(act_np, t)
                for rn in REGIONS:
                    if masks[rn].any():
                        re = rel_error(p, t, masks[rn])
                        if re.size: rv[rn].append(float(np.median(re)))
        med = {r: (float(np.median(rv[r])) if rv[r] else None) for r in REGIONS}
        vals = [v for v in med.values() if v is not None]
        comp = float(np.mean(vals)) if vals else None
        hist.append({"epoch": ep, "loss": float(loss.item()), "composite": comp, **med})
        (out / "val_history.json").write_text(json.dumps(hist, indent=2))
        s = " ".join(f"{r[:4]} {med[r]:.3f}" if med[r] is not None else f"{r[:4]} -" for r in REGIONS)
        print(f"epoch {ep} loss {loss.item():.5f} COMP {comp:.4f} | {s} ({time.time()-t0:.0f}s)")
        if comp is not None and comp < best:
            best = comp; torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "step": step, "best": best, "cfg": cfg}, ck)
    print("done; best COMPOSITE", best)

if __name__ == "__main__":
    main()
'''

CFG = r'''data_root: /path/to/rptdose_dataset_v0.3.0
out: outputs/surrogate_v0.6.1
val: 3
test: 3
split_seed: 0
k_min: 1
k_max: 6
train_samples: 1024
val_samples: 24
batch: 2
epochs: 120
loss: mse_balanced
alpha: 0.3
floor: 0.25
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
        "configs/train/unet3d.yaml": CFG,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- v0.6.0 fixed hot (3.68->2.02%) but REGRESSED soft/lung/bone/interface/low (real err 10-16%):\n"
             "  full ivar + dose floor 0.05 over-weighted hot ~600x. Fix: mse_balanced (tempered alpha=0.3,\n"
             "  floor=0.25). PROCESS FIX: region-stratified validation + COMPOSITE model selection + val_history.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()