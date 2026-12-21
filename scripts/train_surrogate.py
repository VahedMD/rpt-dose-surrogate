# rptdose v0.6.0 | scripts/train_surrogate.py | file v0.6.0 | SPDX-License-Identifier: MIT
"""WP3 training v0.6.0: VARIABLE composition k in [k_min,k_max] (sharp k=1 .. smooth k=6),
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
