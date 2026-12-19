# scripts/patch_v0_5_3.py | project v0.5.3 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.5.3"
def hdr(p, fv="0.5.3"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

SUPER = hdr("src/rptdose/data/superposition.py") + r'''"""Superposition data engine (per-decay space) + auto dose-scale normalization."""
import numpy as np
from .dataset import load_map, iter_maps

def phantom_ids(data_root, db_name="mc_master.sqlite"):
    return sorted(set(r[0] for r in iter_maps(data_root, db_name)))

def split_phantoms(ids, val=3, test=3, seed=0):
    ids = list(ids); np.random.default_rng(seed).shuffle(ids)
    return {"test": ids[:test], "val": ids[test:test + val], "train": ids[test + val:]}

def load_base_maps(data_root, pid, db_name="mc_master.sqlite"):
    maps = []
    for row in iter_maps(data_root, db_name):
        if row[0] != pid: continue
        m = load_map(data_root, pid, row[1])
        N = m["run"].get("primaries", row[4])
        maps.append({"act": m["act"], "dose": m["dose"], "unc": m["unc"], "hu": m["hu"], "N": float(N)})
    return maps

def compose(maps, k, rng):
    idx = rng.choice(len(maps), size=min(k, len(maps)), replace=False)
    c = rng.uniform(0.5, 1.5, size=len(idx)); c = c / c.sum()
    hu = maps[idx[0]]["hu"]
    f = np.zeros_like(hu, dtype=float); d = np.zeros_like(hu, dtype=float); var = np.zeros_like(hu, dtype=float)
    for j, i in enumerate(idx):
        m = maps[i]; a = m["act"]; s = a.sum()
        ai = a / s if s > 0 else a
        dper = m["dose"] / m["N"]; sper = m["unc"] * m["dose"] / m["N"]
        f += c[j] * ai; d += c[j] * dper; var += (c[j] * sper) ** 2
    rel = np.sqrt(var) / np.maximum(d, 1e-30)
    return {"hu": hu, "act_frac": f, "dose_per_decay": d, "rel_unc": rel}

def compute_dose_scale(data_root, pids, k, n_probe=6):
    """Return scale so hot-region dose_per_decay * scale ~ 1 (fixes vanishing-gradient MSE)."""
    vals = []
    for pid in list(pids)[:4]:
        maps = load_base_maps(data_root, pid)
        for j in range(n_probe):
            s = compose(maps, k, np.random.default_rng(1000 + j))
            hot = s["act_frac"] >= 0.5 * s["act_frac"].max()
            d = s["dose_per_decay"][hot]; d = d[d > 0]
            if d.size: vals.append(float(np.median(d)))
    med = float(np.median(vals)) if vals else 1e-12
    return 1.0 / max(med, 1e-30)
'''

TRAIN = hdr("scripts/train_surrogate.py") + r'''"""WP3 training v0.5.3: auto dose-scale (O(1) targets), selectable loss, val diagnostics.
AMP + checkpoint/resume. Usage: python scripts/train_surrogate.py --config configs/train/unet3d.yaml [--resume]"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
from rptdose.data.superposition import (phantom_ids, split_phantoms, load_base_maps, compose,
                                       compute_dose_scale)
from rptdose.models.unet3d import UNet3D
from rptdose.models.losses import beta_nll, mse_dose_weighted

class DS(torch.utils.data.Dataset):
    def __init__(self, data_root, pids, k, n, dose_scale, seed=0):
        self.maps = {p: load_base_maps(data_root, p) for p in pids}
        self.pids = pids; self.k = k; self.n = n; self.scale = dose_scale; self.seed = seed
    def __len__(self): return self.n
    def __getitem__(self, i):
        pid = self.pids[i % len(self.pids)]
        s = compose(self.maps[pid], self.k, np.random.default_rng(self.seed + i))
        hu = np.clip(s["hu"] / 1000.0, -1, 2)
        act = s["act_frac"] * s["act_frac"].size
        x = np.stack([hu, act], 0).astype(np.float32)
        y = (s["dose_per_decay"] * self.scale).astype(np.float32)[None]
        lu = s["rel_unc"].astype(np.float32)[None]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(lu)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true"); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = (dev == "cuda")
    out = pathlib.Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    ids = phantom_ids(cfg["data_root"]); split = split_phantoms(ids, cfg["val"], cfg["test"], cfg.get("split_seed", 0))
    (out / "split.json").write_text(json.dumps(split, indent=2))
    if isinstance(cfg["dose_scale"], str) and cfg["dose_scale"] == "auto":
        cfg["dose_scale"] = compute_dose_scale(cfg["data_root"], split["train"], cfg["k"])
        print("resolved dose_scale:", cfg["dose_scale"])
    (out / "config_resolved.json").write_text(json.dumps(cfg, indent=2))
    tr = DS(cfg["data_root"], split["train"], cfg["k"], cfg["train_samples"], cfg["dose_scale"])
    va = DS(cfg["data_root"], split["val"], cfg["k"], cfg["val_samples"], cfg["dose_scale"], seed=10**6)
    dl = torch.utils.data.DataLoader(tr, batch_size=cfg["batch"], shuffle=True, num_workers=0)
    vl = torch.utils.data.DataLoader(va, batch_size=1, shuffle=False, num_workers=0)
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_kind = cfg.get("loss", "mse"); beta = cfg.get("beta", 0.5)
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
                loss = mse_dose_weighted(mean, y) if loss_kind == "mse" else beta_nll(mean, lv, y, lu, beta)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); step += 1
            if step % cfg["ckpt_every"] == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                            "step": step, "best": best, "cfg": cfg}, ck)
        model.eval(); errs = []; pm = []; tm = []
        with torch.no_grad():
            for x, y, lu in vl:
                mean, _ = model(x.to(dev)); p = mean.cpu().numpy(); t = y.numpy()
                hot = x[:, 1:2].numpy() >= 0.5 * x[:, 1:2].numpy().max()
                m = hot & (t > 0.05 * t.max())
                if m.any():
                    errs.append(float(np.median(np.abs((p[m] - t[m]) / t[m]))))
                    pm.append(float(p[m].mean())); tm.append(float(t[m].mean()))
        ve = float(np.median(errs)) if errs else None
        pmm = float(np.mean(pm)) if pm else float("nan"); tmm = float(np.mean(tm)) if tm else float("nan")
        print(f"epoch {ep} loss {loss.item():.4f} val_hot_relerr {ve} pred_mean {pmm:.4g} tgt_mean {tmm:.4g} ({time.time()-t0:.0f}s)")
        if ve is not None and ve < best:
            best = ve; torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "step": step, "best": best, "cfg": cfg}, ck)
    print("done; best val_hot_relerr", best)

if __name__ == "__main__":
    main()
'''

CFG = r'''data_root: /path/to/rptdose_dataset_v0.3.0
out: outputs/surrogate_mean_v0.5.3
val: 3
test: 3
split_seed: 0
k: 6
train_samples: 1024
val_samples: 32
batch: 2
epochs: 100
loss: mse
lr: 0.0001
base: 32
dropout: 0.0
dose_scale: auto
ckpt_every: 100
'''

def main():
    for rel, content in {
        "src/rptdose/data/superposition.py": SUPER,
        "scripts/train_surrogate.py": TRAIN,
        "configs/train/unet3d.yaml": CFG,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- FIX target scaling: dose_scale=auto (hot dose_per_decay*scale~1). Previous 1e10 gave ~1e-3 targets\n"
             "  -> MSE~1e-6 vanishing gradients -> mean stuck at 160-250% rel-err. lr back to 1e-4.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()