# scripts/patch_v0_5_2.py | project v0.5.2 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.5.2"
def hdr(p, fv="0.5.2"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

DIAG = hdr("scripts/diagnose_surrogate.py") + r'''"""Diagnose a trained surrogate: is the hot-region error a SCALE problem or a SPATIAL problem?
Usage: python scripts/diagnose_surrogate.py --config configs/train/unet3d.yaml --ckpt outputs/.../best.pt"""
import argparse, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
from rptdose.data.superposition import phantom_ids, split_phantoms, load_base_maps, compose
from rptdose.models.unet3d import UNet3D

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
    ids = phantom_ids(cfg["data_root"]); split = split_phantoms(ids, cfg["val"], cfg["test"], cfg.get("split_seed", 0))
    maps = load_base_maps(cfg["data_root"], split["val"][0])
    s = compose(maps, cfg["k"], np.random.default_rng(10**6))
    hu = np.clip(s["hu"] / 1000.0, -1, 2); act = s["act_frac"] * s["act_frac"].size
    x = np.stack([hu, act], 0).astype(np.float32)
    t = (s["dose_per_decay"] * cfg["dose_scale"]).astype(np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet3D(base=cfg["base"], dropout=cfg["dropout"]).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"]); model.eval()
    with torch.no_grad():
        mean, lv = model(torch.from_numpy(x)[None].to(dev))
    p = mean[0, 0].cpu().numpy()
    hot = act >= 0.5 * act.max(); m = hot & (t > 0.05 * t.max())
    corr = float(np.corrcoef(p[m], t[m])[0, 1]) if m.sum() > 2 else float("nan")
    print(f"hot voxels: {int(m.sum())}")
    print(f"pred  mean/std/min/max: {p[m].mean():.3f} {p[m].std():.3f} {p[m].min():.3f} {p[m].max():.3f}")
    print(f"target mean/std/min/max: {t[m].mean():.3f} {t[m].std():.3f} {t[m].min():.3f} {t[m].max():.3f}")
    print(f"corr(pred,target) in hot: {corr:.3f}")
    print(f"median rel-err hot: {np.median(np.abs((p[m]-t[m])/t[m])):.3f}")
    print("INTERPRET: pred_mean~0 & corr~0 -> not learning/scale; pred_mean~target & corr high -> spatial/edge error.")

if __name__ == "__main__":
    main()
'''

TRAIN = hdr("scripts/train_surrogate.py") + r'''"""WP3 training v0.5.2: selectable loss (mse mean-stage | beta_nll), val diagnostics (pred/target mean).
AMP + checkpoint/resume. Usage: python scripts/train_surrogate.py --config configs/train/unet3d.yaml [--resume]"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
from rptdose.data.superposition import phantom_ids, split_phantoms, load_base_maps, compose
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
        print(f"epoch {ep} loss {loss.item():.4f} val_hot_relerr {ve} pred_mean {pmm:.3f} tgt_mean {tmm:.3f} ({time.time()-t0:.0f}s)")
        if ve is not None and ve < best:
            best = ve; torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "step": step, "best": best, "cfg": cfg}, ck)
    print("done; best val_hot_relerr", best)

if __name__ == "__main__":
    main()
'''

CFG = r'''data_root: /path/to/rptdose_dataset_v0.3.0
out: outputs/surrogate_mean_v0.5.2
val: 3
test: 3
split_seed: 0
k: 6
train_samples: 1024
val_samples: 32
batch: 2
epochs: 100
loss: mse
lr: 0.00005
base: 32
dropout: 0.0
dose_scale: 1.0e10
ckpt_every: 100
'''

def main():
    for rel, content in {
        "scripts/diagnose_surrogate.py": DIAG,
        "scripts/train_surrogate.py": TRAIN,
        "configs/train/unet3d.yaml": CFG,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-16\n"
             "- Decouple mean from variance: loss selectable (mse mean-stage default), stabilized hyperparams\n"
             "  (lr5e-5, batch2, epochs100, samples1024, dropout0). Added diagnose_surrogate.py + val pred/target means.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()