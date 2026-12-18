# scripts/patch_v0_5_0.py | project v0.5.0 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.5.0"
def hdr(p, fv="0.5.0"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

SUPER = hdr("src/rptdose/data/superposition.py") + r'''"""Superposition data engine: compose K base maps into exact training samples in DOSE-PER-DECAY space.
Linearity: dose and variance add; composing K maps reduces effective relative noise ~1/sqrt(K).
Phantom-level splits prevent leakage. Pure NumPy (no torch/GATE)."""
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
'''

UNET = hdr("src/rptdose/models/unet3d.py") + r'''"""3D U-Net with heteroscedastic aleatoric head (mean, log_var) + MC-dropout for epistemic UQ."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, ci, co, p=0.0):
        super().__init__()
        self.c1 = nn.Conv3d(ci, co, 3, padding=1); self.b1 = nn.BatchNorm3d(co)
        self.c2 = nn.Conv3d(co, co, 3, padding=1); self.b2 = nn.BatchNorm3d(co)
        self.do = nn.Dropout3d(p)
    def forward(self, x):
        x = F.relu(self.b1(self.c1(x))); x = F.relu(self.b2(self.c2(x))); return self.do(x)

class UNet3D(nn.Module):
    def __init__(self, in_ch=2, base=16, dropout=0.1):
        super().__init__()
        self.e1 = ConvBlock(in_ch, base, dropout)
        self.e2 = ConvBlock(base, base * 2, dropout)
        self.e3 = ConvBlock(base * 2, base * 4, dropout)
        self.pool = nn.MaxPool3d(2)
        self.bott = ConvBlock(base * 4, base * 8, dropout)
        self.u3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2); self.d3 = ConvBlock(base * 8, base * 4, dropout)
        self.u2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2); self.d2 = ConvBlock(base * 4, base * 2, dropout)
        self.u1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2); self.d1 = ConvBlock(base * 2, base, dropout)
        self.out = nn.Conv3d(base, 2, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        b = self.bott(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        o = self.out(d1)
        return o[:, 0:1], o[:, 1:2]
'''

LOSSES = hdr("src/rptdose/models/losses.py") + r'''"""Noise-aware heteroscedastic NLL: total variance = model aleatoric + KNOWN MC label variance.
Noisy labels are down-weighted automatically; the model learns its own aleatoric uncertainty."""
import torch

def noise_aware_nll(mean, log_var, target, label_rel_unc, eps=1e-6):
    var_m = torch.exp(log_var.clamp(-10, 10))
    var_l = (label_rel_unc * target) ** 2
    var_t = var_m + var_l + eps
    return 0.5 * torch.mean((target - mean) ** 2 / var_t + torch.log(var_t))
'''

TRAIN = hdr("scripts/train_surrogate.py") + r'''"""WP3 training: superposition + noise-aware 3D U-Net (aleatoric head + MC-dropout).
AMP + checkpoint/resume for free-tier sessions. Config-driven (yaml).
Usage: python scripts/train_surrogate.py --config configs/train/unet3d.yaml [--resume]"""
import argparse, json, pathlib, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import yaml, torch
from rptdose.data.superposition import phantom_ids, split_phantoms, load_base_maps, compose
from rptdose.models.unet3d import UNet3D
from rptdose.models.losses import noise_aware_nll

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
    e0 = 0; step = 0; best = 1e9
    ck = out / "ckpt.pt"
    if a.resume and ck.exists():
        c = torch.load(ck, map_location=dev); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        e0 = c["epoch"] + 1; step = c["step"]; best = c.get("best", 1e9); print("resumed epoch", e0)
    for ep in range(e0, cfg["epochs"]):
        model.train(); t0 = time.time()
        for x, y, lu in dl:
            x, y, lu = x.to(dev), y.to(dev), lu.to(dev)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp):
                mean, lv = model(x); loss = noise_aware_nll(mean, lv, y, lu)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); step += 1
            if step % cfg["ckpt_every"] == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                            "step": step, "best": best, "cfg": cfg}, ck)
        model.eval(); errs = []
        with torch.no_grad():
            for x, y, lu in vl:
                mean, _ = model(x.to(dev)); p = mean.cpu().numpy(); t = y.numpy()
                hot = x[:, 1:2].numpy() >= 0.5 * x[:, 1:2].numpy().max()
                m = hot & (t > 1e-8)
                if m.any(): errs.append(float(np.median(np.abs((p[m] - t[m]) / t[m]))))
        ve = float(np.median(errs)) if errs else None
        print(f"epoch {ep} loss {loss.item():.4f} val_hot_relerr {ve} ({time.time()-t0:.0f}s)")
        if ve is not None and ve < best:
            best = ve; torch.save({"model": model.state_dict(), "cfg": cfg}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "step": step, "best": best, "cfg": cfg}, ck)
    print("done; best val_hot_relerr", best)

if __name__ == "__main__":
    main()
'''

CFG = r'''data_root: /path/to/rptdose_dataset_v0.3.0
out: outputs/surrogate_v0.5.0
val: 3
test: 3
split_seed: 0
k: 6                 # maps composed per sample (noise ~1/sqrt(k))
train_samples: 256
val_samples: 32
batch: 1
epochs: 40
lr: 0.0002
base: 16
dropout: 0.1
dose_scale: 1.0e10
ckpt_every: 50
'''

TESTS = hdr("tests/test_superposition.py") + r'''import numpy as np
from rptdose.data.superposition import compose, split_phantoms
def test_compose():
    maps = [{"act": np.ones((4, 4, 4)), "dose": np.full((4, 4, 4), 2.0),
             "unc": np.full((4, 4, 4), 0.1), "hu": np.zeros((4, 4, 4)), "N": 100.0},
            {"act": np.ones((4, 4, 4)) * 2, "dose": np.full((4, 4, 4), 4.0),
             "unc": np.full((4, 4, 4), 0.1), "hu": np.zeros((4, 4, 4)), "N": 200.0}]
    s = compose(maps, 2, np.random.default_rng(0))
    assert abs(s["act_frac"].sum() - 1) < 1e-6
    assert s["dose_per_decay"].shape == (4, 4, 4) and (s["rel_unc"] >= 0).all()
def test_split():
    sp = split_phantoms([f"p{i:03d}" for i in range(20)], val=3, test=3)
    assert len(sp["train"]) == 14 and len(sp["val"]) == 3 and len(sp["test"]) == 3
    assert not (set(sp["train"]) & set(sp["val"])) and not (set(sp["train"]) & set(sp["test"]))
'''

TESTM = hdr("tests/test_model.py") + r'''import pytest
torch = pytest.importorskip("torch")
from rptdose.models.unet3d import UNet3D
from rptdose.models.losses import noise_aware_nll
def test_forward_loss():
    m = UNet3D(in_ch=2, base=8)
    x = torch.randn(1, 2, 16, 16, 16)
    mean, lv = m(x)
    assert mean.shape == (1, 1, 16, 16, 16)
    y = torch.rand(1, 1, 16, 16, 16); lu = torch.full_like(y, 0.1)
    assert torch.isfinite(noise_aware_nll(mean, lv, y, lu))
'''

def main():
    for rel, content in {
        "src/rptdose/data/superposition.py": SUPER,
        "src/rptdose/models/unet3d.py": UNET,
        "src/rptdose/models/losses.py": LOSSES,
        "scripts/train_surrogate.py": TRAIN,
        "configs/train/unet3d.yaml": CFG,
        "tests/test_superposition.py": TESTS,
        "tests/test_model.py": TESTM,
    }.items():
        p = ROOT / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content)
    # record frozen TOST margins in PROTOCOL
    pr = ROOT / "PROTOCOL.md"
    margins = ("\n## Frozen TOST equivalence margins (measured MC noise floors, 2026-12-15)\n"
               "soft 0.086 / lung 0.078 / bone 0.083 / interface 0.083 / hot 0.023 / low 0.084.\n"
               "mvsv rel-err ~= 0.67x noise floor in all regions -> mvsv == MC within noise (pivot confirmed).\n")
    if pr.exists() and "Frozen TOST equivalence margins" not in pr.read_text():
        pr.write_text(pr.read_text() + margins)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- WP3: superposition loader (per-decay space, phantom splits), noise-aware 3D U-Net (aleatoric head\n"
             "  + MC-dropout), heteroscedastic NLL with known MC label variance, AMP+checkpoint/resume training.\n"
             "  Frozen TOST margins recorded in PROTOCOL. Torch tests auto-skip in CI.\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()