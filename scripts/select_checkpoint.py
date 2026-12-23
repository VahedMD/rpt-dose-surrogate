# rptdose v0.8.0 | scripts/select_checkpoint.py | file v0.8.0 | SPDX-License-Identifier: MIT
"""Select each member's checkpoint using HIGH-STAT VAL ANCHORS (not the noisy composed val).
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
