# rptdose v0.5.3 | src/rptdose/data/superposition.py | file v0.5.3 | SPDX-License-Identifier: MIT
"""Superposition data engine (per-decay space) + auto dose-scale normalization."""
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
