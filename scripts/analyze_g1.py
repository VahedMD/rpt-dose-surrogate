# scripts/analyze_g1.py | project v0.6.1 | file v0.1.0 | SPDX-License-Identifier: MIT
"""Decompose G1 error into systematic bias vs scatter. |bias|/err ~ 1 => correctable amplitude offset.
Usage: python scripts/analyze_g1.py outputs/g1_eval_v060.json --methods mvsv,nn"""
import json, argparse, pathlib
from collections import defaultdict
import numpy as np

def load(path):
    rows = json.loads(pathlib.Path(path).read_text())
    return [{(k.strip() if isinstance(k, str) else k): (v.strip() if isinstance(v, str) else v)
             for k, v in r.items()} for r in rows]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("json")
    ap.add_argument("--methods", default="ldm,dvk,het,mvsv,nn"); a = ap.parse_args()
    rows = load(a.json); want = a.methods.split(",")
    g = defaultdict(list)
    for r in rows: g[(r["method"], r["region"])].append(r)
    print(f"{'method':6s} {'region':10s} {'n':>3s} {'medErr':>8s} {'bias':>9s} {'bias_sd':>8s} {'|b|/err':>8s}")
    for (m, reg), rs in sorted(g.items()):
        if m not in want: continue
        e = float(np.median([r["median_rel_err"] for r in rs]))
        b = float(np.mean([r["mean_bias"] for r in rs]))
        sd = float(np.std([r["mean_bias"] for r in rs]))
        print(f"{m:6s} {reg:10s} {len(rs):3d} {e:8.4f} {b:+9.4f} {sd:8.4f} {abs(b)/e if e>0 else float('nan'):8.2f}")
    print("\n|b|/err ~1 -> systematic amplitude offset (correctable); ~0 -> genuine spatial scatter.")
    print("Small bias_sd across phantoms -> global model property, not case-specific error.")

if __name__ == "__main__":
    main()