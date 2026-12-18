# scripts/patch_v0_4_3.py | project v0.4.3 | file v0.1.0 | SPDX-License-Identifier: MIT
import os, pathlib
ROOT = pathlib.Path(os.environ.get("RPTDOSE_ROOT",
                 pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path.cwd()))
PV = "0.4.3"
def hdr(p, fv="0.4.3"): return f"# rptdose v{PV} | {p} | file v{fv} | SPDX-License-Identifier: MIT\n"

NOISE = hdr("scripts/region_noise_floor.py") + r'''"""Per-region MC noise floor from anchor dose_uncertainty. Confirms whether mvsv is noise-limited.
Usage: python scripts/region_noise_floor.py --anchor_root outputs/anchors_all"""
import argparse, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.data.dataset import load_map, iter_maps
from rptdose.eval.masks import tissue_masks, interface_band, hot_mask, low_uptake

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--anchor_root", required=True); a = ap.parse_args()
    agg = {}
    for pid, mid, iso, seed, prim in iter_maps(a.anchor_root, db_name="anchors.sqlite"):
        m = load_map(a.anchor_root, pid, mid)
        u, hu, act, ref = m["unc"], m["hu"], m["act"], m["dose"]
        masks = tissue_masks(hu); masks["interface"] = interface_band(hu)
        masks["hot"] = hot_mask(act); masks["low"] = low_uptake(act, ref)
        for name, mask in masks.items():
            vals = u[mask & (ref > 0)]
            if vals.size:
                agg.setdefault(name, []).append(float(np.median(vals)))
    print("=== MC noise floor (median rel-unc) by region ===")
    for name in ["soft", "lung", "bone", "interface", "hot", "low"]:
        if name in agg:
            print(f"{name:9s}: {np.nanmedian(agg[name]):.3f}")

if __name__ == "__main__":
    main()
'''

PROTOCOL = r'''# PROTOCOL v0.4.3 (AMENDED pre-registration — pivot at G1, 2026-12-15)
## Amendment rationale (data-driven)
Anchor eval (5e7 primaries, interface-stress): credible multiple-VSV baseline reaches
lung 5.5% / bone 7.1% / interface 6.4% / hot 1.5% median rel-err vs MC. Hot = MC noise floor.
Interface/low are low-dose -> higher MC noise; mvsv is at/near the noise floor there.
=> Accuracy-SUPERIORITY over a credible heterogeneity baseline is NOT establishable.
=> PIVOT (pre-authorized): headline = calibrated UQ + failure detection (Axis A) + open benchmark (Axis C).
   Accuracy reframed as EQUIVALENCE to mvsv within MC noise.

## Thesis
Calibrated, failure-aware, MC-trained neural voxel dosimetry for RPT + open therapy-isotope benchmark.

## Hypotheses (amended)
H1 (EQUIVALENCE, secondary): surrogate matches mvsv within region MC noise floor (TOST margin =
   measured region noise floor) at <=1 s/volume (T4/P100); energy-conservation violation <1%.
H2 (UQ, PRIMARY): voxel 95% intervals achieve PICP 95+/-2% after split-conformal recalibration on
   held-out phantoms; coverage propagates to organ/lesion mean dose and DVH metrics; aleatoric (known
   per-voxel MC noise) and epistemic (model) components empirically separable (noise-injection ablation).
H3 (FAILURE DETECTION, PRIMARY): predictive uncertainty detects OOD (unseen isotope spectrum /
   heterogeneity class / anatomy incl. DosePET) with AUROC >= 0.85.
H4 (BENCHMARK): open therapy-isotope voxel-dosimetry benchmark: >=30 phantoms x >=5 spectra, base maps +
   high-stat anchors, medium-specific kernels, LDM/DVK/het/mvsv baselines, stratified masks, UQ protocol,
   per-voxel MC uncertainty, seeds/configs; pip tool + Zenodo DOI + descriptor.
Supporting (ablation, not headline): cross-isotope interpolation/extrapolation envelope.

## Design / splits
Unit = phantom; splits by phantom ID; isotope-held-out and heterogeneity-held-out OOD splits. No leakage.
Base maps (2e6) = training ingredients via superposition + noise-aware loss; anchors (5e7+) = validation.

## Metrics / stats
Voxel rel-error/DTA; gamma 3%/3mm & 2%/2mm (WP5); organ/lesion mean bias; DVH Dmean/D70/D90; interface-
stratified error; energy residual; PICP/MPIW/CWC + reliability; OOD AUROC/AUPRC (DeLong CI); runtime.
Tests: TOST equivalence vs mvsv (margin=region noise floor); paired bootstrap over phantoms; Wilcoxon;
Holm multiplicity. Conformal coverage with exchangeability caveat under shift.

## Gates
G1 (amended): surrogate ~= mvsv within noise (TOST) AND <=1 s/volume. (Accuracy-superiority branch CLOSED.)
G2: PICP 95+/-2% AND OOD AUROC >=0.85. If G2 fails -> conformal-only + honest negative (PMB).
G3: Phase B re-scope (physical microdosimetry + chain linearity + UQ).

## Timestamp
Freeze this file + timestamp (OSF/Zenodo) BEFORE training. Record region noise floors from
region_noise_floor.py as the TOST margins.
'''

def main():
    p = ROOT / "scripts/region_noise_floor.py"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(NOISE)
    (ROOT / "PROTOCOL.md").write_text(PROTOCOL)
    (ROOT / "src/rptdose/_version.py").write_text(hdr("src/rptdose/_version.py") + f'__version__ = "{PV}"\n')
    cl = ROOT / "CHANGELOG.md"
    entry = (f"\n## [{PV}] - 2026-12-15\n"
             "- G1 PIVOT (pre-authorized): mvsv at/near noise floor -> accuracy-superiority NOT defensible.\n"
             "  Headline -> calibrated UQ + failure detection (Axis A) + open benchmark (Axis C); accuracy=EQUIVALENCE.\n"
             "  Added region_noise_floor.py; PROTOCOL amended (H1 equivalence, H2/H3 UQ primary, H4 benchmark).\n")
    txt = cl.read_text() if cl.exists() else "# Changelog\n"
    if f"[{PV}]" not in txt:
        cl.write_text(txt.replace("# Changelog\n", "# Changelog\n" + entry, 1))
    print(f"patched to v{PV} at {ROOT}")

if __name__ == "__main__":
    main()