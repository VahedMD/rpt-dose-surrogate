# rpt-dose-surrogate (rptdose)

MC-trained, generalizable AI voxel dosimetry for radiopharmaceutical therapy (RPT)
with calibrated uncertainty. Phase A: Lu-177 beta emitters. Phase B: Ac-225 (re-scoped).

**Axes (locked):** A = calibrated MC-noise-aware UQ + failure detection;
B = heterogeneity-robust energy-constrained delta surrogate; C = open therapy-isotope benchmark.

## Install
- Local:  `python -m venv .venv && . .venv/bin/activate && pip install -e ".[mc,dl,dev]"`
- Kaggle/Colab: see `docs/runbooks/`. Use preinstalled torch; install only `[mc]` + base.

## Quickstart (WP1 seed)
`rptdose-seed --primaries 200000 --threads 4 --out outputs/seed`
or paste `notebooks/kaggle/01_wp1_seed.py` into a Kaggle Notebook (CPU, Save & Run All).

## Layout
src/rptdose (library) · scripts (CLIs) · notebooks (platform runners) · configs · tests · docs.
Versioning: project v0.1.0; every file has a file-version header; locks captured per platform.

## Data / licensing
Code MIT. Generated synthetic data CC-BY-4.0. Upstream SNMMI/DosePET are CC-BY-NC (do NOT
redistribute raw); TCIA/ICRP under their DUAs. See data/README.md and PROTOCOL.md.
