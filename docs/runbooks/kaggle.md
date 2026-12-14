# Kaggle runbook
- New Notebook -> Settings: Internet On, Accelerator None (CPU) for MC.
- Paste notebooks/kaggle/01_wp1_seed.py (percent script) or attach your repo as a Dataset.
- Use "Save & Run All" (commit) for long batch runs (up to 12h). Outputs persist in /kaggle/working.
- Chain runs: add a previous notebook's output as Input; keep a manifest.sqlite in /kaggle/working.
- GPU quota ~30h/week is for DL only; MC uses CPU sessions.
- Cache the ~2GB Geant4 data once as a private Dataset to avoid re-download.
