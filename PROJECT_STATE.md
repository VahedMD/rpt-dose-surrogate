# PROJECT_STATE.md (v0.3 — 2026-12-10, scaffold delivered)
## Status
Scaffold v0.1.0 generated. Axes A/B/C locked. Compute: Kaggle+Colab free tiers; local backup + GitHub.
## Decisions (locked)
- Single versioned repo (src-layout rptdose), MIT code / CC-BY-4.0 generated data.
- MC stack pinned (opengate>=10.1.1,<10.2, Geant4 11.4.3); DL uses platform torch; locks per platform.
- Pure-python MHD io (CI-safe, no SimpleITK needed for tests). GATE imported lazily.
- MC on Kaggle CPU commits; DL on Kaggle GPU (30h/wk); Colab backup; manifest+checkpoint resume.
- Superposition augmentation + TLE VRT for budget; Phase B re-scoped (physical micro + chain linearity).
## Done
- Repo scaffold: env/paths/manifest/io/phantom/gate_seed/runners/CI/configs/docs/tests + stubs.
## Next
- [ ] Run scaffold locally; git init; push to GitHub; CI green.
- [ ] Run WP1 seed on Kaggle (threads=4) and Colab (threads=2); record primaries/s + locks.
- [ ] Cache Geant4 data as Kaggle Dataset; implement mc/runner.py (manifest-driven).
- [ ] WP2 baselines; freeze PROTOCOL margins; pre-register.
## Open risks
KR1-13 (see prior state) + version drift opengate 10.1.x vs core 10.1.2 -> lock resolved versions.
## File inventory
pyproject.toml, requirements/*, src/rptdose/*, scripts/*, notebooks/{kaggle,colab}/*, tests/*,
configs/*, docs/*, .github/workflows/ci.yml, PROJECT_STATE.md, PROTOCOL.md, LITERATURE_MATRIX.md.
