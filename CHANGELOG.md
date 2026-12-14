# Changelog

## [0.1.1] - 2026-12-10
- Fix: read_mhd honors ElementType (GATE writes MET_DOUBLE) + byte order/compression.
- Fix: version-safe optional params (voxel_navigation, dose_squared); robust output discovery.
## [0.1.0] - 2026-12-10
- Initial scaffold: env/paths/manifest, pure-python MHD io, synthetic phantom, GATE10 Lu-177 seed,
  Kaggle/Colab runners, CI (no-GATE tests), configs, docs, pre-reg stub.
- Stubs (v0.0.1): baselines/ldm, models/unet3d, uq/conformal, eval/metrics, mc/runner.
