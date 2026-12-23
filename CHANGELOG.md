# Changelog

## [0.8.0] - 2026-12-16
- 3 ensemble members trained (dropout 0, seeds 0/1/2; COMP 0.1274-0.1277). Val anchors p002/p013/p016 done.
- WP4: ensemble load/predict + DIVERSITY diagnostic; checkpoint selection on HIGH-STAT VAL ANCHORS;
  ensemble accuracy eval; conformal calibration + coverage now ensemble-based.

## [0.7.2] - 2026-12-16
- UQ dropout-0.1 model REGRESSED on anchors (hot 1.62->5.54%, bone 6.82->8.49%): dropout blurs
  sharp peaks; noisy val COMP misleadingly improved. Pivot UQ to deep ensemble of dropout-0 models.
- load_map falls back to seed_result.json (fixes KeyError primaries on anchors); run_anchors writes
  run.json; trainer adds torch_seed (ensembles) + periodic checkpoints (val-anchor selection).

## [0.7.0] - 2026-12-16
- G1 CONFIRMED on untouched p020-p022 (max dev-vs-confirm delta 0.07pp -> selection bias negligible).
- WP4: MC-dropout UQ (BN kept in eval), split-conformal calibration on VAL anchors, coverage eval
  (voxel PICP/MPIW + region-mean coverage). UQ training config with dropout=0.1.

## [0.6.1] - 2026-12-16
- v0.6.0 fixed hot (3.68->2.02%) but REGRESSED soft/lung/bone/interface/low (real err 10-16%):
  full ivar + dose floor 0.05 over-weighted hot ~600x. Fix: mse_balanced (tempered alpha=0.3,
  floor=0.25). PROCESS FIX: region-stratified validation + COMPOSITE model selection + val_history.

## [0.6.0] - 2026-12-16
- G1: nn <= mvsv in soft/lung/bone/interface/low (all below noise floors); HOT deficit
  (nn 3.68% vs mvsv 1.52%, floor 2.3%) from peak-sharpness shift (k=6 smooth vs anchor sharp blob).
- Fix: variable k in [1,6] + inverse-relative-variance weighted MSE. Eval prints deconvolved real error.

## [0.5.5] - 2026-12-16
- WP3 CONVERGED (tgt_mean 1.344, pred 1.34, val_hot_relerr ~5.9% stable = composed-label noise floor).
- Fix diagnose: use config_resolved.json (numeric dose_scale) + positivity.
- Add eval_surrogate_anchors.py (G1 test, LEAKAGE GUARD by split) and run_anchors --phantoms.

## [0.5.4] - 2026-12-16
- PRE-FLIGHT target-scale guard + AUTO-CORRECT (config overrides can no longer cause tiny targets).
- --smoke (3 epochs/32 samples) for 2-min validation. Physics: positivity softplus + optional
  energy-conservation penalty (energy_weight). Loss printed with 6 decimals.

## [0.5.3] - 2026-12-16
- FIX target scaling: dose_scale=auto (hot dose_per_decay*scale~1). Previous 1e10 gave ~1e-3 targets
  -> MSE~1e-6 vanishing gradients -> mean stuck at 160-250% rel-err. lr back to 1e-4.

## [0.5.2] - 2026-12-16
- Decouple mean from variance: loss selectable (mse mean-stage default), stabilized hyperparams
  (lr5e-5, batch2, epochs100, samples1024, dropout0). Added diagnose_surrogate.py + val pred/target means.

## [0.5.1] - 2026-12-16
- Fix WP3 heteroscedastic-NLL variance collapse (loss pinned ~-5) + unstable mean (18-500% hot err):
  beta-NLL (Seitzer) + dose-weighted reduction + MSE warm-up + grad-clip + lr 1e-4 + base 32.

## [0.5.0] - 2026-12-15
- WP3: superposition loader (per-decay space, phantom splits), noise-aware 3D U-Net (aleatoric head
  + MC-dropout), heteroscedastic NLL with known MC label variance, AMP+checkpoint/resume training.
  Frozen TOST margins recorded in PROTOCOL. Torch tests auto-skip in CI.

## [0.4.3] - 2026-12-15
- G1 PIVOT (pre-authorized): mvsv at/near noise floor -> accuracy-superiority NOT defensible.
  Headline -> calibrated UQ + failure detection (Axis A) + open benchmark (Axis C); accuracy=EQUIVALENCE.
  Added region_noise_floor.py; PROTOCOL amended (H1 equivalence, H2/H3 UQ primary, H4 benchmark).

## [0.4.2] - 2026-12-15
- Credible heterogeneity baseline: medium-specific kernels (water/lung/bone) + multiple-VSV
  (density-binned convolution, Lee 2018). make_kernel --medium; eval_anchors includes mvsv.

## [0.4.1] - 2026-12-15
- Course-correction: pilot was noise-dominated (14% hot) AND hot-mask missed interfaces.
  Added interface/anatomical masks, interface-stress activity, high-stat anchor runner (shardable),
  stratified anchor evaluation. Base 2e6 maps remain valid for training via superposition.

## [0.4.0] - 2026-12-15
- WP2: baselines core (LDM/DVK/het-DVK + metrics), qc_dataset.py, make_kernel.py (reuses gate_seed),
  run_baselines.py (pilot --limit), tests. Additive; engine untouched.

## [0.3.0] - 2026-12-15
- Portable dataset: consolidate_dataset.py gathers 600 maps into one root with RELATIVE out_dir;
  data/dataset.py resolves maps against a configurable data_root (local/Kaggle/Zenodo).

## [0.2.8] - 2026-12-15
- Fix test_shard logic: claim two, mark one done, leave one running so requeue_running==1.
  (requeue_running was correct; the test never left a running row.) No production change.

## [0.2.7] - 2026-12-15
- Restore merge_shards.py + test_shard.py (originally in skipped v0.2.2). Merge dedups by
  (phantom,map), writes index.json, warns if any maps are not 'done'.

## [0.2.6] - 2026-12-10
- Fix: Geant4 rejects seed 0 -> populate uses 1000*p+j+1 and gate_seed clamps random_seed>=1.
- run_batch requeues 'failed' maps on start so the seed-0 map retries. Physics warning is benign.

## [0.2.5] - 2026-12-10
- CONSOLIDATION: full mutually-consistent MC engine (manifest/runner/maps/gate_seed) so patch
  ordering cannot cause mismatches. runner.populate has shard/num_shards + migrate_from_single.
- Notebook 03 force-syncs repo to GitHub (fetch+reset) and purges cached rptdose modules.

## [0.2.4] - 2026-12-10
- Option B waste-free: migrate_from_single() splits the serial run into shards, preserving
  done status + copying outputs. Notebook 03 self-migrates when the single-DB output is attached.

## [0.2.3] - 2026-12-10
- Resume fix: restore_outputs.py copies attached Input Dataset outputs -> /kaggle/working/outputs
  so populate() sees the existing DB and resumes. status.py fixes subprocess sys.path.
- Notebooks 02/03 updated: restore cell + repo-script status (no inline -c import).

## [0.2.1] - 2026-12-10
- Fix: maps.phantom() returns (hu, meta); runner/test unpack corrected (was 3-vs-4 tuple).

## [0.2.0] - 2026-12-10
- WP1 batch: maps.py (phantom+activity basis), runner.py (manifest-driven, session-resumable,
  fresh-interpreter per map, time-budgeted). gate_seed accepts --hu/--act. Kaggle batch notebook.

## [0.1.4] - 2026-12-10
- run() now uses a fresh OS interpreter (subprocess/exec) instead of opengate fork,
  avoiding inherited SimulationEngine singleton in notebooks. --in-process for fresh CLI.

## [0.1.3] - 2026-12-10
- Fix: phantom slabs/lesion scale with n (was hardcoded for n=64; test n=32 failed).

## [0.1.2] - 2026-12-10
- Run GATE in a fresh subprocess (start_new_process=True) -> repeated notebook runs allowed.
- Includes v0.1.1 fixes: MET_DOUBLE reader, version-safe params, output discovery.

## [0.1.1] - 2026-12-10
- Fix: read_mhd honors ElementType (GATE writes MET_DOUBLE) + byte order/compression.
- Fix: version-safe optional params (voxel_navigation, dose_squared); robust output discovery.
## [0.1.0] - 2026-12-10
- Initial scaffold: env/paths/manifest, pure-python MHD io, synthetic phantom, GATE10 Lu-177 seed,
  Kaggle/Colab runners, CI (no-GATE tests), configs, docs, pre-reg stub.
- Stubs (v0.0.1): baselines/ldm, models/unet3d, uq/conformal, eval/metrics, mc/runner.
