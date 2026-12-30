# Analysis Protocol — MC-trained voxel dosimetry surrogate with calibrated uncertainty
Version 1.0.0 (submission). Companion file: PROTOCOL_AMENDMENTS.md

## 0. Registration status (declaration)
Registration is RETROSPECTIVE. The protocol and its amendments were developed during the study and
are documented in a version-controlled repository; `git_decision_timeline.txt` provides dated commit
evidence for when each decision was made. No claim of prospective registration is made. All post-hoc
changes are declared in PROTOCOL_AMENDMENTS.md (A1–A15, B1–B5).

## 1. Objectives and hypotheses
Reframed (A0) from accuracy-superiority to equivalence + trustworthiness.
- H1 (primary, equivalence): the surrogate's median relative error is within the regional MC noise
  floor of the high-statistics reference, and comparable to a credible heterogeneity-corrected
  analytical baseline (multiple-VSV).
- H2a (voxel calibration): group-conditional split-conformal voxel intervals achieve PICP 0.95 ± 0.02
  in every anatomical region.
- H2b (region-mean calibration): bias-corrected phantom-level conformal intervals achieve coverage
  >= 0.95 per region.
- H3 (error-conditional failure detection): a physics-consistency residual discriminates
  error-causing distribution shift from in-distribution inputs, AUROC >= 0.85, with specificity 1.0
  on benign shift and sensitivity >= 0.90 at the frozen threshold.

## 2. Data
- Phantoms: procedural digital phantoms (64^3, 3 mm), tissue classes soft/lung/bone from HU.
- Reference: GATE/openGATE Monte Carlo, Lu-177.
  - Training base maps: 20 phantoms (p000–p019) x 30 activity maps = 600 maps, 2x10^6 primaries each.
  - High-statistics anchors: interface-stress activity, 5x10^7 primaries.
- Training samples: superposition composition of k base maps, k ~ U{1..6}; label relative uncertainty
  propagated analytically.
- Splits (by phantom, seed 0): train 14; val p002/p013/p016; test p004/p006/p019.

## 3. Regions and metrics
Regions: soft, lung, bone (HU-based tissue masks); interface (dilated tissue-boundary band);
hot (activity >= 0.5 max); low (low-uptake, reference > 0). Regions OVERLAP; reported coverages are
per-region marginal (L2).
Primary metric: median relative error |pred-ref|/ref within region.
Secondary: mean bias; paired squared-error difference (see 7).
Frozen MC noise floors (median relative reference uncertainty, high-stat anchors):
soft 0.086, lung 0.078, bone 0.083, interface 0.083, hot 0.023, low 0.084.

## 4. Comparators
LDM (local deposition), DVK (water kernel), het-DVK (density-scaled water kernel),
multiple-VSV (tissue-specific water/lung/bone kernels). All are our implementations (L7 scope).

## 5. Model
3D U-Net (base 32), inputs [HU/1000 clipped, activity fraction x N], softplus positivity head.
Loss mse_balanced: dose weight (target/max + 0.25) x tempered inverse-relative-variance
(1/(rel_unc^2+1e-3))^0.3. AdamW lr 1e-4, batch 2, 120 epochs, 1024 samples/epoch, AMP.
Target scaling auto-resolved by pre-flight (dose_scale = 7.4727e13).
Ensemble: 3 members, torch_seed 0/1/2, dropout 0.0 (A5).
Checkpoint selection: highest-statistics VAL anchors, composite = mean of six regional medians (A6).
Frozen ensemble SHA-256 recorded in spec_pathB.json.

## 6. Calibration (all frozen before their evaluation sets)
- Voxel: sigma = max(ensemble epistemic std, 0.01 x mean); group-conditional conformal quantile qg
  per region from VAL (21 maps); interval = pred ± qg * sigma.
- Region-mean: per-region multiplicative correction cf = median(ref_mean/pred_mean); residual
  quantile qcorr by LEAVE-ONE-PHANTOM-OUT over 24 calibration phantoms (p030–p053);
  interval = cf*pred_mean ± qcorr * cf*pred_mean.
- Detector: E = |sum(pred*rho) - sum(mvsv*rho)| / sum(mvsv*rho), rho = density(HU);
  D = |E - median_ref(E)| (TWO-SIDED, A14); tau = order statistic ceil((n+1)*0.95) over the same 24
  phantoms. Frozen: median 0.048885189, tau 0.002288283.
All quantiles use the finite-sample conformal order statistic (B5).

## 7. Analysis
- Deconvolved "real error": sqrt(max((obs/0.674)^2 - floor^2, 0)); Gaussian approximation (L6).
- Coverage CIs: Clopper–Pearson exact, phantoms as independent units for H2b.
- SECONDARY, POST-HOC: noise-cancelling paired comparison. For reference MC = t + eps with E[eps]=0,
  E[(a-MC)^2 - (b-MC)^2] = (a-t)^2 - (b-t)^2, so reference noise cancels in expectation. Bootstrap
  over phantoms (5000 resamples) for CIs. Declared exploratory; does not replace H1.
- H3 labels from MC-verified error amplification: harmful >= 1.5x, benign <= 1.15x (frozen).

## 8. Evaluation sets and roles (ledger)
DEV p004/p006/p019 — model/loss and OOD-score development (not confirmatory).
VAL p002/p013/p016 — checkpoint selection; voxel conformal calibration.
CAL p030–p053 (24) — Path B region-mean and detector calibration.
p020–p022 — H1 confirmation, single model v0.6.1.
A p023–p025 — H1/H2a ensemble confirmation; H2b exploratory (pre-bias-correction).
B p026–p028 — H2b underpowered (3 phantoms); H3 pre-amendment; transportability ablation.
C p060–p062 — H3 DEFINITIVE (Path B); H1/H2a replication.
D p070–p089 (20) — H2b DEFINITIVE; H1/H2a replication; paired-MSE secondary.
Primary accuracy set = D, chosen for POWER (20 independent phantoms), not on results; all sets reported.
No tuning was performed on any evaluation set after its declared one-shot analysis.

## 9. Decision rules
H1: |median rel-err(nn) - median rel-err(mvsv)| small and both below regional floors.
H2a: PICP in [0.93, 0.97] in all six regions.
H2b: coverage >= 0.95 per region, reported with exact CIs and exceedance magnitude.
H3: AUROC >= 0.85 AND specificity 1.0 AND sensitivity >= 0.90 at frozen tau. If a single harmful
    shift type evades detection, report it as the sensitivity limit; do NOT move tau.
No multiplicity adjustment (L8).

## 10. Limitations
L1 voxel conformal marginal; within-map correlation -> approximate guarantee.
L2 overlapping regions; deployment requires a partition/priority rule.
L3 soft-tissue region-mean coverage below nominal; exceedance magnitude reported.
L4 interface region-mean passes with ~1.5% headroom (fragile).
L5 H3 shuffle detected 2/3; shift harmfulness is phantom-dependent (metal 2.55x -> 1.17x).
L6 Gaussian deconvolution approximation.
L7 phantom-only; single training isotope; comparators are our implementations.
L8 no formal multiplicity adjustment.