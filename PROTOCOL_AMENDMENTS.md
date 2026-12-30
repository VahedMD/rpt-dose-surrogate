# Post-hoc amendments and deviations (declared)
Design reframe: accuracy-superiority -> EQUIVALENCE to multiple-VSV + UQ/failure detection (v0.4.3).

## Model development (on DEV anchors p004/p006/p019)
A1 Loss family selected using dev-anchor results: mse -> mse_ivar -> mse_balanced (alpha=0.3, floor=0.25).
A2 Target normalisation changed to auto (pre-flight) after three vanishing-gradient failures.
A3 Variable composition k in [1,6] introduced to cover sharp peaks.
A4 Validation changed from hot-only to region-stratified with COMPOSITE model selection.
A5 MC-dropout abandoned (dropout 0.1 blurred peaks: hot 1.62->5.54%); 3-member dropout-0 ensemble used.
A6 Checkpoint selection moved from noisy composed-val to HIGH-STAT val anchors (best_val.pt).

## Calibration
A7 Voxel conformal: global q -> GROUP-CONDITIONAL per-region q (global q over-covered bone/hot).
A8 Region-mean: ensemble-spread normalisation -> bias correction + relative residual.
A9 Region-mean exchangeability: leave-one-MAP-out (3 phantoms) -> leave-one-PHANTOM-out (24 phantoms).
A10 Detector reference: VAL+DEV (6 phantoms) -> 24 independent calibration phantoms.

## H3 reframe and statistic selection
A11 H3 redefined as ERROR-CONDITIONAL detection (harmful amp>=1.5x, benign <=1.15x) after act_shift
    was shown benign (amp 1.02, detector unchanged). Thresholds frozen at that point.
A12 Tail statistic (p95) selected post-hoc over median (median failed localized act_multi).
A13 Energy-consistency residual selected post-hoc among 9 candidate scores/aggregations.
A14 One-sided energy threshold was a specification ERROR; corrected to TWO-SIDED |E-median|.
    One-sided results retained as a reported ablation.
A15 Endpoint split: H2 was declared as a single calibration hypothesis; post-hoc it is reported as
    two endpoints (H2a voxel-wise, H2b region-mean), because they have different exchangeable units
    (voxels vs phantoms) and different failure modes. Both are reported; neither is dropped.

## Bug fixes (no scientific tuning)
B1 ID predicate `startswith("s")` also matched sh000/sp000 -> 6 harmful maps leaked into negatives.
B2 Anchor merge kept first-inserted `pending` row; now prefers `done`.
B3 Hand-typed SHA literal invalid (66 chars); all frozen constants now read from JSON artifacts.
B4 float32 summation-order difference 1.9e-7 in interface qcorr; tolerance set to 1e-5.
B5 Estimator inconsistency: the original 6-phantom detector threshold used np.percentile(D,95)
    (interpolated), whereas all conformal artifacts (qg, cf, qcorr, Path B tau) use the finite-sample
    order statistic sort(D)[ceil((n+1)(1-alpha))-1]. At n=30 the latter is the maximum. The corrected
    ablation reports BOTH: as-frozen (tau=0.001569522) and same-estimator (tau=0.001810574), isolating
    estimator choice from reference-set size. No other frozen artifact is affected.

## Data usage ledger (endpoint -> untouched set)
H1 accuracy: p020-p022, p023-p025, p026-p028, p060-p062, p070-p089 (replications).
H2 voxel: p023-p025, p026-p028, p060-p062, p070-p089.
H2 region-mean: p026-p028 (3 phantoms, underpowered), p070-p089 (20 phantoms, definitive).
H3: p026-p028 (pre-amendment), p060-p062 (Path B, definitive).
Calibration: VAL p002/p013/p016 (21 maps); Path B cal p030-p053 (24 phantoms).
No tuning was performed on any evaluation set after its declared one-shot analysis.

## Known limitations
L1 Voxel-level conformal is marginal; within-map voxel correlation makes the guarantee approximate.
L2 Regions overlap (interface/hot/low); reported coverages are per-region marginal. A deployment
   partition/priority rule is required for a single interval map.
L3 Soft-tissue region-mean coverage 0.800 (16/20), CI [0.563,0.943] - below nominal; exceedance <=0.0142 pp.
L4 Interface region-mean passes with 1.5% headroom (fragile).
L5 H3 shuffle detected 2/3; sensitivity 0.933. Shift harmfulness is phantom-dependent (metal 2.55->1.17).
L6 Deconvolved "real error" uses median|z|=0.674*sigma (Gaussian approximation).
L7 Phantom-based study; no patient CT / real anatomy; single isotope (Lu-177) for training.
L8 No formal multiplicity adjustment: endpoints are estimation targets (coverage proportions, AUROC)
    rather than null-hypothesis tests; all are reported with confidence intervals and all evaluation
    sets are disclosed.