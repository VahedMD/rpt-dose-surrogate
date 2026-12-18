# PROTOCOL v0.4.3 (AMENDED pre-registration — pivot at G1, 2026-12-15)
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

## Frozen TOST equivalence margins (measured MC noise floors, 2026-12-15)
soft 0.086 / lung 0.078 / bone 0.083 / interface 0.083 / hot 0.023 / low 0.084.
mvsv rel-err ~= 0.67x noise floor in all regions -> mvsv == MC within noise (pivot confirmed).
