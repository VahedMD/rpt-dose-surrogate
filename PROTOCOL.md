# PROTOCOL v0.1 (pre-registration stub — freeze before training)
Aims/Hypotheses: H1.1 interface error reduction >=50% vs het-DVK; H1.2 organ/lesion bias <=3%
(95% CI upper <=5%), energy violation <1%; H1.3 inference <=1s/volume (T4/P100);
H2.1 PICP 95+/-2% after conformal; H2.2 OOD AUROC >=0.85; H2.3 aleatoric/epistemic separable.
Unit of analysis: phantom (synthetic) / patient (SNMMI n=2, descriptive). Splits by phantom ID.
Metrics: voxel rel-error/DTA, gamma 3%/3mm & 2%/2mm, DVH Dmean/D70/D90/Dmax, interface-stratified,
energy residual, PICP/MPIW/CWC, OOD AUROC/AUPRC, runtime. MC noise floor from dose_uncertainty.
Stats: paired bootstrap over phantoms, Wilcoxon, TOST equivalence, Holm multiplicity.
Gates: G1(M3) accuracy/runtime; G2(M5) UQ; G3(M6) Phase B re-scope. TODO: freeze exact margins.
