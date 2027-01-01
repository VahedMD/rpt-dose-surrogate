# Release notes
`paper_results.json` is the single authoritative results artifact for P1. It recomputes all
metrics for all five methods on all four evaluation sets (A p023-p025, B p026-p028,
C p060-p062, D p070-p089) using the frozen Path B calibration (`spec_pathB.json`).

It SUPERSEDES the per-notebook intermediate files produced during development
(`g1_eval_v060.json`, `g1_confirm.json`, `final_results.json`, `final_results_pathB.json`,
`rm_test_results.json`, `h3_error_conditional.json`). Those were session-local Kaggle
working-directory outputs and are not all retained; no information is lost, because every
number in them is recomputed in `paper_results.json` from the released code and anchors.

Raw Monte Carlo maps are not redistributed (size); all anchors are regenerable from the
released code with the recorded seeds and primaries.
