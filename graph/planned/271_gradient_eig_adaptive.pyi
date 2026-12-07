"""Stochastic-gradient EIG bounds (PCE / ACE) and deep adaptive design (experimental).

Issue: 271
Title: oed_gradient_eig_adaptive
Blocked-by: 260, 266, 270, 256

The API is skeleton code in src/mxlpy (`graph.py query planned '#271'`).
From #266 (2026-12-05, docs/design/bayesian-design.md): NMC baseline = `Eig` (leave-one-out with
duplicate-row exclusion, `saturated` flag at log ESS of distinct rows). CRN conventions: outer indices
`default_rng([seed, 0])`, cell noise `default_rng([seed, 1, _cell_hash(cand, t, obs)]).standard_normal(n_outer)`
(`_cell_hash` in design/_information.py); `Design.table` `tied` uses `_outer_terms` for paired SEs.
From #269 (2026-12-07, docs/design/misspecification-design.md): `CorrectionDetection` scores read only the
allocation's cells (`_aligned`) and the cached rows, no fixed candidate fields; the correction-free reference is
`CandidateInformation._reference_predictions(model, sample, candidate, blocks)` (cached, raises
`_SimulationFailedError`). Network weights are always linear in `design.information` /
`identify.fisher_information` (BREAKING). `batch` skips its vague ridge for `CorrectionDetection` (`_select._needs_ridge`).
"""
