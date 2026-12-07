"""Continuous designs: sampling times, input-function parameters and initial values.

Issue: 270
Title: oed_continuous_design
Blocked-by: 260, 221

The API is skeleton code in src/mxlpy (`graph.py query planned '#270'`).
From #266 (2026-12-05, docs/design/bayesian-design.md): `Eig` / `ModelEig` / `PredictiveDivergence` are
deterministic for a fixed `seed` (fixed in `__post_init__`), `score_se` gives (value, MC se), per-outer-draw terms
via private `_outer_terms` (stratified: list of (weight, terms)). Fractional replicates are allowed; the score is
smooth in n only without detection limits (Tobit clipping).
From #269 (2026-12-07, docs/design/misspecification-design.md): `CorrectionDetection` scores read only the
allocation's cells (`_aligned`) and the cached rows, no fixed candidate fields; the correction-free reference is
`CandidateInformation._reference_predictions(model, sample, candidate, blocks)` (cached, raises
`_SimulationFailedError`). Network weights are always linear in `design.information` /
`identify.fisher_information` (BREAKING). `batch` skips its vague ridge for `CorrectionDetection` (`_select._needs_ridge`).
"""
