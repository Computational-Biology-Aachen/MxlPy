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
From #270 (2026-12-07, design/_continuous.py): `Free(value, bounds)` validates itself; a list value only in `times`
(y0 / parameters / protocol cells take scalars, pinned by a test). `_free_variables(c)` = `_free_paths(c)`:
(path, Free) in the order times, `y0.<k>`, `parameters.<k>`, `protocol.<col>[<row>]`; `_with_values(c, values)`
takes natural values in that order (a times block contiguous) and rebuilds the candidate via `replace` (all checks
re-run), setting `_crn_times` = the template's start times: cell noise is keyed by time index through
`_cell_hashes(candidate, times, observables)` (use it, not `_cell_hash(cand, float(t), obs)`). Scaled box:
`_blocks(c)` (`_Block.values / unit / jacobian`; stick-breaking times, log10 for lo > 0 and hi/lo >= 100).
`information` / `batch` / `to_condition` / `Allocation.whole` / `_axes` raise on Free (`_candidate._require_fixed`);
`fit.Setting` / `fit.Condition` reject Free. `train_policy`'s skeleton now pulls back through
`_times(_with_values(candidate, _start_values(candidate)))`.
"""
