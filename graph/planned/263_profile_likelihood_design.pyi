"""Profile-likelihood based designs (frequentist, valid for non-identifiable models).

Issue: 263
Title: oed_profile_likelihood_design
Blocked-by: 260

The API is skeleton code in src/mxlpy (`graph.py query planned '#263'`).

Grill decisions (2026-12-04; full rationale + devil's advocate in docs/design/profile-design.md):
- PredictionWidth.score = Σ over allocated cells (cand, time, obs) with n>0 of ½·log(1 + n·s²/σ²),
  s = (ci_upper − ci_lower)/(2·√χ²₁(α)), σ = cell noise at the nominal prediction (candidate noise, else
  info.noise). Documented as a ranking heuristic (D2D/Steiert), additive, ignores redundancy. Fix the docstring
  ("minus the summed widths" would pick the narrowest cell).
- Bands: identify.prediction_band(method="integrated") per (candidate, observable) over the candidate times;
  missing bands of an allocation in one parallelise batch (inner parallel=False).
- Non-finite side at bound / max_steps → s/σ capped at 1e3 (open ranks first); failed side → NaN gain (ranks
  last via _key).
- SIGNATURE: PredictionWidth drops `targets`; _target_predictions(candidate) → Predictions of its cells.
- ExpectedShrinkage (user decision: Monte Carlo refit): per target t, n_draws θ from t's own profile
  (profile_likelihood for names, prediction_profile for Predictions), weights ∝ exp(−δ/2)·Δx (trapezoid);
  simulate every allocated cell, noise σ/√n·z with z from default_rng([seed, draw, stable hash(cand, time,
  obs)]) (CRN across allocations); refit data + outcomes (fit conditions in the candidate's settings/noise);
  re-profile t. Per draw log(w_before/w_after), unclipped; score = mean, se = std/√(n_draws·targets).
  seed None → drawn in __post_init__. n_draws stays 10.
- Widths always finite: bound side closed at the bound reached, max_steps/other open side at the most extreme
  profile point with δ ≤ threshold; a failed refit/profile in a draw contributes 0 + counted warning.
- SIGNATURE: ExpectedShrinkage.targets required (no None default). Names = parameters, Prediction = predictions;
  drop "2D profiles for parameter targets" wording.
- Both: likelihood required (is_likelihood(condition_losses(data, loss_fn)) in __post_init__, like
  RobustMaxMin). SIGNATURE (additive): fields bounds, prior, penalty, transform passed to the identify calls.
  Single model + single sample, checked at the first score call before any profile.
- Cache in info._cache keyed by criterion identity (RobustMaxMin pattern): bands per (model, candidate,
  observable); ExpectedShrinkage per allocation signature (+ before-profiles per target). Remove the private
  PredictionWidth._cache field.
- Docs: cost n_draws × targets × (refit + profile) per allocation → small pools, batch(prefilter=(PredictionWidth,
  n)), next_experiment(select_samples=False).
Fold-ins:
- #264 profile_wise_prediction + plot.confidence_sets (Closes #264, own commits):
  SIGNATURE: method default "boundary" → "slices" ("boundary" = slice end points with threshold status; "slices"
  = all region points; both inner approximations, no contour tracer). Band includes the optimum; names at
  time_points (None → steady state), Prediction targets with their own settings/time. parameter_set = boundary
  points + `pair` + `open` (max_steps/failed sides; bound is closed) with a counted warning. Union over pairs
  documented as approximate (no simultaneous coverage). confidence_sets: panel per pair, rounds coloured, open
  points hollow, legend + axis labels, missing pairs skipped. Add a _flow_* check / real test.
- vplfrom2d (#216 bullet) — approximated by ExpectedShrinkage with single-cell candidates (differences: MC over
  the target's profile density vs D2D VPL quadrature; log ratio vs absolute width). No function; delete bullet.
Devil's advocate: 14 points; folded in per-target Δx-weighted draws, unclipped log ratio, finite widths, failed
→ NaN, bounds/prior fields, info._cache, required targets, open flag. Rejected: "slices" default fragile (it is a
superset), σ at CI extremes. Kept by user decision: additive heuristic for PredictionWidth.
Follow-up (TODO §11): bounds/prior/penalty/transform for RobustMaxMin.
Start here:
- src/mxlpy/design/_profile.py:31 — PredictionWidth: drop targets/_cache, add fields, __post_init__, score.
- src/mxlpy/design/_profile.py:122 — _target_predictions(candidate): cell Predictions in candidate settings.
- src/mxlpy/design/_profile.py:129 — _profile → bands per (candidate, observable) cached in info._cache.
- src/mxlpy/design/_profile.py:75 — ExpectedShrinkage: required targets, seed, score_se, _simulate_outcomes.
- src/mxlpy/identify/_profile_wise.py:53 — profile_wise_prediction, _pair_boundary, _boundary_predictions.
- src/mxlpy/plot.py:2745 — confidence_sets.
- Dependents to keep working: tests/test_planned_api.py _flow_criteria (:78), _flow_stochastic (:103);
  #266 shares the StochasticCriterion/CRN pattern; #270 Free candidates (reject in _target_predictions).
- Files to read: design/_criteria.py:35-82, 250-262; design/_information.py:109-212, 250-350, 802-816,
  878-895; design/_select.py:566-610 (_apply_prefilter, _key); design/_discrimination.py:287-345
  (RobustMaxMin); identify/_prediction.py:123-208, 317-360, 578-600, 661-800, 804+, 1090+;
  identify/_profile2d.py:59-140, 478+; fit/_problem.py:97; docs/optimal-experimental-design.ipynb steps 3, 5;
  misc/mxlpy-research/features/accepted/{oed_profile_likelihood_design,profile_wise_prediction_sets}.md.
"""
