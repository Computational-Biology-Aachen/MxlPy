# Profile-likelihood design (`design.PredictionWidth`, `design.ExpectedShrinkage`, #263) and profile-wise prediction sets (`identify.profile_wise_prediction`, #264)

**Status:** Accepted (2026-12-04), MxlPy #263 and #264
**Scope:** `design._profile`, `identify._profile_wise`, `plot.confidence_sets`, and the D2D `vplfrom2d` bullet (#216)

The API (names, signatures) is the type-checked skeleton of the 2026-11-30 API grill. This document records the
behaviour, numerics and defaults. They were decided in the work-todo grill on 2026-12-04 and amended after an
independent devil's-advocate review. The signature changes are marked.

## Prior art (research, 2026-12-04)

- **D2D PL2D** (`gen2d` / `score2d` / `findvalidationpoints` / `vplfrom2d`; Litwin, Timmer, Kreutz 2022):
  - Handles only one (observable, time) cell.
  - It enumerates about 20 outcomes along the cell's validation profile. They are deterministic and weighted by
    predictive confidence level, with a weak prior that closes flat VPLs.
  - It adds each outcome as a datum with σ, then refits and re-profiles the target parameter.
  - Score: the expected absolute CI width, averaged over α ≤ 0.95. Open intervals are clipped at the parameter
    bounds.
  - Cost: about 1000 fits per cell. There are no batches: selection is sequential and done by hand.
- **Steiert 2012** (DREAM6): maximum spread of the trajectories along profile paths. This is a prediction-width
  heuristic and ignores how the new data feeds back on the parameters.
- **pyPESTO / AMICI**: only validation significance, no profile-based design.

## Decisions

### `PredictionWidth`

- **The score is a ranking heuristic, not an information gain.**
  - Formula: Σ over the allocated cells (candidate, time, observable) with n > 0 replicates of
    ½·log(1 + n·s²/σ²).
    - s = (ci_upper − ci_lower) / (2·√χ²₁(α)).
    - σ = the cell's noise at the nominal prediction (the candidate's noise, otherwise `info.noise`).
  - Every gain is positive, and replicates have diminishing returns, so `batch`'s replicate step and the
    backward elimination still work.
  - For n = 1 it ranks the same as "widest relative to σ" (Steiert / D2D).
  - It adds up over cells, so it cannot see redundancy: adjacent times on one wide band are all chosen. This is
    the D2D heuristic and is documented as such. Goal-oriented, correlation-aware design is `ExpectedShrinkage`.
  - The docstring changes from "minus the summed widths", whose gain would favour the *narrowest* cell.
- **Band source:** one `identify.prediction_band(method="integrated")` per (candidate, observable) over the
  candidate's times.
  - This costs 2–4 fits per time instead of a full profile of about 100 fits per cell.
  - The bands an allocation is missing are computed in one parallel batch, with the inner `parallel=False`.
- **Open and failed cells:**
  - A side that stopped at `bound` or `max_steps` (non-finite CI) is a real signal of unbounded uncertainty. It
    gets s/σ capped at 1e3, so open cells rank first (Steiert) and tie with each other (ties go by cost and
    order).
  - A *failed* side gives a NaN gain, which `_key` ranks last. A fit failure must not rank first.
  - Implementation review (2026-12-04), two amendments:
    - A `bound` side of a *prediction* profile or band is finite: the most extreme reachable prediction
      (`PredictionProfile.ci`), e.g. a product that can't exceed its substrate (the notebook's P → S₀ at late
      times). It is a closed interval, not unbounded uncertainty, so only infinite sides (`max_steps`) get the cap.
      Capping `bound` would rank the saturated cells first.
    - A failed cell (and a candidate whose simulation failed) contributes 0 instead of NaN. NaN poisoned every
      comparison `score(base + a) − score(base)` once the scheduled or base allocation held a failed cell. With
      0, the cell still ranks last (`_key` puts gains ≤ 0 behind every positive one) and is never chosen.
    - An infinite side whose status says it crossed the threshold (`prediction_band` returned this at the end of
      a saturating band in the notebook) counts as failed, not capped: only infinite sides that stopped open
      (`max_steps`, `bound`) get the cap, else an inconsistent profile ranks first.
- **SIGNATURE: `targets` is removed.** A target that the allocation does not measure cannot change with the
  allocation, so it would contribute a constant and no gain. The planned helper `_target_predictions` becomes
  the Predictions of a candidate's cells.

### `ExpectedShrinkage` (`StochasticCriterion`)

- **Monte Carlo refit (user decision).** The alternatives were D2D-exact quadrature, which allows a single cell
  only and is incompatible with `batch`'s multi-cell allocations and replicates, and a no-refit profile-path
  approximation, which does not re-optimise the nuisance directions and so systematically overestimates the
  shrinkage.
- **Draws are made per target, from a defined measure.**
  - For each target t: n_draws parameter vectors from t's own profile (a `profile_likelihood` for a parameter
    name, a `prediction_profile` for a `Prediction`).
  - Weights: w_i ∝ exp(−δ_i)·Δx_i (trapezoid spacing in the target coordinate, log10 for a log-transformed
    parameter). This is the profile-likelihood confidence density of the target, with the nuisance parameters at
    their conditional optima.
  - Implementation note (2026-12-04): the grill wrote exp(−δ_i/2), which is right for δ on the deviance scale
    (−2 log LR). MxlPy's profile δ is the increase of the negative log-likelihood (threshold χ²/2), so the
    likelihood ratio is exp(−δ).
  - The spacing factor removes the bias from step density. Pooling the profiles of different targets would have
    weighted by step density as well, so it is dropped.
- **Common random numbers:**
  - The θ draws depend only on (seed, target, draw) and the cached profile.
  - The noise z of a cell comes from `default_rng([seed, draw, stable hash of (candidate, time, observable)])`.
    So a shared cell gets the same realisation in every allocation, and the noise is σ/√n·z.
  - The mean of the per-draw differences equals the difference of the means, so gains are paired.
  - `seed=None` draws a seed in `__post_init__`, which makes the result independent of the call order.
- **Score: the expected log width ratio.**
  - Per target and draw: log(w_before / w_after), not clipped. Score = mean over targets and draws; se = std
    over draws / √(n_draws·targets).
  - The earlier clipped 1 − w_after/w_before was biased: draws whose refit widened the CI became 0. It was a step
    function on identifiability events, and inf/inf was undefined.
- **Widths are always finite.**
  - A side that stopped at `bound` is closed at the parameter bound reached (as D2D does).
  - A side that stopped at `max_steps`, or open for another reason, is closed at the most extreme profile point
    with δ ≤ threshold. That is a lower bound of the width.
  - A failed refit or profile in a draw contributes 0 (no information) and is counted in a warning.
- **SIGNATURE: `targets` is required** (no `None` default). The criterion is goal-oriented, and "all fitted
  parameters" multiplied the cost by p.
- **Cost:** n_draws × targets × (refit + profile) fits per allocation. The docs point to small pools,
  `batch(prefilter=(PredictionWidth(...), n))` and `next_experiment(select_samples=False)`. Backward elimination
  over many cells is prohibitive.
- `n_draws=10` (the issue said 5): a paired difference of 10 resolves only large differences, and the docs say so.

### Both criteria

- **A likelihood is required:** `is_likelihood(condition_losses(data, loss_fn))` in `__post_init__`, as in
  `RobustMaxMin`. The thresholds come from α.
- **SIGNATURE (additive, implementation): an `alpha` field** (default 0.95, checked like `RobustMaxMin`'s), the
  α of the thresholds and of the χ²₁(α) in `PredictionWidth`'s half width.
- **Both reject a single data set with settings** (y0, protocol, parameters, local, scenario; found in
  implementation). In the identify calls, predictions inherit the settings of the only data set, while the
  design's predictions (`design.information` is data-free) don't, and for `ExpectedShrinkage` the inheritance
  would stop once the outcome conditions are added for the refits, so bands, targets and simulated candidates
  would change meaning. Settings belong in the model then, or the data has several sets.
- **SIGNATURE (additive): `bounds`, `prior`, `penalty`, `transform` fields**, passed through to the
  identify calls.
  - Without them the criterion profiles a different problem than the one the user fitted. Fit bounds or a prior
    close intervals that would otherwise rank as open.
  - Follow-up (TODO §11): the same fields for `RobustMaxMin`.
- **Single model, single sample**, checked at the first `score` call before any profile is computed. Also
  rejected: per-sample views (`Expected(...)`, or a prefilter that wraps the criterion over several samples),
  which would recompute the same profiles at the same optimum once per sample (implementation review).
  `prediction_profile` refits to the optimum first, so profiling at several posterior samples would be
  redundant.
- **Cache in `info._cache`** (the `RobustMaxMin` pattern, keyed by the criterion identity), not on the criterion.
  - A new fit gives a new `CandidateInformation`, and so a fresh cache: the sequential-design rounds of the
    notebook cannot reuse stale bands.
  - Keys inside one info: (model, candidate name, observable) for bands; the allocation signature for
    `ExpectedShrinkage`.
  - The private `PredictionWidth._cache` field is removed.

### vplfrom2d (#216)

The bullet is *approximated* by `ExpectedShrinkage` with single-cell candidates and a parameter or `Prediction`
target. It differs from D2D in two ways: outcomes are Monte Carlo draws over the target's profile confidence
density instead of a quadrature over the cell's validation profile, and the score is a log width ratio instead
of an absolute width. No separate function.

### Profile-wise prediction sets (#264)

- **SIGNATURE: the default changes from `method="boundary"` to `"slices"`.**
  - `"boundary"` uses the slice end points with `threshold` status (the contour points). `"slices"` uses all
    computed region points, interior included.
  - Both are inner approximations of the profile-wise set: the image of finitely many region points. Slices are
    a superset of the boundary points, so they are never narrower and cost no extra fits.
  - No contour tracer is implemented.
- The band includes the optimum's prediction.
  - Named targets are evaluated at `time_points` (None means the steady state).
  - `Prediction` targets use their own settings and time.
- **`parameter_set`** holds the boundary points with a `pair` column and an `open` flag.
  - A side that stopped at `max_steps` or `failed` is flagged `open` and counted in a warning. The grill had
    `bound` closed by the fit bounds; `profile_wise_prediction` takes no fit bounds, so `bound` is the end of the
    profiled range (unbounded) and is flagged `open` too (implementation review). Follow-up (TODO §11):
    `bounds` / `prior` / `transform` pass-through for `profile_wise_prediction`, then `bound` is closed again.
  - The band stays finite, and the docs call it an inner approximation on open directions.
- The union over pairs of pairwise χ²₂ sets has no simultaneous coverage. This is documented as approximate
  (Simpson & Maclaren 2023).
- **`plot.confidence_sets`**: one panel per pair. Each round's boundary points are drawn in that round's colour
  (open points hollow), with a legend and axis labels. A pair missing from a round is left out of that round.

### Notebook

Step 3 gets a profile-based design (`PredictionWidth` with a prefilter). Step 5 gets the confidence sets before
and after (`plot.confidence_sets`).

## Devil's advocate (2026-12-04): critiques and resolutions

1. **CRN does not make differences between allocations low-variance:** folded in. The draws are allocation
   independent and the noise is keyed per cell, so gains are paired. The limit of n_draws=10 is documented. A
   separate `gain_se` column was not added.
2. **Pooled profile points are not a defined distribution:** folded in. Draws are now per target, with
   Δx-corrected weights (the profile confidence density). The measure is documented.
3. **The clipped 1 − ratio is biased and discontinuous, and inf/inf is undefined:** folded in. The score is now
   the unclipped log width ratio, with always-finite widths closed at bounds or at the explored extent.
4. **`PredictionWidth` adds up over cells and ignores redundancy, and "information gain" is misleading:** the
   docstring now calls it a ranking heuristic (D2D); kept by user decision. The proposal to evaluate σ at the
   CI extreme for relative noise was not adopted: σ at the nominal value matches the FIM criteria.
5. **The 1e3 cap decides the ranking, and failures would rank first:** failed sides are now NaN and rank last.
   The cap for `bound`/`max_steps` is kept (open means rank first, Steiert).
6. **No bounds/prior pass-through means profiling the wrong problem:** folded in as additive fields.
7. **Cache keys go stale across rounds:** folded in. The cache lives in `info._cache`, and the seed is fixed in
   `__post_init__`.
8. **Check single model and sample up front:** folded in, at the first score call before any profiles.
9. **The `"slices"` default is fragile:** rejected. Slices are a superset of the boundary points and so never
   narrower. Both are documented as inner approximations.
10. **Open sides contaminate the union:** folded in as the `open` flag in `parameter_set`, a warning and hollow
    plot markers.
11. **Dropping `targets` is a skeleton break:** accepted (pre-1.0). The skeleton, TODO and notebook are updated.
12. **n_draws=10 is too small, and the cost blows up in backward elimination:** the cost is documented and
    `select_samples=False` recommended. No automatic guard.
13. **`targets=None` means all parameters, a cost multiplier:** folded in (`targets` required).
14. **"vplfrom2d covered" is overstated:** reworded to "approximated by", with the differences listed.
