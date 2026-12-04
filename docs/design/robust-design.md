# Robust / pseudo-Bayesian design criteria (`design.Expected`, `design.SigmaPoints`, #262)

**Status:** Accepted (2026-12-04), MxlPy #262
**Scope:** `design.Expected`, `design.SigmaPoints`, per-sample views of `CandidateInformation`, `batch(prefilter=)`
with sample-wise criteria, the vague ridge over several parameter samples

The API (names, signatures) is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour,
numerics and defaults, decided in a user grill on 2026-12-04 and amended after an independent devil's-advocate
review.

## Decisions

- **`aggregate="mean"` (default) or a float; no `"mean_log"`.** `DOptimal.score` is already log det, so the mean
  of D-scores is PopED's API criterion E[log det F] (scale-robust, the usual choice). A log of AOptimal / EOptimal
  / ModifiedE scores (≤ 0) is meaningless, and E[det F] (PopED ED) is dominated by outlier samples.
- **A float q is the lower-tail CVaR**: the weighted mean of the worst q of the probability mass (fractional
  weight at the boundary sample). q = 0 is the worst case (min over positive-weight samples), q = 1 is the mean.
- **Bad values:** weight-0 samples are skipped (no 0·(−∞) = NaN), NaN counts as −∞, and −∞ propagates: a design
  uninformative at a plausible parameter set is bad.
- **Only local criteria can be wrapped**: `uses_samples` criteria (`Expected`, #266 EIG) raise `TypeError`.
- **Per-sample views share the cache.** `_at_sample` views translate their sample 0 to the parent's row i and
  share the prediction / Jacobian / raw / target-Jacobian caches and `failed` by reference; views are cached per
  sample. After `prefetch` a score call is FIM algebra only. `_view` (new parameter values, `RobustMaxMin`)
  composes with the translation.
- **Rivals** pair sample i of every model with the product of their weights: a self-normalised importance
  estimate of the product measure, valid when the sample sets are drawn independently per model. One-sample
  models are broadcast; otherwise counts must match (no silent truncation, which drops posterior mass).
- **`SigmaPoints`**: units from the FIM's `log_parameters`, or the explicit `log=` names for a covariance
  DataFrame; symmetric eigendecomposition square root (singular covariances work); centre first (the design's
  log/linear units are decided at sample 0); `kappa ≥ 0` so no weight is negative; a rank-deficient FIM warns.
- **Prefilter:** a local prefilter criterion over several samples is wrapped in `Expected(cheap, "mean")`; the
  Jacobians at every sample are already prefetched for the main criterion.
- **Vague ridge:** checked at every positive-weight sample; τ = 1e-6 × weighted median over samples of
  λ_max(prior + scheduled + all candidates), one τ for all samples (the prior is a fixed belief).
- **Out of scope:** thinning (`max_samples`), ESS warnings (#265), a spread column in `Design` (#266).

## Devil's-advocate review

Folded in:

- *Inverse-CDF quantile is piecewise constant* (q = 0: a candidate that improves every sample but the worst has
  gain 0, so greedy stalls; #270 gets no gradient). → CVaR (user choice over interpolation / keeping it).
- *"log10 where the centre is > 0" makes covariance units data-dependent*; most user covariances are linear. →
  explicit `log=` keyword (user choice over "DataFrame is always linear").
- *τ from the max over samples*: one extreme sample makes the ridge non-vague at typical samples. → weighted
  median (user choice).
- *Views and failures / target Jacobians*: `failed` and `_targets` must be shared too (else #263's target
  Jacobians recompute per score, and failures found lazily stay in the view); `_view` on a sample view must
  compose with the translation.
- *Positional rival pairing* is only a product-measure estimate for independently drawn sample sets → documented.

Rejected:

- *−∞ in greedy gains* (−∞ − (−∞) = NaN, ties at +∞): for one model the per-sample ridge makes every sample
  finite; for rivals the behaviour is the same as for local discrimination designs.
- *Raise on a rank-deficient FIM*: the user chose a warning that names the remedy.
- *Cyclic / random pairing of unequal rival counts*: over-represents some samples; resampling upstream is explicit.
- *Auto-wrapping the prefilter defeats "cheap"*: the Jacobians are prefetched for the main criterion anyway; the
  prefilter only saves main-criterion evaluations.
- *kappa = 0 wastes the zero-weight centre*: it is one of 2p+1 simulations and fixes the units.
