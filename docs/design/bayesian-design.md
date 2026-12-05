# Bayesian OED (`design.Eig`, `design.ModelEig`, `design.PredictiveDivergence`, #266)

**Status:** Accepted (2026-12-05), MxlPy #266
**Scope:** `design.Eig`, `design.ModelEig`, `design.PredictiveDivergence`, `CandidateInformation.target_predictions`,
the `se` / `tied` / `saturated` columns of `Design.table`, rival models with posteriors in `design.information` /
`batch` / `next_experiment` / `discriminate`

The API is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour, numerics and defaults
decided in the grill of 2026-12-05, amended after an independent devil's-advocate review. The binding list is in
the #266 commit bodies.

## Setting

S weighted parameter samples per model (typically an `SmcResult`, N ≈ 300, with exact duplicates after
resampling), one cached simulation per sample and candidate. The likelihood of a simulated outcome is analytic, so
no estimator needs extra simulations.

## Decisions

- **Outcomes**: the mean of n replicates of a cell, ŷ + σ(ŷ)/√n · z, with σ of each sample's own prediction
  (relative noise → θ-dependent σ) and the candidate's noise if it has one. Fractional n is allowed (relaxed
  designs), n = 0 drops the cell. Outside a detection limit the outcome is censored at the limit; the likelihood
  of a censored cell is the normal tail mass (Tobit, as in the fit). The score is smooth in fractional n only
  without limits (#270).
- **Common random numbers**: `seed=None` is fixed to a random 63-bit int in `__post_init__` and shows in the repr.
  Outer sample indices from `default_rng([seed, 0])`, the noise of a cell from
  `default_rng([seed, 1, cell hash]).standard_normal(n_outer)` (one vector per cell, so adding a cell doesn't
  reshuffle the others). The model-axis criteria add a stable hash of the model name to both streams (one stratum
  per model). `_cell_hash` is shared with `ExpectedShrinkage`, whose own `[seed, 1, draw, hash]` stream is
  unchanged.
- **Outer draws**: n_outer iid multinomial draws from the weighted cloud, terms averaged unweighted.
- **Inner, leave-one-out** (not PCE): the inner sum leaves out every sample whose parameter row equals the outer
  draw's (SMC duplicates would otherwise put the own term back), weights renormalised over the rest; if nothing
  with weight is left, a `ValueError` names the degenerate cloud. `n_inner` < S: a CRN-fixed subset
  (`[seed, 2]`). `reuse=False`: a disjoint split, inner = fixed subset, outer resampled from the rest (needs
  n_inner < S). A model whose samples are a single distinct row (a point estimate) keeps its own sample in the
  model-axis criteria: its predictive density is exact.
- **Estimate**: nats; se = std of the outer terms / √n_outer (outer draws only: a fixed inner subset adds an error
  it doesn't include); no clipping, no bias correction (NMC with LOO is biased upwards, O(1/M)).
- **Saturation**: an `Eig` estimate ≥ log(inner ESS) (weights summed per distinct row, as leave-one-out drops
  every copy) is flagged in `Design.table["saturated"]`, with one warning
  per table (the cloud is too small to resolve the design: increase the SMC N). Chosen over PCE, whose bound
  saturates at log(M + 1) for every informative design.
- **Goal-oriented `Eig(target=...)`**: Gaussian in z. Per outer draw the samples are reweighted by the likelihood
  (own row left out), EIG_z = ½[log det Cov_prior(z) − mean_n log det Cov_n(z)], several targets jointly, ridge
  10⁻⁹ × the prior variances. Exact for linear-Gaussian models, not a consistent EIG for multimodal z; warns if the
  median reweighted ESS falls below 5 per dimension + 1.
- **Removed** (pre-release): `Eig.estimator` / the Laplace-IS estimator (needs a MAP solve and fresh simulations
  per outer draw; a linearised version is `DOptimal` with a prior).
- **`ModelEig`**: predictive mixture over all models' samples weighted p(m) w_s, stratified outer draws (n_outer
  per model with positive weight, terms weighted by p(m)), zero-weight models skipped, fewer than two → error.
  Model probabilities are `info.model_weights`; pass `select.posterior_probabilities` of comparably updated SMC
  results (Akaike weights are not Bayesian model probabilities).
- **`PredictiveDivergence`**: the analytic-mixture Jensen–Shannon divergence by MC instead of Vanlier's k-NN
  estimate (`k` dropped, `n_outer` added), π = (w_a, w_b)/(w_a + w_b), so for two models `pair` equals `ModelEig`;
  the score is Σ w_a w_b pair (not I(y; m) for more than two models); `pair` needs positive weights; se from the joint per-model terms (pairs
  sharing a model are correlated).
- **Ties**: `tied` in `Design.table` for stochastic criteria, |Δ| ≤ 2 se_Δ against the chosen candidate. se_Δ is
  that of the paired per-draw differences for criteria with per-draw terms (the Bayesian ones), else
  √(se² + se_best²). `next_experiment` warns once if the chosen candidate is tied.
- **Rival posteriors** (user, 2026-12-05): a rival mapping takes `(model, fit.Posterior)` as well as
  `(model, fit.Fit)`, so each model's predictive is its posterior cloud.

## Notes

- Each score is numpy on cached predictions (O(n_outer × S × cells)); results, noise vectors and per-candidate
  prediction arrays are cached in the `CandidateInformation`, per criterion.
- The private per-draw terms are `_outer_terms` (`DiscriminationCriterion._terms` already names the weighted pair
  terms).
