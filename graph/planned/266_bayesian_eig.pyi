"""Bayesian OED: nested-MC EIG, model-index EIG and predictive divergence.

Issue: 266
Title: oed_bayesian_eig
Blocked-by: 260, 261, 265

The API is skeleton code in src/mxlpy (`graph.py query planned '#266'`).

Grill decisions (2026-12-05):
- Setting: S weighted parameter samples per model (SMC, N~300, exact duplicates after resampling), one cached
  simulation per sample and candidate; likelihoods are analytic, so no estimator may need extra simulations.
- CRN (all three criteria): `__post_init__` fixes `seed=None` to a random 63-bit int (as ExpectedShrinkage) and
  the seed shows in repr. Outer indices from `default_rng([seed, 0])`; noise of a cell from
  `default_rng([seed, 1, _cell_hash(cand, t, obs)]).standard_normal(n_outer)` (one vector per cell over all
  outer draws, so adding a sample never reshuffles other cells). Only `_cell_hash` moves to `_information.py`
  as a shared helper; ExpectedShrinkage keeps its own `[seed, 1, draw, hash]` stream (its results must not
  shift). Noise vectors are cached per criterion, bounded to the candidates of the `info` they were made for.
- Outer draws: n_outer indices drawn multinomially (iid) from the weighted cloud; terms are averaged
  UNweighted (the weights are in the resampling); each outer draw has its own noise draw.
- Inner (user: leave-one-out, not PCE): `reuse=True` -> the whole weighted cloud minus every sample whose
  parameter row is identical to theta_n (row hash; SMC duplicates would otherwise leak the own term back),
  weights renormalised over the rest; `n_inner < S` -> a CRN-fixed subset (`[seed, 2]`), same exclusion.
  Guard: nothing left / w_n ~ 1 -> ValueError naming the degenerate cloud. `reuse=False` -> disjoint split:
  inner = fixed subset of n_inner, outer resampled from the rest; ValueError if n_inner >= S.
- Likelihood: Gaussian, sigma(y_hat_s) of each inner sample (relative noise -> theta-dependent sigma), candidate
  noise override (`info.noise if c.noise is None else as_noise(c.noise)`), n replicates -> mean of n with
  sigma/sqrt(n), fractional n allowed (relaxed designs), n = 0 drops the cell; detection limits -> Tobit
  (outcome censored at the limit, censored-cell likelihood = normal tail mass; censoring of the mean of n is
  inherited from `_simulate_outcomes`). log-sum-exp throughout. Documented: the score is smooth in fractional n
  only without limits (#270).
- One shared private routine computes the log predictive (mixture) densities; Eig, ModelEig and
  PredictiveDivergence all use it (same replicates / censoring / exclusion handling).
- Output in nats; se = std of the outer terms / sqrt(n_outer); no clipping of negative values, no bias
  correction (NMC with LOO is upward biased, O(1/M); documented).
- Saturation (user, after devil's advocate): keep LOO; when an estimate >= log(inner ESS) the table flags it
  (`saturated` column) and one warning per table says the parameter cloud is too small to resolve the design
  (increase the SMC N). Test: a design with true EIG > log S.
- target=Prediction (user: Gaussian-in-z): z_s from the new `CandidateInformation.target_predictions` (fold-in);
  per outer y_n reweight the cloud w_s ~ w_s p(y_n|theta_s); EIG_z = 1/2 [log det Cov_prior(z) - mean_n log det
  Cov_n(z)]; several targets -> joint z; ridge relative to Cov_prior(z) (documented); warning when the
  reweighted ESS of the outer draws gets small. Docstring: a Gaussian approximation of the target posterior,
  exact for linear-Gaussian models, not a consistent EIG for multimodal z.
- SIGNATURE / BREAKING (unreleased, user): remove `Eig.estimator` and `_laplace_is_eig` (Beck-2018 Laplace IS
  needs a MAP solve + fresh simulations per outer draw; a linearised version duplicates DOptimal + prior).
- ModelEig: `requires={"predictions"}` (fold-in); predictive mixture over all models' samples weighted
  p(m) w_s; stratified outer: n_outer draws per model with positive weight, terms weighted by p(m); own-row
  exclusion as above; zero-weight models skipped; < 2 positive-weight models -> ValueError like `_terms`.
  Posterior predictives with `info.model_weights`; docs: pass `select.posterior_probabilities` of comparably
  updated SMC results, Akaike defaults are not Bayesian model probabilities.
- SIGNATURE (user: analytic mixture JS instead of Vanlier k-NN): PredictiveDivergence drops `k`, gains
  `n_outer: int = 500`; `requires={"predictions"}` (fold-in); `pair` = Jensen-Shannon divergence of the two
  Gaussian-mixture predictives by MC with weights pi = (w_a, w_b)/(w_a + w_b) (so for two models it equals
  ModelEig at any weights), nats, <= log 2; `_knn_js_divergence` replaced by a mixture-JS helper; score =
  inherited sum w_a w_b pair; se from the per-pair terms (pairs sharing a model are correlated: computed from
  the joint terms, not by independent propagation). Docs: the pair sum is not I(y; m) for > 2 models.
- Ties (spec): Design.table gets a `tied` column for stochastic criteria: the paired-difference SE against the
  best candidate (per-outer terms are shared under CRN; the criteria expose them via a private `_terms`),
  |delta| < 2 se_delta; `next_experiment` warns once if the chosen candidate is tied.
- Batch: greedy on the joint EIG of the allocation, no k <= 3 limit (saturation flag covers large batches);
  select_samples: no special handling (numpy on cached predictions).
Fold-ins:
- target_predictions helper: `CandidateInformation.target_predictions(target, sample, model_name)` -> target
  values per sample, one simulation per sample, cached like `target_jacobian`.
- requires fix: ModelEig / PredictiveDivergence override `requires = frozenset({"predictions"})`.
Devil's advocate: folded in duplicate-row exclusion, unweighted multinomial outer terms, paired-difference tie
rule, ExpectedShrinkage stream untouched, Tobit non-smoothness documented, pi-weighted pair JS + shared
mixture routine, relative ridge + ESS warning + honest docstring for Gaussian-in-z, extra tests. Tradeoff
decided by the user: LOO overshoot vs PCE saturation -> LOO + `saturated` flag/warning.
Tests (beyond `_flow_*` -> real tests): linear-Gaussian analytic EIG (within bias + 3 se); Gaussian-in-z exact on
a linear model; EIG > log S -> saturated; cloud with ~37% duplicate rows; finite-difference smoothness in
fractional n without limits; SE vs seed-to-seed std; ModelEig == PredictiveDivergence for two models with
weights != 1/2, both <= log 2; agreement with the Laplace EIG (DOptimal + prior) near-Gaussian. Notebook §5/§6:
Eig and ModelEig sections.
Start here:
- src/mxlpy/design/_bayesian.py — fill every body; drop `estimator`/`k`, add PredictiveDivergence.n_outer,
  `requires` overrides, private `_terms` per criterion, the shared log-mixture routine.
- src/mxlpy/design/_information.py — `_cell_hash` (moved from _profile.py:752) and `target_predictions` (next to
  target_jacobian :411); `predictions` :330, `_aligned` :88, `_sample_axis`/`_model_weights` :~693-750.
- src/mxlpy/design/_select.py :905-960 — `tied` / `saturated` columns; next_experiment tie warning.
- Dependents to keep working: tests/test_planned_api.py `_flow_criteria` (:70), `_flow_stochastic` (:95),
  `_flow_parameter_design` (:105), `_flow_discrimination` (:134); #271 (NMC baseline, CRN conventions), #270
  (score_se, determinism), #269 (model_weights into ModelEig).
- Files to read: design/_profile.py :160-260, :740-825 (CRN template); design/_discrimination.py :60-160,
  :400-420; design/_criteria.py :41-82; design/_robust.py :31-120, :297; fit/losses.py :77-290 (Noise,
  Tobit); select/_bayes.py :41; docs/design/{smc,profile,robust}-design.md;
  misc/mxlpy-research/features/accepted/oed_bayesian_eig.md; docs/optimal-experimental-design.ipynb.
"""
