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

## Gradient-based bound and adaptive policies (`design.Pce`, `design.train_policy`, #271, experimental)

**Status:** Accepted (2026-12-07, decisions made unsupervised by `/work-todo-plan auto`), MxlPy #271.

- **`Pce`**: the prior contrastive estimation bound of Foster et al. (2020), with the weighted cloud as prior. Outer
  draws θ0_n and outcomes as in `Eig` (CRN `[seed, 0]` / `[seed, 1, cell hash]`, censoring at limits); L
  contrastive samples drawn **independently per outer draw** (multinomially by weight, `[seed, 3]`), so the per-draw
  terms, `se` and the paired `tied` of `Design.table` include the contrastive sets' variance. term_n = log p(y_n|θ0_n)
  − log[(p(y_n|θ0_n) + Σ_l p(y_n|θ_nl))/(L+1)] ≤ log(L+1). `seed=None` is fixed in `__post_init__`; a single distinct
  parameter row raises. `saturated`: value ≥ min(log(L+1) − log 2, log ESS of the distinct rows), a heuristic margin.
- **Cloud caveat**: on a cached cloud, `Pce` is a downward-biased (lower bound), cheaper (L ≪ N) relative of `Eig`.
  Its point is the analytic design gradient and sampled priors (`train_policy`).
- **No `Ace`** (removed from the planned API): ACE needs a prior density p(θ) and a proposal q(θ|y); an SMC cloud has
  no prior density, and on a finite cloud the exact index posterior costs the same O(N) as `Eig`'s marginal.
- **`optimise` + `Pce`**: sample-average approximation, fixed CRN and the existing L-BFGS-B (no Adam in
  `optimise`). The gradient (`_pce_gradient`) is the chain rule of every term through ŷ(θ, d) of every sample used
  (outer and contrastive), with the pathwise dy/dŷ = 1 + dσ/dŷ·z of uncensored outcomes and σ(ŷ) of
  prediction-dependent noise in every density; censored outcomes stay at the limit (the boundary term is ignored).
  dŷ/dt: differences on one finer time grid (`_Stencil`); other free values (y0, parameters, protocol cells, step
  durations): one pullback per sample used, checked against the cached predictions, for protocols and scenarios
  through the op tree (#294). Steady states, a free parameter the protocol also sets, or a pullback that doesn't
  reproduce the predictions: finite differences.
- **Time stencil** (2026-12-22, `_Stencil`, shared with the policy): t ± h where both lie within the output window
  (a protocol's end, a scenario's start and end), else second-order one-sided into it, so a time on the protocol's
  end (a common optimum) keeps its analytic gradient. h = 1e-3 (t − start) + 1e-6 of the bounds, at most a quarter
  of the window. At a protocol switch the slope jumps: central differences average both sides, and a one-sided
  stencil that straddles a switch (only within 2h of the window's ends) is off. Jumps of an observable that reads
  a switched parameter directly aren't differentiated when a time crosses the switch.
- **Out-of-sample re-scoring** (BREAKING, every criterion with a `seed` field: `Eig`, `Pce`, `ExpectedShrinkage`):
  `optimise` re-scores its distinct optima with a fresh seed drawn from its own seed and ranks them by that score
  (`score`, `se`; the optimised value is `in_sample`), so a fixed-draw optimum isn't reported inflated (Huan &
  Marzouk 2014: SAA-BFGS designs ≈ SA designs, optimality gap on fresh samples).
- **Policy network** (numpy): per round [scaled design u, outcomes, k/horizon] → 2×32 tanh → 16 (linear), summed over
  rounds; head [sum, (rounds+1)/horizon] → 2×32 tanh → sigmoid → u ∈ [0,1]^d (the scaled box of `optimise`). Xavier
  init; the output layer starts at zero weights with the logit of the template's start u as bias, so the untrained
  policy proposes the start values (`n_steps=0`: a static baseline). Outcomes are standardised by the prior
  predictive at the start design, folded into the first layer at initialisation.
- **Training**: Adam (lr 1e-3 decaying to 1e-4, betas 0.9/0.999, eps 1e-8, bias-corrected) on the negative
  sequential bound; fresh prior draws per step (`[seed, 1, step]`); `batch_size` rollouts of θ0 and L contrastive
  prior draws, processed one at a time; full backprop through every design (directly and via the outcomes entering
  later rounds). Free times: central differences on t ± h points of the same simulation; y0 / parameters:
  pullbacks. Failed rollouts are
  dropped (more than half of a step raises, warns above 1 % overall); non-finite steps are skipped (more than 10 %
  raises). `bound="sNMC"` (upper bound) warns: unstable for training.
- **Settings in the policy** (2026-12-22): protocols (with free cells and step durations), scenarios and `local`
  run as in `design.information`: the candidate's parameters / y0, then `local` (the sampled value of the name it
  reads, which may have a prior without being a model parameter), then the scenario's root edits. `_Setup.of`
  predicts the start design once through `design.information`, so invalid settings raise its errors instead of
  showing up as dropped rollouts; a time that some design would put outside the protocol (free durations at their
  lower bounds) raises too. `Policy.__call__` reads durations back from step ends rounded to nanoseconds, so within
  1e-8 s of their bounds. A `Free` parameter or initial value that `local` sets raises in `Candidate` (it would have
  no effect).
  Measured on a fed Michaelis-Menten model (2 states, 2 protocol steps, free times and S0, horizon 2): 150 steps of
  8 × L 15 take ≈ 685 s (4.6 s per step, on a busy machine); sPCE 3.26 ± 0.11 against 2.98 ± 0.11 for the static
  `optimise(Pce(64, 31))` design.
- **Detection limits in the policy** (2026-12-21): limits per observable or one for all (per data point raises: a
  free time moves the cells). Outcomes are clipped at the limits, every θ's likelihood of a censored cell is its tail
  mass (as `Eig`), censored cells pass no pathwise gradient (neither through their density nor into later rounds'
  inputs). Unlike `optimise` (SAA: the pathwise gradient is the gradient of the piecewise-smooth objective it sees),
  the policy's SGD needs the gradient of the expectation, which has a Leibniz term where an outcome crosses a limit
  (the term jumps from tail mass to density). Its unbiased estimate (`_boundary_cotangent`): for a censored cell c,
  ±φ(ε*)/Φ(±ε*) · J · dε*/dŷ0 on θ0's prediction, J = term(censored) − term(c dense at y = limit, every θ),
  ε* = (limit − ŷ0)/σ0. It is exact because a censored cell feeds y = limit to the later rounds either way, so only
  c's densities change. `_outcome_scale` clips; `Policy.__call__` clips observed outcomes to the limits.
- **`optimise` table** (2026-12-21): seeded criteria add `tied` (as `Design.table` of `batch`, against the best
  optimum; the per-outer-draw terms pair over the common parameter draws; across templates the outcome noise isn't
  shared, so less variance cancels; winner's curse not corrected) and, for `Eig` / `Pce`,
  `saturated` (one warning, as `batch`). No tie warning: distinct optima with close scores are expected.
- **Cost**: batch_size·(L+1)·horizon simulations and pullbacks per step (≈ 4 million over the defaults at horizon
  4); the sPCE cap is log(L+1) = 3.47 nats for L = 31. `Policy.evaluate` (forward only) reports sPCE and sNMC with
  their se and the dropped rollouts; pick L well above exp(expected EIG) and compare with the static `optimise`
  design.
