"""Likelihood-tempered SMC with evidence, data-tempered updates and model probabilities.

Issue: 265
Title: smc_sampler_evidence
Blocked-by: 259, 260

The API is skeleton code in src/mxlpy (`graph.py query planned '#265'`).

Grill decisions (2026-12-04; user delegated to recommendations, chose SE + move steps):
- Stage loop every stage incl. the last: reweight -> resample -> move (PyMC style). Final cloud is equally
  weighted; `log_weights` stays a field (all -log N after a run) and `weights()` returns it, so #266 must not
  assume non-uniform weights. Document the one extra move round at beta = 1.
- Next temperature: bisection on dbeta in (0, 1 - beta] for ESS = 0.5 * lim_{dbeta->0+} ESS (= number of
  finite-likelihood particles, weights are uniform after resampling), so it never stalls when prior draws fail.
  ESS(1 - beta) >= target -> jump to 1. Guards: NaN log-likelihood -> -inf, +inf -> failed Result,
  0 * (-inf) computed as 0 (mask, never multiply), bracket collapsing below 1e-12 -> failed Result, > 1000
  stages -> failed Result, warn when < 10 % of the particles have a finite likelihood.
- Failed simulations: -inf log-likelihood = weight 0, particle kept (Z counts prior mass with zero likelihood).
  No finite particle -> failed Result.
- Prior draws: each prior's `sample(n, rng)`, log for `positive_support` (= `_Posterior.log_scaled`). A prior
  without `sample` -> failed Result naming it. Evidence weights need no Jacobian; the move target is
  log_pdf(theta) + beta*ll + sum(z[log_scaled]) as in `_Posterior.__call__` (log_pdf is a density in x).
  Test that `sample()` and `log_pdf` agree for every built-in prior (incl. SoftBounds log flag, GaussianKde,
  Skewnorm, LogUniform/LogNormal).
- `AdaptiveMetropolis.initial_covariance` is used as the proposal covariance as given
  (cholesky; diagonal fallback if it fails); the `todo(265)` guard goes away.
- Move kernel: proposal covariance s * 2.38^2/d * weighted covariance of the PRE-resample cloud (np.cov
  aweights) + ridge, diagonal fallback if Cholesky fails; s adapted once per stage towards acceptance 0.234
  (log s += mean acc - 0.234), fixed within a stage. SMC passes `n_warmup=0` unless the user set it. Only
  `AdaptiveMetropolis` gets the covariance/scale; another `McmcSampler` is called as is (documented).
  Steps per stage (USER): Drovandi & Pettitt R = ceil(log 0.01 / log(1 - acceptance of previous stage)),
  clipped to [2, 30], first stage 10. Document the cost (~N * R * stages simulations).
- Move target density: a small tempered-density object per particle that caches the per-data-set
  log-likelihoods of its evaluated points (seeded with the particle's known values, so z0 costs no
  simulation); `_Posterior.evaluated` is not used.
- RNG: one SeedSequence child per stage, then one per particle -> identical results for parallel True/False
  and any chunking. SIGNATURE (private): `_move` / `_mutate` take chunks of particles, ~4 chunks per worker.
- timeout: a move chunk that times out -> failed Result (keeping unmoved particles would be a state-dependent,
  hence invalid, kernel). Per-chunk timeout like mcmc's per-chain one.
- Resampling (USER): multinomial (the `_resample` docstring said systematic: fix it), so the
  Lee & Whiteley 2018 genealogy estimator is valid.
- log_evidence_se (USER): Lee & Whiteley with Eve indices (ancestor at stage 0, updated only by resampling):
  relative variance V = 1 - (N/(N-1))^n * (1 - sum_k (sum_{i: E_i = k} W_i)^2), with n = number of weighting
  stages (incl. update stages) and W the normalised weights of the LAST weighting before its resample;
  SE(log Z) = sqrt(max(V, 0)) (delta method). NaN when all particles share one Eve. Verify exponent and
  timing against particles' `Var_logLt` source and a conjugate-Gaussian test (SE vs empirical std of log Z
  over seeds). Docstring: consistent for a fixed schedule; adaptivity is outside the theory; unreliable when
  few lineages survive.
- update(condition | conditions): temper lambda 0 -> 1 on the new conditions' likelihood with the same rules;
  old data stay in the move target (IBIS). Increment = log p(y_new | y_old); `log_evidence` += it; Eves and
  n continue (one concatenated run; coalescence takes ~N generations, so long design loops stay fine).
  `SmcResult` keeps the private setup (model, noise, y0, protocol, runner, postprocess_fn) so
  `_extend_posterior` builds the new residuals via `_build_posterior`; new conditions may only reference
  sampled names, else failed Result. Never mutates self. `temperatures` / `stage_ess` get a (round, stage)
  MultiIndex (round 0 = beta, round k = lambda of the k-th update); `predictive` is empty after `smc` and gets
  one entry per update call (index 1, 2, ...). Pickle round trip tested (the model is already in `_posterior`).
- Results: `samples()` RangeIndex DataFrame in natural units; `weights()` same index, sums to 1;
  `credible_intervals` weighted equal-tailed quantiles, McmcResult columns.
- `posterior_probabilities`: softmax(logZ + log model_prior) via logsumexp, uniform default, keys must match,
  prior normalised (non-positive entries -> ValueError); -inf evidence -> 0; all -inf/NaN -> ValueError.
  Raises ValueError when the results' data fingerprints (data set names + observed values) differ.
  `log_bayes_factor` = difference (same fingerprint check). Test that the likelihood is normalised
  (analytic evidence), also with censored data.
- `_build_posterior` factored out of `fit.mcmc`; `mcmc` calls it.
Fold-ins:
- TODO §5 McmcResult per-evaluation log-likelihood record vs sampler blob: no McmcSampler protocol change; the
  record is cleared per chain and SMC doesn't use it. Delete the TODO note.
Devil's advocate (folded in above): V clipped at 0, exponent counts weighting stages with pre-resample W
(was "T+1"), "lower bound" wording dropped; sample/log_pdf consistency test; data fingerprint check;
timeout -> failed Result instead of unmoved particles; more chunks than workers; weighted pre-resample
covariance; cache seeding; bisection guards. Rejected: resetting Eves per update (the concatenated estimator
is the exact one, coalescence needs ~N generations); dropping the setup from the result (the model is already
pickled inside `_posterior`); acceptance target by dimension (minor). Full record: docs/design/smc-design.md.
Start here:
- src/mxlpy/fit/_mcmc.py:~119 AdaptiveMetropolis.__call__ — use initial_covariance.
- src/mxlpy/fit/_mcmc.py:~518 mcmc -> src/mxlpy/fit/_smc.py _build_posterior (factor out the setup).
- src/mxlpy/fit/_smc.py helpers (_prior_draws, _next_temperature, _temper_weights, _resample, _move, _mutate),
  then smc, SmcResult methods, update/_extend_posterior.
- src/mxlpy/select/_bayes.py posterior_probabilities, log_bayes_factor (cf. select/_criteria.py:122).
- Dependents to keep working: #266 (Eig/ModelEig consume SmcResult as fit.Posterior + posterior_probabilities),
  tests/test_planned_api.py `_flow_parameter_design`, `_flow_discrimination`, guard check ~line 47.
- Files to read: fit/_smc.py, select/_bayes.py, fit/_mcmc.py 44-200, 262-330, 376-680, fit/abstract.py:76
  (Posterior, Condition, as_conditions), fit/_problem.py (setup_problem, _settings), distributions.py:68,
  parallel.py:729, docs/optimal-experimental-design.ipynb (step 5 "SMC update"), research sources fetched to
  the scratchpad are gone after reboot: particles/smc_samplers.py + variance_estimators.py on GitHub.
"""
