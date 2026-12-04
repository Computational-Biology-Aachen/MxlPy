# Tempered SMC with evidence (`fit.smc`, `SmcResult.update`, `select.posterior_probabilities`, #265)

**Status:** Accepted (2026-12-04), MxlPy #265
**Scope:** `fit.smc`, `SmcResult` (`update`, `samples`, `weights`, `credible_intervals`),
`select.posterior_probabilities`, `select.log_bayes_factor`, `AdaptiveMetropolis.initial_covariance`

The API (names, signatures) is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour,
numerics and defaults, decided on 2026-12-04 (the user delegated to the recommendations and chose the evidence SE
and the move budget), informed by a survey of PyMC, `particles`, BlackJAX, pocoMC and R `bridgesampling`, and
amended after an independent devil's-advocate review. The binding list is in the #265 commit bodies.

## Survey (2026-12-04)

| | PyMC | particles | BlackJAX | pocoMC |
|---|---|---|---|---|
| next β | ESS = 0.5 N, bisection | ESS = 0.5 N, brentq, ≤ 1000 stages | ESS target, dichotomy | ESS/USS target |
| resampling | systematic, every stage | systematic, every stage | every stage | multinomial |
| final cloud | resampled + moved (equal weights) | weighted | weighted | weighted |
| steps / stage | adaptive (correlation) | 9, waste-free / jump distance | 10 | adaptive, ≤ 10× |
| single-run SE of log Z | no (spread over chains) | Lee & Whiteley 2018 | no | bootstrap of a flow-IS estimate |
| −inf likelihood | weight 0, all-zero → NaN | weight 0 | `nan_to_num` | prior draws replaced |
| add data to a posterior | no | IBIS (old data in move target) | partial-posterior path | no |

`bridgesampling::post_prob`: softmax of log Z + log prior, equal priors by default, −inf → 0.

## Decisions

- **Stage = reweight → resample → move**, every stage including β = 1 (PyMC). The final cloud is equally weighted;
  `weights()` still returns the stored normalised `log_weights`, so consumers stay generic.
- **Next temperature**: bisection for ESS = ½ · lim_{Δβ→0+} ESS, i.e. half the finite-likelihood particles (weights
  are uniform after resampling), so a stage never stalls when many prior draws fail; jump to 1 when possible.
  Conditional ESS equals ESS here because every stage resamples (Zhou, Johansen & Aston 2016).
- **Failed simulations** keep their particle with weight 0: Z counts the prior mass where the likelihood is 0.
  pocoMC's redraw would bias Z upwards.
- **Prior draws** use `sample()`; the evidence weights need no Jacobian, the move target carries the log-transform
  Jacobian as in `fit.mcmc`.
- **Moves**: random walk with s · 2.38²/d · the weighted pre-resample covariance (+ ridge, diagonal fallback);
  s and the number of steps R are tuned once per stage from the previous stage's acceptance and fixed within it,
  so each stage's kernel is π_β-invariant (Beskos et al. 2016 for adaptive SMC). R = ⌈log 0.01 / log(1 − α)⌉
  in [2, 30] (Drovandi & Pettitt 2011); first stage 10. Cost ≈ N · R · stages simulations.
- **Multinomial resampling + Lee & Whiteley SE**: the genealogy estimator is proven for multinomial resampling;
  systematic would be slightly less noisy but leave the SE unjustified. Relative variance
  V = 1 − (N/(N−1))ⁿ (1 − Σ_k (Σ_{E_i = k} W_i)²) with n weighting stages and the last pre-resample weights;
  SE(log Z) ≈ √max(V, 0); NaN once one lineage is left.
- **`update`** is IBIS with tempering inside the new block: target p(θ) p(y_old|θ) p(y_new|θ)^λ, increment
  log p(y_new | y_old), one concatenated run (Eves and n continue).
- **Timeout** of a move chunk fails the run.
- **Model probabilities**: softmax with logsumexp, −inf → 0, all invalid → error, results fitted to different data
  (fingerprint) → error.

## Devil's advocate (2026-12-04) and resolution

- *SE formula*: V can be negative for healthy clouds → clipped at 0. The exponent was stated as T + 1 with an
  unclear T → n = number of weighting stages, with the weights before the last resample. "Lower bound" was wrong:
  the estimator targets the full particle variance for a fixed schedule; adaptivity is outside the theory and the
  estimate degrades as lineages coalesce. Verified by a conjugate-Gaussian test against the spread of log Z over
  seeds. **Folded in.**
- *Reset Eves per update and report a per-increment SE*: **rejected**. The concatenated estimator is the exact one
  for the total log Z that model probabilities use, and coalescence needs ~N generations, far more than a design
  loop's stages.
- *`sample()` and `log_pdf` may disagree* (separately coded priors) → silent wrong posterior: **folded in** as a
  consistency test over all built-in priors. The earlier "evidence needs normalised priors" rationale was
  imprecise: the draws carry the normalisation, `log_pdf` only enters the moves.
- *Incomparable evidences* (different data): **folded in** as a data fingerprint check.
- *Keeping the model/setup in the result hurts pickling*: **rejected**. `_posterior` already holds the residuals
  and thus the model and runner; a pickle round-trip test guards it.
- *Timed-out chunks keeping unmoved particles* is a state-dependent selection, not a valid kernel: **folded in**
  (failed Result). More chunks than workers against stragglers: **folded in**.
- *Covariance from the resampled cloud carries duplication noise*: **folded in** (weighted, pre-resample).
- *Seed the per-particle likelihood cache* to save one simulation per particle and stage: **folded in**.
- *Bisection numerics* (0 · −∞, NaN, +∞, float-resolution stall, tiny finite fraction): **folded in** as guards.
- *0.234 is the large-d optimum (≈ 0.44 at d = 1)*: **kept** 0.234; minor, documented.
- *Global covariance mixes badly for multimodal posteriors*: acknowledged; the method stays valid, a
  better kernel (MALA, mixtures) is a later extension of the `sampler=` slot.
