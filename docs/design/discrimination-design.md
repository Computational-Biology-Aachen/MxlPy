# Frequentist model-discrimination design (`mxlpy.design`, #261)

**Status:** Accepted (2026-12-04), MxlPy #261
**Scope:** `design.discriminate`, `DiscriminationCriterion` with `HunterReiner`, `KullbackLeibler`, `BuzziFerraris`,
`BoxHill`, `RobustMaxMin`; per-model `prior_information` of `batch` / `next_experiment`

The API (names, signatures) is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour,
numerics and defaults, decided in a user grill on 2026-12-04 and amended after an independent devil's-advocate
review. Builds on `candidate-design.md` (#260).

## Decisions

- **Rows.** A pair of rivals is compared at every (candidate, time, observable) the allocation measures, with r
  replicates each: d = y_a − y_b at the fitted parameters, σ_m² the noise variance at model m's own prediction (the
  candidate's noise wins over the design's; detection limits are ignored). Replicates: the replicate mean has σ²/r.
- **P_m = the information of the data model m was fitted to** (user). With several models, `batch` /
  `next_experiment` take `prior_information={model: FisherInformation | DataFrame | priors}` (each about the model's
  own `wrt` names, converted to the design's units like #260's prior, plus `ridge`·I); `discriminate` gained
  `prior_information=` and `ridge=` (signature change). A single prior for several models raises `TypeError`,
  unknown model names raise. Stored in `CandidateInformation.model_prior`. Why: by Woodbury,
  dᵀ(Σ + J_b P_b⁻¹ J_bᵀ)⁻¹ d with P_b from the *past* data is the linearised misfit of model b refitted to the new
  data as well (T-optimality). The skeleton's FIM of the scored allocation itself would count the new data twice.
  Scheduled experiments are new data: they are rows of d, not part of P.
- **No prior information = parameters unknown** (user, after the review). The exact τ→0 limit is kept: a design
  must beat what refitting the rivals to the new data alone explains, so designs with no more samples than the
  rivals' free parameters together score 0. `batch` warns once, naming the models without prior information, when
  the criterion uses it (`BuzziFerraris`, `BoxHill`, a `RobustMaxMin` around them). `Fit` / `Selection` don't carry
  their data, so P_m can't be derived automatically.
- **Noise scaling** (user): σ̄² = ½(σ_a² + σ_b²), symmetric in the pair.
- **Criteria** (pair values; score = Σ_{a<b} w_a w_b · pair with the normalised model weights, zero-weight pairs
  skipped; fewer than two weighted models or several parameter samples per model raise):
  - `HunterReiner`: Σ r d²/σ̄²; parameters taken as exact.
  - `KullbackLeibler` (user): the Jeffreys divergence KL(a‖b) + KL(b‖a) of the measurement distributions at the
    fitted parameters, Σ r [½(σ_a²/σ_b² + σ_b²/σ_a²) − 1 + ½ d²(1/σ_a² + 1/σ_b²)]. Equals `HunterReiner` for
    constant noise; with relative noise the different predicted variances separate the models too (a property of
    the noise model, not only of the process — documented).
  - `BuzziFerraris` (default): dᵀ(2Σ̄/r + V_a + V_b)⁻¹ d, V_m = J_m P_m⁻¹ J_mᵀ (unweighted sensitivities in the
    design's units). The factor 2 is Buzzi-Ferraris, Forzatti & Canu (1990) (V_mn = 2V + V_m + V_n), not in the
    first grill — folded in after the review. Computed ridge-free as min_δ ‖L(d − [J_a, J_b]δ)‖² +
    δᵀ diag(P_a, P_b) δ with L = (2Σ̄/r)^(-1/2), by least squares on the stacked system [LJ; √P̃]: equal to the
    formula for positive-definite P (checked numerically to 1e-15 relative), and its exact limit for singular or
    missing P.
  - `BoxHill` (user): Box & Hill (1967) is exactly the Jeffreys divergence of the Gaussian predictive distributions,
    so `BoxHill` = Jeffreys divergence of N(y_m, Σ_m/r + V_m) for the replicate means (multivariate over the rows)
    plus Σ (r − 1)[½(σ_a²/σ_b² + σ_b²/σ_a²) − 1] for the within-replicate scatter, which is independent of V (this
    decomposition equals the Jeffreys divergence over every replicate as its own measurement; checked numerically).
    Equals `KullbackLeibler` when V → 0. Needs positive-definite P_m for both models (its trace terms are infinite
    otherwise), raises with a pointer to `prior_information=` / `ridge=`.
- **`RobustMaxMin(data, alpha=0.95, criterion=BuzziFerraris())`** (user, after the review): per pair and per
  distinct allocation (its actual samples and replicates, cached), the parameters (θ_a, θ_b) within both
  likelihood confidence regions NLL_m(θ_m) − NLL_m(θ̂_m) ≤ ½χ²_{p_m}(alpha) (p_m = the model's estimated parameters,
  the simultaneous region; user) that minimise the separation Σ r d²/σ̄² (σ̄ at the fitted predictions), by SLSQP
  from the fitted parameters jointly over both models (log coordinates for positive parameters, central finite
  differences, step 1e-4); the best feasible point evaluated is used. The pair value is `criterion` at those
  parameters, or at the fitted ones if smaller. The `data` must have a likelihood (a noise for every condition)
  and be what all rivals were fitted to. Skeleton change: `_confidence_region_worst` is joint and returns both
  models' parameters.
- **Table** (user): one column per pair `"a vs b"` = w_a w_b · pair (they add up to `score`); `RobustMaxMin` adds
  `gap` = `criterion` score at the fitted parameters − robust score.
- **Stopping rule** (user, amended after the review): `BuzziFerraris` warns (in `batch`, so in `discriminate`) when
  for the chosen design every pair's value is at most its effective number of samples — the selected samples
  minus the prior-free parameter directions they determine (rank of the scaled sensitivities on the null space of
  P̃), the mean of the statistic for indistinguishable models (Buzzi-Ferraris' rule; the original uses the number
  of responses). The design is still returned.
- **Rival checks**: every rival needs every candidate's observables, `parameters`, `local` and `y0` names; raises
  listing what each model lacks.

## Devil's-advocate review (2026-12-04) and how it was resolved

1. *With no prior information BF is 0 for every allocation with ≤ p_a + p_b samples, greedy sees no gain, BoxHill
   always raises; derive P from the fits.* → Fits carry no data, so not derivable. User chose: keep the exact
   limit, warn once naming the models without prior information; BoxHill raises with the hint. The notebook passes
   `identify.fisher_information` per model.
2. *RobustMaxMin: the inner problem minimises HR but the reported value is BF at that point (not BF's worst case);
   reusing a whole-grid worst point for sample subsets is anti-conservative (the subset minimum is lower); SLSQP is
   local; cost.* → User chose: solve on the actual allocation (no subset reuse), keep the distance as the inner
   objective and document the reported value as "`criterion` at the least-separating parameters", not as a bound.
   The solver is local and starts at the fit (documented). Cost: scoring is one solve per distinct allocation, so
   the docs point to `next_experiment(..., select_samples=False)`; `discriminate` chooses samples and is slow with
   it. Per-pair worst cases are independent (a model gets one worst θ per pair), documented in the class.
3. *The stopping threshold n is the mean of χ²_n (a ~50 % test), ignores absorbed directions, counts replicates.*
   → Kept Buzzi-Ferraris' mean rule (it's their heuristic, not a test), counted on distinct selected samples, minus
   the prior-free directions they determine. Phrased as "not beyond what noise and parameter uncertainty explain".
4. *Possibly missing factor 2 in BF's noise term.* → Confirmed against Buzzi-Ferraris et al. 1990: 2Σ̄ adopted.
5. *Ridge vs ridge-free contradiction.* → None: `ridge` is the user's τI (default 0), the limit machinery handles
   singular P when it is 0. BoxHill is the only criterion that inverts P.
6. *KL's variance term rewards different predicted magnitudes, a noise-model artefact.* → Documented in the class.
7. *`pair` hard-codes sample 0, later `Expected` (#262) has to re-slice.* → `CandidateInformation._view(samples)`
   re-evaluates a design at other parameters (used by RobustMaxMin); #262's `_at_sample` can build on it.
   Unknown model keys in `prior_information` raise. Scheduled rows are not part of P (test).
8. *Weights: low-weight pairs get tiny columns; a mapping without a Selection has no Akaike weights.* → Columns
   are the weighted terms (they add up to the score); a mapping without `model_weights` gets equal weights (#260
   behaviour); weights must sum to a positive value (#260 check).

## Measured (don't redo)

Notebook toy (Michaelis–Menten vs mass action, six candidates × 24 times, one observable each): `discriminate`
≈ 3–5 s per criterion (sample selection on); `RobustMaxMin` with `select_samples=False` ≈ 28 s; with sample
selection it didn't finish within 5 CPU-minutes.
