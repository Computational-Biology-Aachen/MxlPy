# Model adequacy with augmented-ODE corrections (`select.adequacy`, `plot.adequacy`, #267)

**Status:** Accepted (2026-12-07), MxlPy #267
**Scope:** `select.adequacy`, `select.CorrectionLibrary`, `select.Adequacy` (`correction`, `model`, `weights`),
`plot.adequacy`

The API is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour, numerics and defaults
decided in the 2026-12-07 grill, amended after an independent devil's-advocate review. The binding list is in the
#267 commit bodies.

## Pipeline

1. **Noise, fixed once.** A condition's own noise wins, then `noise=`, else `fit.estimate_sigma` per observable,
   pooled over the data sets without a noise (replicates if any data set has them, else the cubic pseudo-residuals
   of neighbouring points; variances weighted by points; else 1 % of the RMS, with a warning, also below 10 points).
   Never from the base residuals: that makes χ² vacuous and inflates sigma by the misfit the check is looking for.
   `Adequacy.noise` / `noise_source` report it.
2. **Base refit** from `parameters` with that noise (Gaussian likelihood), so every comparison is between optima of
   the same likelihood. `parameters` only needs to be close.
3. **Triggers** (informational, every correction is fitted): Ljung-Box (`whiteness`) and runs tests, Bonferroni over
   all (data set, observable) cells at 5 %, and χ² with `len(parameters)` parameters.
4. **Corrections**: one hidden-state block `"adequacy"` each (layers (8,), seed from `seed`), trained with
   `fit.augmented_time_course` (weight priors Normal(0, 0.1), correction penalty 1e-2, joint refinement,
   `fit_h0=False`). `additive=[X]` → no hidden states, target X; `relative=[R]` → no hidden states, relative on R;
   `hidden_states=[k]` → k hidden states, additive on all variables. `delay` was dropped (user).
5. **Leave-one-condition-out CV**: folds are the h(0) groups of `augmented_time_course` (data sets, or chain roots of
   scenario data sets). The base is refitted per training set, each correction trained from that refit; the
   held-out fold starts the block at its `h0` and is predicted with the *trained* model (whose block scales come
   from the training trajectory). `local` names of a held-out fold keep their full-data values (a leak, the same for
   base and corrections).
6. **Bootstrap LRT**: T = 2 (NLL_base − NLL_corr); replicates simulate the refitted base + Gaussian noise (sigma at
   the prediction), shared by all corrections together with their base refits (start: `parameters`); each corrected
   refit starts from the block's initial weights and the replicate's base fit (null-consistent);
   T* = max(0, ·), p = (1 + #{T* ≥ T}) / (B_valid + 1), failed replicates dropped (warning above 10 %). Run only
   for corrections passing the CV criterion when CV is used. Default B = 199.
7. **Effective dof**: Gauss-Newton tr(J (JᵀJ + JₚᵀJₚ + Λ)⁻¹ Jᵀ) on the standardised data rows, Jₚ the correction
   penalty's pseudo observations, Λ = 1/0.1² on the weights, minus the base parameters. Ignores residual curvature,
   so it underestimates the dof of misspecified fits.
8. **Re-profiling** of one correction only (cost): `best`, or the top-ranked one if `best` is `"base"`. Weights are
   re-optimised per profile step under their priors and the penalty pseudo-data, so the threshold is approximate.

## Selection

A correction is a candidate if ΔNLL < −SE (summed held-out NLL minus the base's; SE from the per-fold differences,
√F · sd) **and** its LRT p < 0.05. Among the candidates within one SE (of the lowest-NLL candidate) of the lowest
held-out NLL, the fewest effective dof wins; without candidates `"base"`. With fewer than 3 folds the held-out NLL is
reported (NaN for one fold) but not used (user, after the devil's advocate, over 2); `n_bootstrap=0` drops the LRT
clause; with neither, `"base"` with a warning. No multiplicity correction.

## Devil's advocate (2026-12-07)

Folded in: the null-consistent cold start of the corrected bootstrap refits; shared replicates and base refits; the
LRT only for CV-passing corrections; `n_bootstrap=0`; parallel replicates; re-profiling the top-ranked correction
when `best` is `"base"`; documenting that `"base"` doesn't block `correction` / `model` for #268 / #269.
Rejected: a score test instead of the bootstrap LRT (the spec asks for the LRT); "estimate_sigma inflates on sparse
data" (it already removes cubic trends); "dropping inf · 0 terms in the discrete adjoint hides real failures" (for a
cotangent that is exactly 0 the product d(λᵀf)/dy has no f_i term, so 0 is exact; a non-zero cotangent still fails
as -1002). The critique itself was given in the grill session; this is its record. Tradeoffs decided by the user: CV enters the rule from 3 folds on; sigma is
reported with a warning rather than re-estimated.

## Measured (2026-12-07, don't redo)

- S → P with a missing P degradation (3 data sets, 13 points, sigma 0.01, `additive=["P"]`, B = 24): χ² fires,
  ΔNLL −51 520 ± 11 658, p = 1/25, dof 2.8, best `"additive P"`, k's interval 7.4× wider with the correction;
  ≈ 130 s. The adequate model with the true noise: no χ² trigger, best `"base"`.
- S → X → P fitted without X (S0 = 0.5, 1, 2): `additive P` fits (NLL 14 106 → 468) but extrapolates badly to
  held-out S0 (held-out NLL 48 563 vs 14 106), so `"base"` — a memoryless correction can't stand in for a delay;
  that is `hidden_states`' job.
- One augmented fit of a two-state model ≈ 11 s (forward sensitivities in L-BFGS-B); the check costs
  (1 + F) · corrections + B · (1 + tested) such fits.
