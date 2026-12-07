# Designs that detect or learn a correction (`design.CorrectionDetection`, #269)

**Status:** Accepted (2026-12-07), MxlPy #269
**Scope:** `design.CorrectionDetection` (`mode="detect"` / `"learn"`), `CandidateInformation._reference_predictions`,
linear units of network weights in `design.information`

The API is the type-checked skeleton of the 2026-11-30 API grill. This records the behaviour, numerics and defaults
decided in the unsupervised 2026-12-07 grill (`/work-todo-plan auto`), amended after an independent
devil's-advocate review. The binding list is in the #269 commit bodies.

## Input

The augmented model and its fit from `select.Adequacy.model(name)` (mechanistic values plus the fitted weights) and
`weights=Adequacy.weights(name)`. The design's `wrt` must contain every weight (ValueError otherwise). Its other names
are *nuisance* names, profiled out. Recommended: `wrt = estimated parameters + weights`. `wrt == weights` conditions on
the fitted mechanistic values and over-claims a correction that a base parameter could absorb (allowed, documented).

## detect: profiled noncentrality

With the selected cells of the allocation (scheduled cells included, rows as `_allocation_rows`, scaled by
sqrt(replicates)), at the only parameter sample:

- d = sqrt(r) · sqrt(w_fisher) · (y_corrected − y_reference), the Fisher weights the information rows use
  (candidate noise wins, `variance_term` as in the design);
- J_n = the noise-weighted Jacobian rows of the nuisance columns, P_n = their block of `info.prior` (zero without one);
- λ = min_δ ‖d − J_n δ‖² + δᵀ P_n δ = dᵀd − dᵀJ_n (P_n + J_nᵀJ_n)⁺ J_nᵀd.

This is the noncentrality of the likelihood-ratio test of "no correction" with a linearised refit of the nuisance
names under H0 (T-optimality: Atkinson & Fedorov 1975; Atkinson 1972 for profiling the nuisance). With P_n = 0 it is
‖(I − H_n) d‖², H_n the hat matrix of J_n. With P_n ≠ 0 it is the penalised profile (the grill wrote ‖(I − H_n) d‖²
with H_n = J_n (P_n + J_nᵀJ_n)⁺ J_nᵀ, which differs from the profile when P_n ≠ 0 and isn't monotone in added cells;
the implementation uses the profile, which is). Properties: λ ≥ 0, monotone in added cells, linear in replicates
(P_n = 0), 0 for a correction a nuisance parameter absorbs exactly (up to the linearisation's O(size²) residual).
Solved as one least-squares problem [J_n; L] δ ≈ [d; 0], LᵀL = P_n, singular values below sqrt(1e-12) of the largest
count as zero (the relative eigenvalue cutoff of P_n + J_nᵀJ_n). λ is a χ² noncentrality, **not nats** (unlike learn).

**Uncertainty of the weights** is handled outside λ: `design.Expected(CorrectionDetection(...))` over a weights
posterior averages λ. The marginal form dᵀ(I + JΣJᵀ)⁻¹d (Box–Hill 1967, Buzzi-Ferraris discount by prediction variance)
was rejected: with the weight prior I/0.1² it saturates at w̃ᵀPw̃, so the prior, not the experiment, ranks informative
candidates. Catanach & Das's criterion is a KL / expected log Bayes factor, which rewards uncertainty; also rejected.

**Reference prediction**: the augmented model with the output of every block owning one of `weights` zeroed, at the
same sample values. Hidden-state blocks: readout W = 0 (exact, h doesn't feed the targets). Markovian blocks: weights
and biases of the output layer = 0, valid only if the output activation has f(0) = 0 (linear, tanh, relu; checked
symbolically), else ValueError (softplus / sigmoid). The mechanism must be a preset (`"additive"`, `"relative"`: a zero
term leaves the target unchanged); custom mechanism → ValueError. One extra simulation per (sample, candidate),
lazy, cached in `CandidateInformation._reference_predictions` (reused by #270 / #271), raises
`_SimulationFailedError` if it fails (like the other lazy simulations). detect trusts the fitted network where it
extrapolates; `Expected` over a posterior tempers that.

## learn: D_s over the weights

½[log det S_w(F + P) − log det S_w(P)] in nats (comparable with `Eig`): F = the allocation's information over all `wrt`
columns, S_w the Schur complement onto the weights (pseudo-inverse of a singular nuisance block), P = `info.prior` +
I / `weight_prior_scale`² on the weight block. `wrt == weights` ⇒ `DOptimal()(F_w, P)`. The ridge follows Bayesian
D-optimality (Shulkind et al.; DuMouchel–Jones); Plate 2024 uses the joint FIM with lumping instead.
New field `weight_prior_scale = 0.1` (= `select._adequacy._WEIGHT_PRIOR_SCALE`). `prior_information` must be that of
the data without the weight prior (added here once); the correction penalty's curvature is left out. Scheduled cells
count once (in the allocation; `info.prior` excludes them).

## Units (BREAKING)

Network weights, biases and readouts are never log-transformed in `design.information` nor in
`identify.fisher_information` (so its matrix stays a valid `prior_information` for an augmented model):
`transform="log"` skips them (they're sign-random; positive ones got log10 units, and samples ≤ 0 raised), a
transform mapping that sets one to `"log"` raises (`fit.abstract.check_linear_weights`; the fits already skipped them
through `without_weights`). Same convention as PEtab SciML / PEtab.jl's `PEtabMLParameter`. Changes existing designs
and Fisher information matrices with weights in `wrt` / the parameters.

**No vague ridge**: `batch` / `next_experiment` don't add their automatic ridge for `CorrectionDetection` (also inside
`Expected`): detect profiles flat nuisance names (a ridge would make λ non-linear in replicates) and learn adds its own
weight prior. A prefilter criterion that needs the ridge still gets it (then it enters P_n as a weak prior).

## Edge cases

`weights=[]` (e.g. `Adequacy.weights("base")`), duplicates, a single string, a non-positive scale → errors at
construction; names that are no weight names of a hidden-state block of the model → ValueError at the first score.
Deterministic ties (blind candidates, λ ≈ 0) aren't broken. Steady-state candidates and relaxed (non-integer)
replicates work through sqrt(r).

## Discrimination

Nothing new: `design.discriminate(proposals.rivals())` keeps the corrected rival out by default
(`include_corrected=False`), equal model weights unless `model_weights` are given (no Akaike weights on proposals).

## Not done

- I-optimal learn variant (covariance of the correction's output): weight-space D is gauge-dominated for ~50 weights.
- `identify.prediction_band(method="integrated")` saturation bug: unrelated, later run.

## Devil's-advocate record

1. Marginal detect form saturates at the prior → profiled noncentrality, `Expected` for uncertainty.
2. P in the flow was only the ridge → P doesn't enter detect except on the nuisance; learn documents
   `prior_information` = data information without the weight prior, scheduled counted once.
3. Zeroing the output layer isn't exact for f(0) ≠ 0 → checked, raises.
4. `wrt == weights` over-claims → documented, the notebook profiles.
5. Location of the units fix → exclude set from the model's weight names, BREAKING.
6. Reference cache exposed as a `CandidateInformation` method; single sample.
7. Pseudo-inverse with a relative cutoff; λ vs nats documented.
8. learn test against a direct block inverse with a nuisance (not tautological); the Schur log det is hand-rolled
   (`DOptimal(target=)` is prediction-based).
