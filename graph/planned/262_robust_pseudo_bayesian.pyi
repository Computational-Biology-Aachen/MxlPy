"""Robust / pseudo-Bayesian criteria over parameter uncertainty.

Issue: 262
Title: oed_robust_pseudo_bayesian
Blocked-by: 260

The API is skeleton code in src/mxlpy (`graph.py query planned '#262'`).

Grill decisions (2026-12-04; rationale and the devil's-advocate review in docs/design/robust-design.md):
- SIGNATURE / BREAKING (unreleased): `Expected.aggregate: Literal["mean"] | float = "mean"`; "mean_log" dropped
  (DOptimal is already log det, so "mean" = PopED API E[log det F]; log of A/E/ModifiedE scores (<= 0) is
  meaningless). `_aggregate` signature follows. Docstring says "mean" is not log E[det F].
- float q = lower-tail CVaR (changed from inverse-CDF quantile by the devil's advocate): weighted mean of the
  worst q of the probability mass (fractional weight at the boundary sample); q = 0 -> min over positive-weight
  samples, q = 1 -> "mean". q outside [0, 1] raises in `Expected.__post_init__`.
- `_aggregate`: weight-0 samples skipped (no 0 * -inf = NaN); NaN -> -inf; "mean" and CVaR propagate -inf.
- `Expected.__post_init__` raises TypeError if `criterion.uses_samples` (Expected(Expected), #266 Eig/ModelEig,
  gradient EIG already integrate over the samples).
- `_at_sample(info, i)`: view through a private sample-index map (model -> original row). The view's `_samples[m]`
  is the one-row frame, but it shares the parent's `_predictions`, `_jacobians`, `_raw`, `_targets` and `failed`
  by reference and translates its sample index 0 -> i on every key (lazy computations write back to the parent).
  Views are cached per sample index in the parent's `_cache`, so a score call after `prefetch` is FIM algebra
  only. `_view` (new parameter values, RobustMaxMin) composes with the map: kept models keep their translation,
  replaced models drop it (Expected(RobustMaxMin(...)) must work). `_view`'s docstring is corrected.
- Rivals (several models): sample i of every model, weight = product of the per-model weights (requires sample
  sets drawn independently per model; documented). A model with exactly one sample is broadcast to every index
  (weight 1); all models with > 1 sample must have the same count, else ValueError (resample to a common size).
  Replaces the skeleton's silent truncation to min(n).
- SigmaPoints:
  - SIGNATURE: new keyword `log: Iterable[str] = ()` — names whose entries of a covariance DataFrame are log10;
    the rest are linear. With a FisherInformation the covariance units are `fim.log_parameters` and passing a
    non-empty `log=` raises. `samples()` converts log10 names back with 10**x (natural units, Posterior contract).
  - Square root by symmetric eigendecomposition (singular PSD ok); non-symmetric or clearly negative eigenvalues
    (relative tolerance) raise. Index/columns of the covariance must match `parameters` (a covariance needs
    `parameters`); p > 0.
  - Rows: centre first (the design's units are decided at sample 0), then +sqrt(p+k) S_j, then -sqrt(p+k) S_j.
    `weights()`: W0 = k/(p+k), Wi = 1/(2(p+k)). `kappa >= 0` required (default 0, centre weight 0 but still
    simulated for the units; spread grows as sqrt(p+k), documented).
  - FisherInformation with rank < p warns (pseudo-inverse: zero spread in non-identifiable directions); the
    message names the remedy (pass a regularised covariance with `parameters=`).
Fold-ins:
- _view cache sharing — as above (`_at_sample` index map; `_view` composes, docstring fixed).
- prefilter with Expected — `_apply_prefilter`: with several samples and a local prefilter criterion
  (uses_samples False), it is wrapped in `Expected(cheap, aggregate="mean")` (Jacobians already prefetched for
  the main pass, so only FIM algebra extra). Makes the `_flow_parameter_design` combination run.
- vague ridge over several samples — single model, ridge == 0: positive definiteness of prior + scheduled
  information is checked at every positive-weight sample; ridge if any is singular. tau = 1e-6 * weighted median
  over positive-weight samples of lambda_max(prior + scheduled + all candidates) (median, not max, by the devil's
  advocate: an extreme sample must not make the ridge non-vague elsewhere). One tau for all samples (fixed
  prior). Check that every sample's log det is then finite. Rivals: still no shared ridge.
Scope (user): no max_samples/thinning (thin upstream), no ESS warning (#265), a simulation failure at any sample
keeps the existing behaviour (candidate in `failed`, dropped from the pool; prefetch over all samples on the
parent before `_without_failed`), no per-sample spread column in Design (#266).
Devil's advocate: folded in — CVaR instead of the inverse-CDF quantile (user), explicit `log=` (user), weighted
median tau (user), `_targets`/`failed` shared with views, `_view` composing with the index map, docs that
positional rival pairing needs independent sample sets. Rejected — -inf in greedy gains (covered by the
per-sample ridge for one model, as before for rivals), raising on rank-deficient FIMs (user chose warn), random
pairing of unequal rival counts.
Start here:
- src/mxlpy/design/_robust.py:24 — Expected: __post_init__ checks, score with broadcast/equal-count pairing.
- src/mxlpy/design/_robust.py:124 — _aggregate: mean / CVaR, weight-0 skip, NaN -> -inf.
- src/mxlpy/design/_robust.py:119 + _information.py:278 — _at_sample via the sample-index map; _view composes.
- src/mxlpy/design/_robust.py:73 — SigmaPoints: log=, eigen sqrt, rows/weights, rank warning.
- src/mxlpy/design/_select.py:480 — _vague_ridge over all samples; _select.py:522 _apply_prefilter auto-wrap.
- Dependents to keep working: _flow_criteria, _flow_parameter_design (tests/test_planned_api.py:78-140; turn the
  Expected/SigmaPoints parts into real tests); #263 (prefilter + target Jacobians via shared `_targets`), #265
  (SmcResult weights), #266 (uses_samples criteria, same sample axis), #270 (reuses Expected.score).
- Files to read: _criteria.py:37-121,250-262; _information.py:146-310,365-465,519-600,675-705,741-775;
  _select.py:195-260,480-560; _discrimination.py:330-360; identify/_fisher.py:63-190; fit/abstract.py:76-92;
  docs/design/candidate-design.md; docs/optimal-experimental-design.ipynb (§9 steps 3-5);
  misc/mxlpy-research/features/accepted/oed_robust_pseudo_bayesian.md.
"""
