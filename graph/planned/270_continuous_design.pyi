"""Continuous designs: sampling times, input-function parameters and initial values.

Issue: 270
Title: oed_continuous_design
Blocked-by: 260, 221

The API is skeleton code in src/mxlpy (`graph.py query planned '#270'`).
From #266 (2026-12-05, docs/design/bayesian-design.md): `Eig` / `ModelEig` / `PredictiveDivergence` are
deterministic for a fixed `seed` (fixed in `__post_init__`), `score_se` gives (value, MC se), per-outer-draw terms
via private `_outer_terms` (stratified: list of (weight, terms)). Fractional replicates are allowed; the score is
smooth in n only without detection limits (Tobit clipping).
From #269 (2026-12-07, docs/design/misspecification-design.md): `CorrectionDetection` scores read only the
allocation's cells (`_aligned`) and the cached rows, no fixed candidate fields; the correction-free reference is
`CandidateInformation._reference_predictions(model, sample, candidate, blocks)` (cached, raises
`_SimulationFailedError`). Network weights are always linear in `design.information` /
`identify.fisher_information` (BREAKING). `batch` skips its vague ridge for `CorrectionDetection` (`_select._needs_ridge`).

Grill decisions (2026-12-07, auto):
- `Free.__post_init__`: bounds finite with lo < hi; value finite and within bounds; a list value is non-empty and
  strictly increasing; `size` = 1 (float) or len (list). In `times` a float is one free sampling time; a list only
  in `times`, y0 / parameters / protocol cells take scalars only (ValueError; #271 contract, pinned by a test). (auto)
- Free typing only on `Candidate`: it re-declares `times`, `y0`, `parameters`, `protocol` with `| Free`; `fit.Setting`
  / `fit.Condition` stay Free-free and reject one. `Candidate.__post_init__` with Free times checks lo >= 0 and
  (n-1)*m <= hi-lo and defers the time-dependent checks (scenario `times`, protocol needs times uses `size`);
  `_with_values` builds the fixed candidate with `dataclasses.replace`, so full validation re-runs. A Free in
  `parameters` naming an estimated (`wrt`) parameter raises. (auto)
- One `_require_fixed(candidate)` (ValueError pointing to `design.optimise`) at the chokepoints: `information`
  (covers batch / next_experiment / discriminate / identify.fisher_information(candidate)), `batch`,
  `Candidate.to_condition`, `_axes` / `_grid` / `Allocation.whole`, PredictionWidth's `_target_predictions`. The impl
  greps every reader of these fields and lists them in the commit body. (auto; DA: four guards weren't enough)
- Several templates are optimised independently (each with `Allocation.whole([c])`, n_starts each), not jointly;
  joint multi-experiment design is a later flag. Skeleton signatures of `_with_values` / `_objective` / `_multistart`
  stay (called with one candidate). (auto; DA: joint optimisation lost the optima; rejected: one global vector)
- Objective = criterion alone; n samples fixed by the Free sizes, so the cost is constant (a `table` column);
  ridge = 0, no `prior_information` argument (v1). (auto, researched: Stegmaier / Pyomo.DoE use criterion-only with
  fixed n; relaxed grid weights + budget belong to grid selection)
- SIGNATURE: `optimise` takes the evaluation arguments of `information` keyword-only (`wrt`, `noise`,
  `variance_term=True`, `transform="log"`) and `parameters` widens to `Mapping | Fit | DataFrame | Posterior` (samples
  for `Expected` / `Eig`). `model` stays one DynamicModel: criteria needing several models (`ModelEig`,
  `PredictiveDivergence`, discrimination) raise ValueError in v1. (auto; DA: Expected / Eig were unreachable)
- Scaled box [0, 1]: y0 / parameter / protocol variables linear by bounds, log10 when lo > 0 and hi/lo >= 100.
  Free times use stick-breaking s_n = u_n, s_i = s_{i+1} u_i, t_i = lo + (i-1) m + (hi - lo - (n-1) m) s_i, u in
  [0, 1]^n, m = min_spacing or 1e-6 (hi - lo) (Candidate needs strictly increasing times): spacing is the box bound
  u_i = 1. (auto, researched: PEtab / D2D log10 for positive rates; rejected: sort(u) (kinks for m > 0) and SLSQP
  gaps with a sum constraint; DA: low-end conditioning -> test an optimum in the lower decile)
- `optimiser` whitelist "lbfgsb" (default) / "slsqp" / "tnc" -> scipy.optimize.minimize with bounds and jac,
  other names ValueError; `n_steps` -> maxiter. History via `callback(xk)` looking up the wrapped objective's cached
  value; the wrapper also tracks the best finite point. (auto; DA: arbitrary methods have other callback / maxiter
  semantics)
- Time gradient for DOptimal / AOptimal without target: dPhi/dt_k = sum_o 2 r_ko j_ko^T G dj_ko/dt_k, G = dPhi/dF
  ((F+P)^-1, x 1/2 with prior, for D; (F+P)^-2 for A), r the allocation replicates; dj/dt by central differences of
  the weighted rows (`_jacobian_rows`, sqrt(w) dy/dtheta incl. the prediction-dependent weights / variance term) on
  two uniformly shifted copies of the grid (t +- h, gaps unchanged; 2 extra solves per candidate whatever n),
  h = 1e-3 (hi - lo), second-order one-sided (t, t+h, t+2h) for points with t - h < 0, same integrator. Deviates from
  "exact from the sensitivity RHS": that needs Hessians of readouts g(x, theta, t); exact route is a follow-up.
  The skeleton's direct `forward_sensitivities.time_course` call (ignores protocol / scenario / noise) is dropped.
  Guarded by a test against full FD of the criterion with relative noise and variance_term=True. (auto, researched:
  no tool does FD across time, free-time tools get exact derivatives from collocation / multiple shooting, FD error
  ~ rtol/h; DA claimed the weights' t-dependence is missed — it isn't, the shifted rows carry sqrt(w(y(t))); rejected:
  FD of the criterion for every time, 2n solves)
- All other criteria and all non-time variables: central FD of the criterion in u (scaled) space, step 1e-3,
  one-sided at the box bounds, no neighbour-gap cap (stick-breaking keeps the order). (auto, researched: Huan &
  Marzouk SAA + quasi-Newton with fixed samples)
- CRN for free times: the stochastic criteria key a free time's cells by its index (via the template's start time,
  a private field set by `_with_values`) instead of the float time, so `_cell_hash` draws stay fixed while times move.
  (auto; DA: `_cell_hash(candidate, float(time), obs)` made FD / line search pure MC noise)
- Starts: start 0 = the user's Free values (ValueError if they violate spacing), the rest Latin hypercube in t /
  value space mapped to u. A failing start point (simulation failure or -inf criterion) is resampled from the rng up
  to 10 times (the user start is only marked failed). Mid-run failure -> +inf with zero gradient; the best finite
  evaluated point is kept, scipy's status is not trusted (it reports CONVERGENCE after an inf line-search step).
  All starts failing -> ValueError with the first error. Starts run sequentially, `seed` only drives the LHS.
  (auto, researched: fides / pyPESTO history_beats_optimizer, D2D LHS restarts; rejected: parallel starts, memory
  bound + nested pools in `information`)
- Distinct optima: per template, runs ranked by criterion and merged when max |du| < 1e-2. `Design.candidates` = all
  distinct optima of all templates as fixed Candidates ranked by score (the best optimum of a template keeps its
  name, further ones `"<name>#<k>"`), `best` = the first, `allocation` = Allocation.whole([best]), `table` one row
  per optimum indexed by name (score, cost, template, start, iterations, converged, failed, one column per free
  variable `<path>`, times as `times[i]`), `history` long (template, start, iteration, criterion). (auto)
- Tests: y = exp(-k t), one free time, D-optimal -> t* = 1/k (also with log transform); 3 free times for 1 parameter
  (more times than support points); an optimum in the lower decile; gradient vs full FD (relative noise); spacing
  respected; Free validation; information / batch / to_condition reject Free; Eig with free times deterministic
  across calls. `_flow_continuous` becomes a real test up to `train_policy` (#271). Notebook §9 gets a section
  (free times + y0 vs the discrete batch design).
Fold-ins:
- `_profile._has_free` (_profile.py:415) — deleted, replaced by `_require_fixed`.
- `_require_fixed` in `information` / `batch` — part of #270, see above.
Not folded in (auto):
- `prediction_band(method="integrated")` saturation failures — size M, left for a later run.
- Notebook step 6 (repeat loop) — size M, left for a later run.
Devil's advocate: folded in: CRN keyed by time index (was float time); independent templates with optima as
  suffixed Candidates (was joint + best run only); evaluation kwargs + sample parameters on `optimise` (SIGNATURE);
  chokepoint guards; optimiser whitelist + wrapper history; FD in u without a gap cap; lower-decile and
  over-sampled tests. Rejected: "analytic time chain misses dw/dt" (shifted rows carry it; equality test added);
  gap parametrisation (stick-breaking kept, auto); per-candidate row caching / parallel starts (auto, v1 sequential).
Start here:
- src/mxlpy/design/_free.py:14 — Free: __post_init__ validation, size.
- src/mxlpy/design/_candidate.py:59 — Candidate: re-declare fields `| Free`, defer time checks; `_require_fixed`.
- src/mxlpy/design/_continuous.py:36 — optimise (+ SIGNATURE kwargs), _free_variables, _with_values, _multistart
  (LHS + stick-breaking), _objective, _time_gradient (shifted rows + G), _fd_gradient, _local_optimum.
- src/mxlpy/design/_information.py:79 — `_cell_hash` callers: index key for free times; `information` guard.
- src/mxlpy/design/_criteria.py:152 / 179 — dPhi/dF for DOptimal / AOptimal (private).
- src/mxlpy/design/_profile.py:415 — drop `_has_free`.
- Dependents to keep working: #271 (`_gradient_eig.py`: Free / _free_variables / _with_values), `_flow_continuous`
  (tests/test_planned_api.py:178).
- Files to read: _continuous.py, _free.py, _candidate.py (24-170), fit/abstract.py (Setting, Condition,
  _check_scenario), _information.py (Allocation ~120-170, information 657, _predict 976, _jacobian_rows 1005),
  _select.py (Design 70, batch 112, _needs_ridge), _criteria.py, fit/losses.py (fisher_weights ~532),
  misc/mxlpy-research/features/accepted/oed_continuous_design.md, docs/design/candidate-design.md,
  docs/design/bayesian-design.md.
"""
