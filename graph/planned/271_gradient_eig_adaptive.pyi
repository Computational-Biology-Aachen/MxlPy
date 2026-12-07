"""Stochastic-gradient EIG bounds (PCE / ACE) and deep adaptive design (experimental).

Issue: 271
Title: oed_gradient_eig_adaptive
Blocked-by: 260, 266, 270, 256

The API is skeleton code in src/mxlpy (`graph.py query planned '#271'`).
From #266 (2026-12-05, docs/design/bayesian-design.md): NMC baseline = `Eig` (leave-one-out with
duplicate-row exclusion, `saturated` flag at log ESS of distinct rows). CRN conventions: outer indices
`default_rng([seed, 0])`, cell noise `default_rng([seed, 1, _cell_hash(cand, t, obs)]).standard_normal(n_outer)`
(`_cell_hash` in design/_information.py); `Design.table` `tied` uses `_outer_terms` for paired SEs.
From #269 (2026-12-07, docs/design/misspecification-design.md): `CorrectionDetection` scores read only the
allocation's cells (`_aligned`) and the cached rows, no fixed candidate fields; the correction-free reference is
`CandidateInformation._reference_predictions(model, sample, candidate, blocks)` (cached, raises
`_SimulationFailedError`). Network weights are always linear in `design.information` /
`identify.fisher_information` (BREAKING). `batch` skips its vague ridge for `CorrectionDetection` (`_select._needs_ridge`).
From #270 (2026-12-07, design/_continuous.py): `Free(value, bounds)` validates itself; a list value only in `times`
(y0 / parameters / protocol cells take scalars, pinned by a test). `_free_variables(c)` = `_free_paths(c)`:
(path, Free) in the order times, `y0.<k>`, `parameters.<k>`, `protocol.<col>[<row>]`; `_with_values(c, values)`
takes natural values in that order (a times block contiguous) and rebuilds the candidate via `replace` (all checks
re-run), setting `_crn_times` = the template's start times: cell noise is keyed by time index through
`_cell_hashes(candidate, times, observables)` (use it, not `_cell_hash(cand, float(t), obs)`). Scaled box:
`_blocks(c)` (`_Block.values / unit / jacobian`; stick-breaking times, log10 for lo > 0 and hi/lo >= 100).
`information` / `batch` / `to_condition` / `Allocation.whole` / `_axes` raise on Free (`_candidate._require_fixed`);
`fit.Setting` / `fit.Condition` reject Free. `train_policy`'s skeleton now pulls back through
`_times(_with_values(candidate, _start_values(candidate)))`.
Grill decisions (2026-12-07, auto):
- Pce estimator = standard PCE (Foster 2020) with the weighted cloud as prior: outer θ0_n multinomial by weight
  (CRN `default_rng([seed, 0])`), y_n = ŷ(θ0_n) + σ(ŷ)ε censored at the limits via `_outcomes` (stream (seed,));
  contrastive indices INDEPENDENT per outer draw: an (n_outer x L) multinomial index array from
  `default_rng([seed, 3])` (the skeleton's `rng`, built in `score_se`); term_n = log p(y_n|θ0_n) −
  log[(p(y_n|θ0_n) + Σ_l p(y_n|θ_nl)) / (L+1)], so every term ≤ log(L+1). Reuse `_cells`, `_outcomes`,
  `_log_likelihood*` (extend `_log_likelihood` to a 2-D index array or loop per row; cached predictions make it
  cheap). (auto, researched: DAD draws independent sets per outer, pyro nmc_eig shares; DA: sharing makes the
  per-term se ignore the set's variance → wrong `tied` → switched to independent sets.) Rejected: weights in the
  denominator (PASOA product form) — that is Eig's exact marginal without leave-one-out, O(N) per outer draw.
- `Pce.__post_init__`: `_check_sizes(n_outer, n_contrastive ≥ 1)`, seed=None → `_random_seed()` (as Eig), so
  L-BFGS / FD see a deterministic function. Terms cached in `info._cache` keyed (id(criterion), `_signature(alloc)`);
  implement `_outer_terms` (one stratum) so `Design.table` shows se / tied; `score_se` = `_value_se(terms)`.
  A single distinct parameter row raises ValueError (Eig's message). (auto)
- `Pce._saturated`: value ≥ min(log(L+1) − log 2, log ESS of distinct cloud rows) — heuristic margin, documented as
  such; test just below / above. (auto, researched: no tool has a flag; log(L+1) is the PCE cap.)
- Docs state the cloud caveat: on a cached cloud Pce is a downward-biased, cheaper (L ≪ N) relative of Eig; its
  point is analytic design gradients and sampled priors (train_policy). (auto, from DA)
- SIGNATURE/BREAKING: drop the planned `Ace` class (and its export / test_planned_api entry / docstring mention).
  ACE needs p(θ)/q(θ|y); an SMC cloud has no prior density, and on a finite cloud the exact index posterior costs
  the same O(N) as Eig's marginal, so a discrete-proposal Ace adds nothing. (auto, researched: no discrete-cloud ACE
  in the literature; rejected: keep `Ace` as a NotImplementedError stub — **human reviewer: overturn here if Ace is
  wanted**, e.g. for a future density-carrying prior.)
- optimise + Pce = sample-average approximation: fixed CRN + existing L-BFGS-B; no `optimiser="adam"` in optimise
  (spec example dropped). BREAKING (all seeded criteria, Eig included): `optimise` re-scores its distinct optima
  with an independent seed (`dataclasses.replace(criterion, seed=<from optimise's seed stream>)`) and ranks /
  tabulates by that out-of-sample value, so a fixed-draw optimum isn't reported inflated. (auto, researched:
  Huan & Marzouk 2014 SAA-BFGS ≈ SA designs, optimality gap on fresh samples; DA: not re-scoring is a silent trap.
  Rejected: `optimiser="adam"` with fresh draws per step — reseeding fights the info cache; overturnable.)
- Analytic Pce gradient in optimise: private `_pce_gradient(info, candidate, criterion, blocks) -> Array | None`
  in design/_gradient_eig.py, dispatched in `_objective` next to `_time_gradient`; None → existing FD fallback.
  Chain rule of each term through ŷ(θ, d) of every used sample (outer θ0 and its contrastive θ_nl), INCLUDING the
  pathwise dy_n/dd = (1 + dσ/dŷ·ε)·dŷ(θ0)/dd for uncensored cells, σ(ŷ) of prediction-dependent noise in every
  density, and for censored cells y fixed at the limit with log Φ differentiated analytically (boundary term
  ignored, documented). dŷ/dt of free times: central differences on the shifted grid exactly as `_time_gradient`
  (h = 1e-3 t + 1e-6 window, one-sided near 0; works for derived observables). Free y0 / parameters:
  `time_course_pullback(...).unwrap_or_err()` per distinct used sample, wrt those names (Native → discrete
  adjoint). Free protocol cells, or candidates whose simulation the pullback can't reproduce (scenario etc.):
  None → FD. (auto; DA suggested FD-only first — rejected, the user asked for pullback gradients.)
- Tests for Pce: (a) analytic linear-Gaussian ground truth (x' = θ → x = θ t, Gaussian cloud N≈2000, fixed σ):
  EIG = ½ log(1 + t²s²/σ²); Pce(L=1023) within 3 se + 2 % relative of it when EIG ≪ log(L+1); Pce(L=3) ≤ log 4;
  value increases with L. (b) decay model: Pce ≤ log(L+1), same ranking as Eig for two candidates (smoke).
  (c) gradient: analytic vs central FD of `score` at a fixed seed, ‖g − g_fd‖∞ / ‖g_fd‖∞ < 1e-3, times + y0 free,
  proportional-plus-absolute σ, no cell near a limit; censored case: finite and same sign as FD. (auto, from DA:
  Pce ≤ Eig + 3 se alone is nearly vacuous because LOO-NMC is biased up.)
- SIGNATURE: `train_policy` gains keyword-only `batch_size: int = 16`, `n_contrastive: int = 31`. Adam: lr 1e-3
  decayed exponentially to 0.1x over n_steps, betas (0.9, 0.999), eps 1e-8, bias correction; `_bound_gradient`
  returns the gradient of the NEGATIVE bound, `_adam` descends. Fresh prior draws each step from
  `default_rng([seed, step])`; seed=None → drawn. Memory: rollouts processed one at a time per step (their
  (L+1)·horizon pullbacks freed after that rollout's backward pass), gradient accumulated. Docstring states the
  cost (batch·(L+1)·horizon simulations + pullbacks per step; ≈ 4M for the defaults at horizon 4) and the cap
  log(L+1) = 3.47 nats. (auto, researched: DAD uses batch 200–2000, L 100–2000, 5k–100k steps; ours smaller for
  ODE cost. DA: defaults are hours on a toy → documented, n_steps default kept; rejected: a time-budget argument.)
- Network: per round input = the round's scaled design u (`_unit(blocks, values)`), standardised outcomes, and
  the round fraction k/horizon (so the head can learn last-round behaviour, from DA); encoder 2x32 tanh → 16-dim,
  summed over rounds (empty history → zeros); head input = [sum embedding, (len(history)+1)/horizon] → 2x32 tanh →
  sigmoid → u ∈ [0,1]^d → `_with_values(candidate, values of the blocks)`. Xavier init; output bias = logit of the
  template's start u clipped to [1e-6, 1 − 1e-6] (untrained policy proposes the start values). Outcome
  standardisation by the prior-predictive mean / sd at the start design (sd 0 → 1) folded into the first encoder
  layer at init (an initialisation, not a fixed transform). (auto)
- Rollout gradient: θ0 ~ prior per rollout plus L contrastive prior draws; full backprop through every d_t (direct
  and via y_t entering later histories); time derivatives by central differences on t ± h points appended to the
  same simulation (no extra simulations); y0 / parameter free variables via `time_course_pullback`. Free protocol
  cells → ValueError; candidates with detection limits → ValueError (v1; documented inconsistency with Pce). Priors
  need `.sample(num, rng)` (TypeError) and keys must be model parameters (ValueError). Noise = candidate.noise else
  the `design.information` default. A rollout with a failed simulation is dropped; > half failing in a step raises;
  warn once when > 1 % dropped overall; non-finite gradient → step skipped, raise if > 10 % skipped. (auto)
- `bound="sNMC"`: θ0 excluded from the denominator (−log L), an upper bound; allowed but warns that it is unstable
  for training. (auto, researched: DAD trains on sPCE only, sNMC eval-only.)
- SIGNATURE: new public `Policy.evaluate(model, prior, *, n_rollouts=256, n_contrastive=1023, seed=None) ->
  pd.Series` (sPCE, sPCE_se, sNMC, sNMC_se, dropped) — forward simulations only, no pullbacks; for comparing a
  policy with the static `optimise` design and a random baseline. Docs: pick L well above exp(expected EIG).
  (auto, researched: DAD reports both bounds with large L plus static/random baselines.)
- `Policy.__call__` validates the history (each candidate has the template's free paths; outcome DataFrame indexed
  by the round's times, columns ⊇ observables; NaN → ValueError) and returns a fixed candidate with the template's
  name; values → u via `_Block.unit` (round-trip test values → u → values). (auto)
- Tests for the policy: `_bound_gradient` vs FD on the weights with identical draws (copy the generator state),
  relative ∞-norm < 1e-3; Adam on a quadratic; tiny `train_policy` (n_steps=3, batch_size=2, n_contrastive=3,
  horizon=2, < 30 s) and `Policy.evaluate`; flip the planned-error assertions in tests/test_planned_api.py and turn
  `_flow_continuous` into a real check. Acceptance (docs/notebook, not CI): on the notebook model the trained
  policy's sPCE ≥ the static `optimise` design's sPCE − 2 se, measured and reported (with both under time + memory
  limits). Docs: Pce + train_policy section in docs/design/bayesian-design.md, marked experimental; notebook step 6.
Fold-ins:
- Stale `discrete_adjoint` capability in graph/capabilities.yaml (planned, issue #256 merged): mark it provided by
  the #256 symbols (or drop it) so `query missing '#271'` is empty.
Not folded in (auto):
- #270 follow-up `variance_term` kwargs alignment in `batch` / `next_experiment` — size S but no shared symbols.
- #270 follow-up `candidate` vs `candidates` naming — size S, a rename, no shared symbols.
- `optimiser="adam"` in `optimise` — rejected above (M).
Devil's advocate: (1) training cost/memory at defaults → cost documented, per-rollout pullback freeing, forward-only
  `evaluate`, notebook acceptance criterion; n_steps default kept (auto; rejected: time-budget kwarg). (2) shared
  contrastive set biases se/tied → independent sets (folded). (3) "Ace argument applies to Pce too" → cloud caveat
  documented; Ace still dropped (auto; rejected: NotImplementedError stub — flagged for the reviewer). (4) gradient
  silent-error paths → pathwise dy/dd stated explicitly, censored cells excluded from the 1e-3 FD test; FD-only
  staging rejected (auto); exact RHS time derivative rejected for shifted-grid differences (handles derived
  observables, matches `_time_gradient`). (5) adam drop / inflated SAA optimum → out-of-sample re-scoring in
  optimise (BREAKING, folded); adam still dropped (auto). (6) weak Eig comparison test → linear-Gaussian analytic
  test (folded). (7) dropped-rollout bias → `dropped` in evaluate + warning (folded). (8) logit at bounds, sd 0,
  inverse map, no round index → clipping, sd fallback, `_Block.unit`, round fraction input (folded). (9) saturation
  margin heuristic → documented + threshold tests (folded).
Start here:
- src/mxlpy/design/_gradient_eig.py:31 — `Pce`: __post_init__, `_outer_terms`, `_saturated`, `score_se`.
- src/mxlpy/design/_gradient_eig.py:134 — `_contrastive_bound`: independent-set PCE terms + se.
- src/mxlpy/design/_continuous.py:318 — `_objective`: dispatch to new `_pce_gradient`; optimise re-scoring.
- src/mxlpy/design/_gradient_eig.py:144-200 — `_encode`, `_mlp` (+ backward), `_init_mlp`, `_AdamState`, `_adam`,
  `_bound_gradient`, `train_policy` (return `Policy`), `Policy.__call__`, new `Policy.evaluate`; remove `Ace`.
- Dependents to keep working: tests/test_planned_api.py `_flow_continuous` + planned-error tests; design/__init__
  exports; docs/optimal-experimental-design.ipynb step 6; graph.py check / lint / `query planned '#271'` empty.
- Files to read: design/_bayesian.py:77-175 (Eig), 335-445 (_nmc_*), 515-706 (_Cells/_cells/_outcomes/_noise/
  _log_likelihood*/_value_se), 765 (_check_sizes); design/_continuous.py:57-290, 318-500, 590-760 (_Block,
  _blocks, _unit, _start_values); design/_information.py:80-150, 417-437; adjoint_sensitivities/_core.py:490-560,
  1112-1200; tests/test_planned_api.py:55-135, 200-220; docs/design/bayesian-design.md;
  misc/mxlpy-research/features/accepted/oed_gradient_eig_adaptive.md; TODO.md:131-142.
"""
