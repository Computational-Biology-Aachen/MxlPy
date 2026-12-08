"""Derivatives as op-tree transforms: one executor, adjoint tree pullbacks, differentiable levels and switch times.

Issue: 294
Title: feat: derivatives as op-tree transforms (#288 Phases 2–3)
Blocked-by:

The API is skeleton code in src/mxlpy (`graph.py query planned '#294'`). No issue blocks it (the C / wasm
side, #278 / #280, waits for the Phase-1 C executor and is not part of this issue).
SIGNATURE (skeleton): a new `ScenarioPullback` instead of widening `Pullback`. `Pullback` is aligned to ONE
`simulated` frame and its cotangents (`_align`, `_end`), and fit / design consume it typed as such; a tree has
several leaves with their own output clocks, so `ScenarioPullback.simulated` is a dict and its call takes
cotangents per scenario. It reuses `AdjointSensitivities` (return type), `_Method` and `_core._candidates` /
`_first_pullback`'s fallback chain, and `ScenarioPullback.leaf(name) -> Pullback` hands single-scenario
consumers (one fit condition) a plain `Pullback`. Runner method `scenario_pullback(model, scenarios,
output_times, wrt, *, columns)` (`output_times`, not `times`: the graph's name-types lint keeps `times`
array-valued). Guards keep today's behaviour: `Executor(carrier=None)`, `_key(mode=None)`,
`check_condition(differentiable=False)`, `_core._build(lowered=False)`; `GradientResidual._uses_adjoint` returns
False for scenario conditions until `_ScenarioTree` exists (the runner now has `scenario_pullback`); the protocol
forward-S gate in `_forward_problem` stays until `_forward`'s protocol branch is filled in; expression-valued
step durations (`_ops._protocol_ops`) and `Free` step ends in a protocol index (`design._free._free_locations`)
raise `planned: MxlPy #294`.
Interpretation: the decisions' "design.optimise uses these exact gradients for protocol / scenario candidates"
is planned for `Pce` (`_tree_pce_gradient`, a first-order pullback w.r.t. the design variables); FIM criteria
keep finite differences of the criterion, as their design gradient needs second-order sensitivities
(capability `second_order_sensitivities`, unchanged).
Grill decisions (2026-12-08):
- Scope (user, was: Phase 2 + levels here, switch times in a second issue): ALL of #288 Phases 2–3 in this
  issue, implemented in sub-phases with one commit series each:
  2a unify executors; 2b adjoint transform + tree pullback + scenario_pullback; 2c protocols on the op tree
  (forward S for protocol fits); 2d consumers (fit / identify / design); 3a differentiable levels;
  3b differentiable switch times. #278 / #280 (C / wasm) are NOT in this issue: they wait for the Phase-1 C
  executor, as does the C side of everything here (Python executor only; the per-op VJP structure must map
  1:1 onto C later). JAX executor out of scope.
- 2a: `_ops.Executor` becomes the only op semantics, with a pluggable derivative carrier (none / forward S /
  adjoint-recording); `_conditions._Run` folds into it. FIRST commit: a golden-equality test of every existing
  fit condition's residuals and forward S (and `analysis.execute` outputs) before vs after the refactor, so the
  merge is provably behaviour-preserving (DA).
- 2b adjoint = transform over the op tree from per-op local VJPs built on the existing per-backend pullbacks
  (discrete adjoint on compiled Native Radau/LSODA, continuous adjoint Python/scipy). Per-op VJP signature:
  takes cotangents at the op's output points (t_eval rows, incl. interior points) PLUS a cotangent on the
  op's final state, returns (λ at op start, θ-gradient) (DA). λ(t0) is read directly from each backend (free
  for the discrete tape; the continuous adjoint reads λ(t0) instead of adding N_x all-zero quadratures —
  researched: CVODES and SciMLSensitivity return du0 = λ(t0)). Fallback only where a backend can't expose λ0:
  wrt = θ ∪ all states.
- Shared `from` prefixes: tree pullback, summing leaf cotangents (state λ + parameter gradients) at `from`
  branch points, ONE backward pass per prefix (spec). The fit's adjoint gradient groups conditions with a
  shared root into one tree pullback (new cross-condition step in fit/_gradient). Prefix forward tapes are kept
  for the backward (bounded by max_tape_bytes; TapeTooLarge → continuous adjoint via the existing fallback
  chain). (researched: AMICI repeats the preeq adjoint per condition, D2D copies preeq forward S — no tool
  shares the backward pass; summing is exact because a prefix's pullback is linear in its cotangent.)
  Rejected: hybrid forward-S prefix + leaf adjoint (contradicts the spec and the dispatch: adjoints are picked
  for large n_θ, then the prefix would pay n_x·n_θ forward S).
- Exactness (DA): with `discrete_adjoint` the gradient is exact for the computation as split into ops (fresh
  IVP per op, ADR 0015), i.e. for `pullback.simulated`, not for `Simulator`'s continued-integrator protocol.
  Say so in the docstrings; gradient tests use tight tolerances so FD agreement is meaningful.
- Dispatch: scenario `method="auto"` = existing `uses_adjoint(model, n_wrt, integrator)` rule (Native →
  discrete adjoint; else thresholds); LM / Jacobian fits keep forward S; models with events → whole-tree FD
  with warn-once (unchanged). Prefix cache key gains the derivative mode (it already has wrt).
- 2c protocols (user: lower, keep Native fast path): protocols lower onto the op tree (SetValues +
  IntegrateTo per step, fresh IVP per step — researched: CVODES/AMICI/D2D all reinit at known switch times) for
  forward S (lifts "protocol fits don't support forward sensitivities yet") and for the generic adjoint. The
  Native segmented discrete-adjoint path (`_discrete.forward(segments=…)`, one C call, one tape) stays as a
  recognised fast path for pure parameter-step protocols until the Phase-1 C executor, then is deleted.
  `Simulator.simulate_protocol_time_course` unchanged. Protocol-path FD (`_protocol_finite_difference`) stays
  only for events.
- SetValues adjoint: set states λ_in = (∂e/∂x)ᵀ λ_set + λ_untouched (untouched excludes the set coordinates);
  θ-grad += (∂e/∂θ)ᵀ λ_set. `initialise=True` runs initial assignments whose chain rule the caller already
  applies — no double counting; state it in the docstring (DA). Push/Pop/Restart/Emit/Discard: no derivative
  effect beyond which parameter values apply and where cotangents are placed.
- ToSteadyState: forward IFT (exists), adjoint = transposed IFT (one transposed solve per tree) with the
  conserved totals of the incoming state; singular Jacobian / failed steady state → condition failure (Result
  error) as today, no FD. Docstring: the IFT gradient is exact only at a converged fixed point (DA).
- 3a levels: scenario / protocol-step parameter values and SetValues values may be expressions over fitted
  parameters (as PEtab v2 targetValue expressions; researched); chain rule through ∂g/∂θ. The overlap rule
  (`_check_overlap`) is relaxed only for expressions: a CONSTANT set over a fitted name stays an error
  (θ would be silently dead) (DA).
- 3b switch times (user: MxlPy-side, schema later): bound via `design.Free` and via expression-valued step
  durations in Python-built scenarios / protocols (lowering evaluates the duration as a Value). Allowing
  `param.` in step durations in analysis FILES is a follow-up in mxl-schemas, not blocking. Rule: every op
  boundary is a switch time in absolute output time; data times stay fixed; jump term
  d/dτ = λ(τ⁺)ᵀ((∂g/∂x)·f(x⁻,p⁻) − f(x⁺,p⁺)) (g = state reset of a SetValues at τ; forward:
  S⁺ += ((∂g/∂x) f⁻ − f⁺) dτ) (researched: AMICI stauB). Optimiser / design.Free sees durations (bounds ≥ 0,
  `min_spacing`), internally cumulative: a duration moves every later boundary, and a prefix's end moves its
  children's local clocks (chain through `start_offset` / `output_window`) (DA). Observation exactly on a switch
  keeps MxlPy's convention (a time point on a step's end belongs to that step = left limit; AMICI uses the
  right limit); the objective is non-smooth where τ crosses an observation time — documented.
  design.optimise uses these exact gradients for protocol / scenario candidates instead of FD.
- Verification: gradients vs central FD, relative errors with the metric stated, over trees with `from`
  branches, SetValues expressions over states and parameters, a ToSteadyState prefix with a conserved moiety,
  protocols (generic and Native fast path), level and switch-time fields, per backend; benchmark protocol
  pullbacks before/after under a time AND memory limit.
Fold-ins:
- none (user left the fold-in question blank).
Devil's advocate: folded in — per-op VJP takes interior output cotangents; exactness statement for the split
  computation + tight-tolerance tests; golden-equality test first in 2a; derivative mode in the prefix key;
  `initialise` double-counting and IFT-at-convergence docstring notes; constants over fitted names stay
  rejected; cumulative duration chain + `from`-offset shift. Tradeoffs decided by the user: one issue for all
  of Phases 2–3 (user overturned DA's split); tree pullback over the hybrid (user kept DA); protocols lowered
  but the Native segmented fast path kept until the C executor (user kept DA); switch-time binding MxlPy-side,
  schema later. Survived DA unchanged: dispatch, ToSteadyState, SetValues rule, C/JAX out of scope.
Start here:
- tests/analysis/ (new test file) — golden-equality test FIRST: every existing fit condition's residuals and
  forward S (tests/test_conditions.py, tests/test_condition_specific.py fixtures) and `analysis.execute` outputs
  (tests/analysis/validation-ops.json) recorded before the 2a refactor, compared after.
- src/mxlpy/analysis/_ops.py:380 — `DerivativeCarrier`: the carrier protocol (mode, set_values, integrate, emit).
- src/mxlpy/analysis/_ops.py:416 — `NoDerivatives`: today's `Executor._integrate` / `_set` behaviour as a carrier.
- src/mxlpy/analysis/_ops.py:445 — `ForwardCarrier`: `_conditions._Run._set/_row/_augmented/_record/_emit` moved in.
- src/mxlpy/analysis/_ops.py:615 — `Executor.__init__(carrier=)`: `run` / `_integrate` / `_emit` call the carrier.
- src/mxlpy/analysis/_conditions.py:720 — `_execute_on_executor`: replaces `_execute` + `_Run` (delete `_Run`).
- src/mxlpy/analysis/_conditions.py:633 — `_key(mode=)`: prefix cache key gains the derivative mode.
- src/mxlpy/analysis/_ops.py:343 — `OpRecord`: per-op record (op, before/after checkpoints, output times, pullback).
- src/mxlpy/analysis/_ops.py:514 — `AdjointRecorder`: record ops; per-op pullbacks from `before`, tapes kept.
- src/mxlpy/adjoint_sensitivities/_tree.py:64 — `OpVjp` (+ `__add__`): adjoint carry (λ, θ-gradient), summable.
- src/mxlpy/adjoint_sensitivities/_tree.py:88 — `_integrate_vjp`: point + final-state cotangents → λ(t0), θ.
- src/mxlpy/adjoint_sensitivities/_tree.py:106 — `_set_values_vjp`: λ_in = (∂e/∂x)ᵀλ_set + λ_untouched; θ += (∂e/∂θ)ᵀλ_set.
- src/mxlpy/adjoint_sensitivities/_tree.py:123 — `_steady_state_vjp`: transposed IFT with conserved totals.
- src/mxlpy/adjoint_sensitivities/_tree.py:137 — `_op_vjp`: dispatch; Push/Pop/Restart/Emit/Discard bookkeeping.
- src/mxlpy/adjoint_sensitivities/_tree.py:162 — `_RecordedTree`: node + records + children from the forward run.
- src/mxlpy/adjoint_sensitivities/_tree.py:183 — `_leaf_cotangents`: leaf rows → per-op points on each run's clock.
- src/mxlpy/adjoint_sensitivities/_tree.py:194 — `_tree_pullback`: reverse walk, children summed at branch points.
- src/mxlpy/adjoint_sensitivities/_tree.py:213 — `ScenarioPullback`: `__call__` (per-scenario cotangents), `leaf`.
- src/mxlpy/adjoint_sensitivities/_tree.py:296 — `scenario_pullback`: lower, record forward, return the pullback.
- src/mxlpy/runners.py:160, 362 — `scenario_pullback` (protocol + `_IntegratingRunner`): done, forwards to it.
- src/mxlpy/analysis/_ops.py:210 — `protocol_ops`: Simulator protocol → SetValues + IntegrateTo per step.
- src/mxlpy/adjoint_sensitivities/_tree.py:261 — `_native_fast_path`: Native pure parameter-step protocols.
- src/mxlpy/adjoint_sensitivities/_tree.py:273 — `_protocol_tree_pullback`: generic protocol adjoint over ops.
- src/mxlpy/adjoint_sensitivities/_core.py:1367 — `_build(lowered=)`: `_time_course_pullback` passes
  `lowered=not _native_fast_path(...)`; `_protocol_finite_difference` only for events.
- src/mxlpy/analysis/_conditions.py:741 — `protocol_sensitivities`: forward S of protocols via `ForwardCarrier`.
- src/mxlpy/fit/_gradient.py:619, 211 — `_forward` protocol branch; then drop the `_forward_problem` protocol gate.
- src/mxlpy/fit/_gradient.py:690 — `_shared_roots`: group scenario parts by the root of their `from` chain.
- src/mxlpy/fit/_gradient.py:704 — `_ScenarioTree`: one `scenario_pullback` per group, loss on its `simulated`.
- src/mxlpy/fit/_gradient.py:499, 554 — `_uses_adjoint` scenario early return → dispatch; `_pullback_of` branch.
- src/mxlpy/fit/_joint.py:137 — `_JointGradient.gradient`: hand scenario groups to `_ScenarioTree`.
- src/mxlpy/analysis/_model.py:128 — `value_gradient`: symbolic ∂g/∂params, ∂g/∂vars (replaces `_Run._row` FD).
- src/mxlpy/analysis/_conditions.py:243, 268, 273 — `check_condition(differentiable=)`, `_constant_sets`,
  `_relaxed_overlap`: expressions over fitted names allowed, constants over them still rejected.
- src/mxlpy/analysis/_ops.py:234 — `_protocol_ops` guard: evaluate expression-valued durations as Values.
- src/mxlpy/analysis/_switch_times.py:53 — `duration_values`: durations as Values, ≥ 0.
- src/mxlpy/analysis/_switch_times.py:71 — `boundaries`: cumulative τ and dτ/d(durations).
- src/mxlpy/analysis/_switch_times.py:82 — `offset_derivatives`: `from`-offset shift of children's clocks.
- src/mxlpy/analysis/_switch_times.py:91, 96 — `forward_jump`, `adjoint_jump`: jump terms at a switch.
- src/mxlpy/design/_free.py:91 — `_free_locations` guard: `Free` step ends → `durations.<row>` blocks.
- src/mxlpy/design/_gradient_eig.py:355, 522 — `_pce_gradient` guard → `_tree_pce_gradient` for protocol /
  scenario candidates and free durations (scenario_pullback per sample).
- Last: verification per the decisions (gradients vs central FD, relative errors with the metric stated, per
  backend, trees with `from` branches, ToSteadyState prefix with a conserved moiety, protocols generic + Native
  fast path, level and switch-time fields); benchmark protocol pullbacks before/after under a time AND memory
  limit; flip `test_scenario_pullback_is_planned` and make the `_flow_294_*` checks real.
- Dependents to keep working: #233 (staggered CVODES S layout of `forward_sensitivities`, `_resume`); #278 / #280 /
  #288 Phase-1 C executor (per-op records and VJPs map 1:1 onto C ops); `design.optimise` (tests/
  test_design_continuous.py, test_design_gradient_eig.py); `identify.Prediction` / `prediction_jacobian` via
  `GradientResidual._forward`; tests/test_planned_api.py `_flow_294_scenario_pullback`, `_flow_294_op_vjp_chain`,
  `_flow_294_fit_grouping`, `_flow_continuous`; `graph.py check` / `lint` / `query planned '#294'` empty.
- Files to read: src/mxlpy/analysis/_ops.py:60-330 (ops, lower), 600-870 (Executor); analysis/_conditions.py:
  96-290 (offsets, overlap rules), 330-720 (_State/_Sens/_Run/_key/_execute/simulate/sensitivities);
  forward_sensitivities/_core.py:222-240 (_Setup), 278-340 (_chain_factors, _setup), 388-400 (_assemble),
  504-560 (_resume, _steady_state_sensitivities), 675-700 (_fd); adjoint_sensitivities/_core.py:96-135
  (AdjointSensitivities), 276-320 (_segments), 482-610 (Pullback), 630-760 (_discrete_pullback,
  _continuous_pullback), 1042-1110 (uses_adjoint, _candidates), 1185-1500 (protocol pullback, _first_pullback,
  _build, _protocol_finite_difference), 1640-1860 (steady_state_pullback, _adjoint_steady_state);
  adjoint_sensitivities/_discrete.py:407-565 (Tape, forward with segments); runners.py:115-175, 300-400;
  fit/_gradient.py:110-240, 480-690; fit/_joint.py:83-180; fit/residuals.py:160-195; design/_continuous.py:
  74-135, 335-390; design/_gradient_eig.py:354-420, 517-600; design/_free.py:20-120;
  mxl-schemas ADRs 0012 / 0015 / 0016.
"""
