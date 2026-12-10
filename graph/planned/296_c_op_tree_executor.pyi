"""One C op-tree executor shared by MxlPy (mxlpy-native) and mxlweb-core (wasm): #288 Phase 1.

Issue: 296
Title: feat: C op-tree executor shared by MxlPy and mxlweb-core (#288 Phase 1)
Blocked-by:

No skeleton code exists for #296 (`graph.py query planned '#296'` is empty from the start), so this header is the
whole spec. Sources: ADR 0015 (`docs/adrs/0015-executable-analyses.md`, §2 and §4), mxl-schemas ADR 0012 / 0016
(`from` semantics), the Python reference `analysis/_ops.py` (`lower` 357, `ForwardCarrier` 616, `Executor.run` 1312,
`_edit` 1378, `_set` 1391). #288 was closed with Phase 0.
Purpose (user, 2026-12-10): the main benefit is not MxlPy speed but that mxlweb (green-sloth AND mxl-web) runs the
same executor as MxlPy, with consistency tested. The TS analysis interpreter lives in **mxlweb-core**, not in
green-sloth (user).
Done = every slice below has landed and is pushed, the conformance vectors pass in mxl-solvers, mxlpy-native,
MxlPy and mxlweb-core, mxl-e2e compares MxlPy with mxlweb-core on every green-sloth analysis, mxlpy-native 0.11.0
(ABI 9) is on PyPI and MxlPy requires it, green-sloth's `src/lib/validation/run.ts` is deleted, and the TODO.md
entry is deleted (the adjoint hand-off survives as a Phase 2 entry, see below).

Grill decisions (2026-12-10):
- Scope: build all of ADR 0015 §4: the C executor, a one-call `run_tree` for execute / scans / fits in mxlpy-native,
  op-tree experiments in the compiled LM loop, and the mxlweb-core port. No profiling go/no-go gate (user, was:
  profile the Python executor first and only dispatch execute/scans to C if Python glue is >20% of wall time).
  The time + memory limited benchmark (C vs Python executor: a fit with `from` conditions and an `execute` run)
  still goes in the commit body, but it does not gate.
- Executor contract (C, mxl-solvers, new `c/op_tree.{h,c}`): mirrors the Python `Executor` op by op. Each
  IntegrateTo / ToSteadyState is a fresh IVP from the checkpoint. Ops are not coalesced. The clock is local
  (0 after Restart), and Emit shifts the offset by the last output time. A time point on a step's end belongs to
  that step (left limit). Zero-length steps are dropped. It runs **one structure per call**: the host (Python or
  TS) splits the tree at Edit and maps the checkpoint with `_edit` semantics (variables / parameters kept by name,
  new ones from the edited model's defaults).
- Wire format: flat arrays. Nodes are in preorder with a parent index and an op range per node. Each op is an
  opcode plus int/double argument offsets, and the output grid holds the times per IntegrateTo (the host expands
  `steps` to a grid). Times are numeric: the host resolves expression times (`start` / `end`, `param.` durations)
  before the call. Two slots are reserved now and unused in Phase 1 so that Phases 2 and 3 need no new ABI: a
  per-op "record tape" flag (adjoint) and a per-op time-derivative slot (dτ/dθ, differentiable switch times).
  The executor state lives in a context struct, with no globals beyond the model handle (see "Edits in fits").
- Outputs: C returns state rows (plus S rows when sensitivities are on) at each Emit's grid / keep, plus the final
  checkpoint (x, S, parameters) of every node that has children. The host computes derived values, `ddt.` and
  frames, as `mxn_eval_rows` / `get_combined` do today.
- SetValues: the host compiles every non-constant SetValues op into a function `(x_in, θ) -> values` with its
  gradient w.r.t. both the incoming state and θ, so S carries through the op (`init.x = 2*param.k`, `x = 2*x`). It
  uses the codegen each host already has: llvmlite in MxlPy, and mxlweb-core `modelIr.ts` (alongside
  `buildDerivedGradGraph`). Constant assignments are (index, value) pairs. `initialise` calls the compiled
  initial-values function and its chain (`_chain_factors` in Python). The new codegen in both hosts is explicit
  work. (researched: AMICI's PEtab-v2 importer and D2D compile condition expressions into the generated model;
  host-side resolution (SED-ML) is never used for fitting) (user kept; DA proposed constants-only C)
- Derivatives in Phase 1: values and forward sensitivities only.
  - IntegrateTo uses the augmented / CVODES-sens system from the carried (x, S), as `ForwardCarrier._resume`.
  - SetValues rows come from the compiled gradients.
  - ToSteadyState integrates to steady state with the same criterion as the Python reference (`tolerance`,
    `rel_norm`; no Newton in Phase 1). Its sensitivities use the implicit function theorem with the conserved
    totals of the incoming state, as `_steady_state_sensitivities`. The host passes the conservation / link
    matrix, so the C side does not reduce the model. (researched: D2D's `arSteadyState` simulates a shared
    steady-state condition once and copies it into the targets, and its IFT needs conserved moieties handled;
    AMICI and RoadRunner use Newton with an integration fallback; pyPESTO warm-starts from the previous
    iteration)
- Adjoint / #294 hand-off moves to Phase 2 (user): `_tree._native_fast_path` stays. Mapping `_op_vjp` /
  `OpRecord.shift` onto C ops and deleting the fast path become one Phase 2 entry in TODO.md (adjoints as op-tree
  transforms), using the reserved wire slots. (DA: it pulled Phase 2 forward and would have forced another ABI
  bump.)
- Edits in fits (user): the C fit session gets a **model table**. The global `mxn_set_model` single model is
  replaced by model handles (part of ABI 9), each op-tree experiment names its structure, and fits whose
  conditions carry different root edits run fully in C (D2D-style multi-model fits). A fit experiment whose
  `from` chain changes structure below its root goes to the Python executor path. In execute, the host split
  handles any structure change. (researched: PEtab v2 and D2D use one model per experiment and no in-simulation
  switch; AMICI rejects multi-model problems; 7 of green-sloth's 18 validation analyses use `edits`, and none uses
  `from` yet)
- C LM loop: `exp_walk` becomes the executor. Existing `ExpProblem` experiments (time courses with
  piecewise-constant overrides, steady states) are lowered to op trees inside C, so there is one walk
  implementation and `fit_init`'s flat layout stays for mxlweb-core's current FitSession. A new `fit_init_tree` /
  `mxn_fit_init_tree` takes op-tree experiments. Every shared `from` prefix runs once per objective evaluation
  (depth-first walk, checkpoint stack with S). Priors, bounds (lmder_bc), the cancel hook and the single session
  are unchanged.
- Failures (user): a failed op marks its node failed and skips all its descendants, with a status code per node.
  The host maps codes to `ScenarioFailed` / `allowFailure` as today. In the C LM loop, a failed evaluation is a
  **rejected step**: raise λ / shrink the step and retry, up to a cap; a failure at x0 raises with the failed
  scenario's name. This covers both old ExpProblem and op-tree experiments, and replaces EXP_PENALTY = 1e3
  residuals. BEHAVIOUR CHANGE (commit `!`, release-note line): compiled fits that used to sit on a penalty
  plateau now retry or raise. (researched: pyPESTO, D2D, COPASI and DiffEqParamEstim return inf for the whole
  objective; scipy TRF shrinks the trust region on non-finite steps) (DA: the plan had kept the penalty against
  its own research)
- Eligibility: `_c_eligible(tree)` sends to the Python executor (debug log, no warning) anything with
  state-dependent events, anything Native can't compile, expression times that depend on fitted parameters (shift
  terms, Phase 3), and fit experiments with an Edit inside a `from` chain. All mxl-solvers solvers are supported
  (RADAU5, DOP853, DOPRI5, LSODA, CVODE BDF/Adams).
- MxlPy dispatch: with a Native integrator, the Python `Executor` sends eligible single-structure subtrees to
  `run_tree` (NoDerivatives and ForwardCarrier). Scenario fit conditions with a Native runner use the C LM loop
  through `fit/_native.py`. The Python executor stays the reference and the fallback.
- mxlweb-core (user: wasm C + per-op fallback): a new `./analysis` export is the port of green-sloth's
  `src/lib/validation/{run,ops,helpers,expr,eigen,compare,decimate,types}.ts` (scenarios, `from`, scans, MCA,
  stability, ops / derive, the named-ops registry) and adds `from`. Op trees run behind an executor interface
  with two implementations:
  - the wasm C executor, one call per single-structure subtree;
  - a generic per-op executor over the existing `Simulate` callback, for mxl-web's pure-JS and Pyodide backends.
  Both run the conformance vectors. green-sloth and mxl-web import it, and green-sloth's run.ts and friends are
  deleted. The wasm size check (fail if cvode.wasm grows by more than 50%) applies. (researched: COPASI.js
  exposes a one-call protocol entry plus per-step calls; Tellurium interprets SED-ML per op)
- Conformance vectors: JSON in mxl-solvers `tests/conformance/`. Each vector names a small C-defined test model
  and holds the op tree, the initial checkpoint, the expected rows (states and S) and its own tolerance
  `|a-b| <= rtol*|b| + atol` (default rtol 1e-6, atol 1e-9, loosened per vector for stiff / steady-state cases).
  **Most** cases have closed-form solutions; the rest come from the Python executor at rtol = atol = 1e-12
  (generator script in MxlPy `scripts/`). Cases must cover: left-limit rows, zero-length steps, a `from`
  branch, Push/Pop, `initialise`, an expression SetValues reading `init.`, a conserved-moiety steady state
  (IFT with the link matrix), a failure skipping descendants, and every solver id. The vectors are vendored with
  the C; mxlpy-native, MxlPy and mxlweb-core (wasm and per-op) run them. (researched: SBML Test Suite
  `|C-U| <= Ta + Tr|C|` per case, analytic or agreed by two tools; AMICI atol 1e-10, rtol 1e-5)
- ABI / release (user): MXN_ABI_VERSION 8 → 9 together with MxlPy's NATIVE_ABI (`mxn_solvers.c:30`,
  `mxlpy_native/__init__.py:21`, `integrators/_native/backends.py:22`) and the wasm ABI check
  (`backends.py:103`). mxlpy-native 0.11.0 goes to PyPI as part of done (as #233 did with 0.10.0). The MxlPy/C
  slices don't wait for the TS slice.
- Slice order: mxl-solvers (executor, vectors, LM rejected step, ExpProblem lowering; push) → mxlpy-native vendor
  + `run_tree` / model handles / `fit_init_tree` (ABI 9) + 0.11.0 → MxlPy codegen for SetValues, dispatch, fit
  conditions, pin, solvers.wasm rebuild (`scripts/build_native_wasm.sh`) → mxlweb-core re-vendor + `./analysis` +
  wasm executor + per-op fallback → green-sloth / mxl-web consume it (via `sync.sh`, lockfile re-pin) → mxl-e2e
  MxlPy vs mxlweb-core comparison.
Fold-ins:
- mxlweb-core re-vendor (CVODES + lmder_bc, TODO.md §11): done in the mxlweb-core slice; the wasm size check
  applies.
- mxl-schemas `param.` expressions in protocol step durations: schema change plus fixtures, and supported by the
  mxlweb-core interpreter. C sees numeric times (resolved by the host); MxlPy already binds them.
- green-sloth#124 / mxl-schemas#4: mark green-sloth#124 ready once mxl-schemas#4 is in (follow-on of the TS
  slice).
- Not folded in: the flaky `test_native_models_with_equal_content_share_the_code[wasm]` (only if `_GENERATED`
  changes), and the #294 `Candidate.min_spacing` duration follow-up.
Devil's advocate (9 points):
- Folded in silently:
  - most conformance vectors closed-form, not "a few";
  - a conserved-moiety steady-state vector;
  - MxlPy/C release not gated on TS;
  - benchmark named in the done criteria.
- Tradeoffs the user decided:
  - profile-first gate (overturned: build all, since mxlweb consistency is the point);
  - TS per-op-only (overturned: wasm C + per-op fallback);
  - constants-only SetValues in C (overturned: compiled value + gradient);
  - mixed-structure fits to Python (overturned: model table in the C fit);
  - adjoint in Phase 1 (critique kept: moved to Phase 2, wire slots reserved);
  - 1e3 penalty (critique kept: rejected step).
Progress (2026-12-10, first impl session):
- Landed: mxl-solvers c760c3c + 0173147 (executor `c/op_tree.{h,c}`, handles + flat `ot_run_tree`
  `c/op_tree_host.c`, `jacobian_init_tree` over `c/fit_tree.c`, ExpProblem lowered onto ot_run, rejected
  steps, 11 closed-form vectors, design note `docs/design/op-tree.md`; vendor.sh also strips `tests/`);
  mxlpy-native f9124df + ab56e87 (`mxn_model_*`, `mxn_run_tree`, `mxn_tree_*`, `mxn_fit_init_tree`,
  `mxn_fit_failed_experiment`, ABI 9, 0.11.0 on PyPI; vectors through the binding); MxlPy: `analysis/_native_tree.py`
  (value-only `execute` trees of Native / NativeOrScipy in one C call per structure, SetValues expressions
  compiled as pre functions, NativeOrScipy trees with a failed node re-run in Python), vectors through MxlPy's
  codegen + marshalling on llvm and wasm, C == Python executor bit for bit, solvers.wasm rebuilt, fit -9 / -4.
- Review fixes: zero-length IntegrateTo and Native's analytic / reused Jacobians run in Python; Native's
  `nmax` reaches C; one Native settings resolver (`_native_tree.solver_settings`, also the fit's); the fit entry
  point has the reserved op slots too; rejection cap 8 (MINPACK's xtol test ended runs after ~10 rejections).
- Measured (don't redo): golden executor scenarios, C 13.1 ms vs Python 17.2 ms (median of 30, interleaved).
- Deviations: a compiled fit whose start fails is a `FitFailure` (not a raise), like a start outside a prior's
  support, so multi-start keeps its other starts. In execute, structure changes below a root (stage chains
  with edits) run the whole root tree in Python instead of a host split (follow-up). The D-entry for
  `docs/DESIGN.md` waits: that file is part of the uncommitted DE-suite design in mxl-solvers.
- Open: ForwardCarrier dispatch to `run_tree` (S rows, SET
  gradients, chain factors, switch-time shifts stay in Python or become Phase 3); scenario fit conditions in
  the C LM loop (`fit/_native.py` → `mxn_fit_init_tree`, multi-structure handles); mxlweb-core slice;
  green-sloth / mxl-web consumption; mxl-e2e comparison; fold-ins.

Start here:
- misc/mxl-solvers/c/fit_experiments.{h,c} (`ExpProblem`, `exp_walk`) — become a lowering onto the new
  `c/op_tree.{h,c}` executor. Design note in `docs/design/` and a D-entry in `docs/DESIGN.md`. Also fix the
  dangling `docs/adrs/0009-fit-experiment-kinds.md` reference in fit_experiments.h.
- misc/mxl-solvers/c/jacobian_wrapper.c, fit_wrapper.c — rejected-step handling instead of EXP_PENALTY.
- pkg-py/mxlpy-native/c/mxn_solvers.c — model handles, `mxn_run_tree`, `mxn_fit_init_tree`, ABI 9.
- pkg-py/MxlPy/src/mxlpy/analysis/_ops.py:1312 `Executor.run` — dispatch to C; `_c_eligible`; SetValues codegen
  in `integrators/_native/codegen.py`; `fit/_native.py` op-tree experiments.
- pkg-js/mxlweb-core/src — new `analysis/` (port of green-sloth `src/lib/validation/*`), wasm executor binding,
  `modelIr.ts` SetValues codegen.
- Dependents to keep working: `analysis.execute` goldens (`tests/analysis/test_golden_executor.py`), scenario fit
  conditions, `design.*` (OED) on scenarios, adjoint `_native_fast_path` (unchanged), mxl-e2e
  `e2e/analysis.py`, and green-sloth `validation.golden.json`.
- Files to read: TODO.md (Workflow, §11); ADR 0015; mxl-schemas `docs/adrs/{0012,0016}`; `analysis/_ops.py`
  (91–215, 357–440, 538–1190, 1233–1516), `_switch_times.py`; `forward_sensitivities` `_resume` /
  `_steady_state_sensitivities`; `integrators/_native/{backends,calls,codegen,compiled}.py`; `fit/_native.py`;
  mxl-solvers `c/{fit_experiments,discrete_adjoint,jacobian_wrapper,cvodes_wrapper}.*`, `scripts/vendor.sh`,
  `docs/DESIGN.md`; mxlpy-native `c/mxn_solvers.c`; green-sloth `src/lib/validation/*`; mxlweb-core
  `src/{workers,backends/wasm,fit,modelIr.ts}`, `src-c/`; mxl-e2e `e2e/{analysis,validation_goldens}.py`.

Grill decisions (2026-12-10, second pass: the open slices):
- ForwardCarrier dispatch: eligible trees with forward sensitivities run in C `run_tree`: S/P through IntegrateTo,
  SetValues gradients from compiled functions linked into the model module (never per-op Python/JS callbacks),
  `initialise` chain factors as the root's S/P, a parameter set to an expression over fitted parameters as a P
  row, steady states by C's IFT with the host's link matrix. Moving boundaries (dτ/dθ, Phase 3b) stay Python.
  Gate: on every golden scenario C == Python on S rows AND both == central finite differences (DA: C == Python
  alone misses a bug both share).
- Scenario fit conditions (user, was: whole fit → Python if any condition is ineligible): `fit/_native.py` stops
  rejecting `kind == "scenario"`; eligible conditions are op-tree experiments for `mxn_fit_init_tree`, and an
  ineligible one (Edit inside a `from` chain, moving boundary, …) becomes a **host experiment** in the C fit
  session: a function pointer returns its residuals and forward-sensitivity Jacobian, computed by the Python
  executor (ForwardCarrier, the same Native solver settings via `_native_tree.solver_settings`); ctypes callback
  on llvm, imported function on wasm. A failed host experiment is a rejected step like a failed C op; the cancel
  hook and priors/bounds stay in C. INFO log per fit naming each host-evaluated condition and its reason.
  SIGNATURE (C ABI): new host-experiment export → MXN_ABI_VERSION 9 → 10 with MxlPy's NATIVE_ABI and the wasm
  check, mxlpy-native 0.12.0 on PyPI (mxl-solvers `fit_tree.c` gets the experiment kind; vendor; rebuild
  solvers.wasm). Model handles: one per distinct root structure, deduplicated by content, compiled eagerly before
  iteration 1 (compile failures surface at the start), no cap. (researched: AMICI/D2D/COPASI never mix engines,
  AMICI refuses; D2D dedupes conditions by checksum)
- Rejection cap 8 stays internal; a failure at the start point is a `FitFailure` (multi-start keeps its other
  starts), for scenario conditions and host experiments too.
- Host split below roots in `execute` (values only): MxlPy and the mxlweb-core interpreter split NoDerivatives
  trees at an Edit, map the checkpoint by name (`_edit` semantics: kept by name, new from the edited model's
  defaults) and call `run_tree` per single-structure segment; replaces the whole-root-tree Python fallback. Trees
  carrying S with an Edit below a root stay Python (`_edit` doesn't remap S; S remapping is not designed). A
  golden executor scenario and an mxl-e2e case cover it (DA: two host implementations drift; the shared e2e case
  is the guard).
- mxlweb-core per-op fallback (mxl-web's pure-JS / Pyodide backends): values only; an analysis needing S there
  raises "needs the wasm backend". It runs the conformance vectors with solver tolerances one per-backend factor
  below the vector's (default 1e4, floored at 1e-12 so stiff vectors don't stall) and an explicit per-backend skip
  list (S vectors, unsupported solver ids) printed in the test output. (researched: AMICI's SBML suite tightens
  per backend by 1e4 / 1e2 and skips via NotImplementedError; BioSimulators skip exceptions) (DA argued for
  wasm-only; user kept the fallback)
- Cancel in the browser: like FitSession: one `run_tree` call per single-structure subtree / scenario, cancel by
  not sending the next, `worker.terminate()` as the hard stop. No C-side polling, no SharedArrayBuffer (no site
  is cross-origin isolated; GitHub Pages can't set COOP/COEP). (researched: Pyodide's SAB interrupt buffer needs
  isolation; COPASI.js only terminates)
- mxl-e2e MxlPy vs mxlweb-core on every green-sloth analysis: both sides on the same C solver and settings at
  solver rtol = atol = 1e-10, compared at the Emit grid points each side computes (no resampling). Metric per
  column: max |a-b| / (|b| + 1e-10·max|column|) <= 1e-7, max relative error reported per analysis; a stiff
  analysis that can't meet it gets an explicit per-analysis override with a reason. (researched: builds of one
  solver differ across platforms (libm, FMA → other step sequences); SUNDIALS compares 4 digits, AMICI rtol 1e-5)
  (DA proposed a measured per-analysis baseline; user kept the fixed bound)
- mxlweb-core FitSession stays on the flat `fit_init` layout; op-tree fits in TS get a new TODO.md entry.
- `param.` step durations: backwards compatible (number | expression string), mxl-schemas minor bump + fixtures;
  the TS interpreter resolves them numerically at the current parameter values, no dτ in TS (a TS fit over a
  `param.` duration is unsupported; say so in the error).
- cvode.wasm: fail on > 50% growth of the shipped (optimized) build; report the delta in KB in the commit.
- mxl-solvers `docs/DESIGN.md` holds the user's uncommitted DE-suite design: don't commit it. The D-entry text
  goes into `docs/design/op-tree.md`; a TODO.md line tracks adding it to DESIGN.md once the user commits that.
- Eligibility table (DA): every `eligible` / `_c_eligible` reason is listed in one place (docstring or a table in
  `docs/design/op-tree.md`) and each reason has a test that it routes to Python / a host experiment.
Fold-ins (unchanged): mxl-schemas `param.` durations; mxlweb-core re-vendor (CVODES + lmder_bc, now at ABI 10);
  green-sloth#124 ready once mxl-schemas#4 is in. Not folded in: the flaky
  `test_native_models_with_equal_content_share_the_code[wasm]`, #294 `Candidate.min_spacing`.
Devil's advocate (second pass, 9 points): folded in: finite-difference gate on S; INFO log + eager handle
  compile; host split values-only (S across Edit unaddressed); floor on the tightened fallback tolerance + explicit
  "needs wasm" error; SAB cancel dropped (dead on Pages); eligibility table; D-entry tracked. Corrected: "host
  callbacks per SetValues" was a misreading (compiled into the module). Tradeoffs the user decided: whole-fit
  fallback vs mixing (user overturned: mix via host experiments); wasm-only vs fallback (kept fallback); fixed vs
  measured e2e bound (kept fixed); KB budget vs 50% (kept 50%).
Start here (remainder):
- pkg-py/MxlPy/src/mxlpy/analysis/_native_tree.py:525 `eligible` — admit ForwardCarrier; S/P marshalling in
  `call_tree` (618) / `run` (774); host split replacing `_structure_changes` fallback (435).
- misc/mxl-solvers/c/fit_tree.c — host-experiment kind (function pointer: residuals + Jacobian, status); push,
  then mxlpy-native `c/mxn_solvers.c` export + ABI 10 + 0.12.0.
- pkg-py/MxlPy/src/mxlpy/fit/_native.py:229 — drop the scenario rejection; build op-tree / host experiments,
  eager handle table, INFO log.
- pkg-js/mxlweb-core/src — `./analysis` port + wasm executor + per-op fallback (values only), host split, re-vendor.
- Dependents to keep working: `tests/analysis/test_golden_executor.py`, `test_op_tree_conformance.py`,
  `test_execute.py`, scenario fit tests, `design.*` on scenarios, `_tree._native_fast_path` (unchanged), mxl-e2e
  `e2e/analysis.py`, green-sloth `validation.golden.json`.
"""
