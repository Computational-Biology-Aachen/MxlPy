# ADR 0015: Executable Analyses Through One Op Executor (`mxlpy.analysis`)

**Status:** Accepted (Phase 0 of #288)
**Scope:** `src/mxlpy/analysis/`, `src/mxlpy/fit/abstract.py` (`Condition.scenario`), the fit residuals,
`src/mxlpy/forward_sensitivities/`

---

## 1. Context

Every backend ran time courses, protocols and steady states its own way, so each capability (protocol stepping,
forward sensitivities, adjoints, fitting) was implemented per backend and per simulation shape, and again in
mxlweb-core and green-sloth. The mxl-schemas analysis file (mxl-schemas ADR 0012) already describes what to run;
green-sloth interprets it in TypeScript and exports MxlPy notebooks from it.

## 2. Decision

- `mxlpy.analysis` reads analysis files (`from_file`) and runs them (`execute`): scenarios, scans, MCA,
  stability, and the per-scenario data handling (`deriveEach`, `ops`, `collect`, `derive`). `check` compares a
  result with stored reference series (green-sloth `validation.golden.json`). `plots` are display only and ignored.
- Scenarios lower to a private op tree (`SetValues`, `IntegrateTo`, `ToSteadyState`, branches at `from`), run by
  one executor contract `run(ops, checkpoint) -> (results, checkpoint)`. Every op is a fresh IVP from the
  checkpoint; ops are not coalesced; nothing integrator-internal crosses an op boundary. The op tree is not a
  public format.
- `scenario.from` (mxl-schemas ADR 0016, semantics pinned there) shares a prefix explicitly; it runs once.
- `Simulator` is unchanged (eager). Fits take scenarios as conditions: `fit.Condition(data, scenario=...)`.
  Scenario conditions may carry `edits` (one model copy per structure); any edit touching a fitted name
  (`removeReaction` aside: removing, replacing, clamping or adding it) is an error.
- In fits, the Python executor carries the compiled forward sensitivities of #279 in the checkpoint, so scipy's
  LM gets an exact Jacobian from compiled Native solves and the shared prefix (with its sensitivities) runs once
  per evaluation. The C LM loop learns op-tree experiments in Phase 1, on the C executor.
- The named ops (`pamNpq`, `peaks`, `ojip`, ...) and the golden comparison are private (`analysis._frame`); the
  public surface is `from_file`, `execute`, `check`, the dataclasses and `fit.Condition.scenario`.

## 3. Rationale and critique (devil's advocate, 2026-12-02)

An independent review attacked the plan before implementation. Its points and how they were resolved:

1. *Carrying compiled sensitivities is Phase 2 work pulled into Phase 0.* Kept (user decision), with the
   concrete holes closed: a `SetValues` row is the gradient of its expression (`init.x = 2·param.k` with `k`
   fitted is `2·e_k`, not a reset); `ToSteadyState` after a prefix takes the conserved totals from the
   checkpoint (`L·S`), not from the model's initial state; a private resume-from-(t, x, S) entry point is added
   to the forward-sensitivity code; events and anything not compilable fall back to finite differences over the
   whole tree with the prefix still shared; derived parameters set by a scenario are checked against the fitted
   names through the whole `from` chain.
2. *`from` was underspecified.* Clock, rows, `param.`/`init.` resolution, initial assignments, `pre.set` scoping,
   inherited structure and the pure-prefix rule are now in mxl-schemas ADR 0016. Clock follows the existing
   `stages` semantics of both green-sloth and the exported notebooks (local clock from 0, shifted output) —
   not absolute time — so time-dependent models keep their goldens.
3. *A `Scenario` taken out of its `Analysis` lost the analysis defaults.* `from_file` bakes `simulate`,
   `rtol`/`atol` and `data` into each scenario, so a scenario carries its whole setup out of its `Analysis`. As
   a fit condition it integrates with the fit's runner like every other condition (the file's method and
   tolerances are hints for `execute`'s default integrator, not part of the experiment), so pass a runner with
   the same integrator to reproduce `execute` exactly.
4. *Data handling and goldens are scope creep.* Kept in MxlPy (user decision) so green-sloth's validations become
   MxlPy conformance tests, but private; mxl-e2e's golden code calls `analysis.check` instead of a third copy.
   `responseCoefficients` expand to scenarios as in green-sloth.
5. *Hand-parsing drifts from the schema.* The parser checks the keys it executes and the semantic rules the schema
   can't express (cycles, unknown `from`, ids); the schema itself stays authoritative and is exercised against
   every green-sloth validation in mxl-e2e. No `jsonschema` runtime dependency.
6. *Edits in fit conditions.* Kept (user decision), with the stricter guard above.
7. *Exact id matching.* Ids match model names, falling back to `meta.identifiers.canonical_identifier_map`.
8. *Equivalence test design.* The executor is compared with an op-by-op `Simulator` sequence (one simulate call
   per op), not with `simulate_protocol`.

Rejected: a lazy `Simulator` facade and a public plan IR (2026-12-01 design) — every plan benefit needs the whole
experiment up front, and ADR 0012 already is the declarative description.

## 3a. Implementation review (2026-12-02)

An independent review of the Phase 0 implementation against this ADR led to:

- `analysis.check` returns a table (`error`, `tolerance`, `passed`) per golden series, so mxl-e2e no longer re-implements
  the tolerance rule; `from_dict` was dropped (`from_file` takes parsed JSON too).
- Fit conditions: `select.*` passes scenarios on, `lab.FittingLab` raises `NotImplementedError` (as augmented,
  ensemble and carousel fits do); conditions with the same root edits share one edited model, so they share compiled
  derivatives and the `from` prefix cache; the cache keeps its prefix alive, so a reused `id` can't hit; `init.` in a
  root scenario's `initial` differentiates through the initial values' sensitivities.
- Conformance with green-sloth needed JS number semantics: the executor keeps parameters as numpy floats (division by
  zero gives inf / nan), and functions generated from `.mxl.json` get a `math` module whose domain errors give nan /
  inf instead of raising — a loaded model now evaluates like its numpy source in mxl-models (matuszynska2016's
  `log10` of a Radau trial state with negative protons used to abort the run).
- Kept: fit conditions integrate with the fit's runner, not the file's method / tolerance hints (point 3 above).

## 4. Consequences

- Phase 1: C executor in mxl-solvers with conformance vectors; mxlpy-native runs op trees in one call; the C LM
  loop takes op-tree experiments; green-sloth's `run.ts` moves to mxlweb-core and is compared with MxlPy in mxl-e2e.
- Phase 2: adjoints as op-tree transforms (leaves → root, summing at `from` branch points).
- Phase 3: differentiable bound op fields (switch times, levels) for OED and protocol fitting.
