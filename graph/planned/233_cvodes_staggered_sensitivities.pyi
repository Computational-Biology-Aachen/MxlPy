"""Forward sensitivities through CVODES (staggered/simultaneous) instead of the augmented n(1+m) system.

Issue: 233
Title: feat: staggered forward sensitivities (CVODES) for stiff models with many parameters
Blocked-by:

No skeleton code exists for #233 (`graph.py query planned '#233'` is empty from the start), so this header is the
whole spec. Done = every phase below has landed, the benchmark is in the commit body, mxlpy-native 0.10.0 is on
PyPI and MxlPy requires it, and the TODO.md entries for #233, lmder_bc and the mxlweb-core re-vendor are deleted
(one new TODO.md entry for mxlweb-core's CVODES re-vendor, see phase B).

Grill decisions (2026-12-08):
- API: `sensitivities="forward"` / `forward_sensitivities.time_course(method="forward")` stay as they are. No new
  user argument.
- Selection: every CVODE method uses CVODES sensitivities, with no size threshold: Python `Sundials` (BDF and
  Adams), Native CVODE_BDF/CVODE_Adams (`forward_sensitivities/_native.py`), and the compiled fit loop. Radau (with
  its RADAU_MAX_SIZE=300 cap + FD fallback), LSODA, Scipy and Assimulo keep the augmented system
  (`_AugmentedRhs`, `shared_augmented`).
- Corrector method (ism): an internal constant, with no user argument. It starts at CV_STAGGERED; the benchmark
  decides between CV_STAGGERED and CV_SIMULTANEOUS (by size if the result splits). Research: AMICI and
  Data2Dynamics default to CV_SIMULTANEOUS, which also avoids the dense n(1+m) LU through a block-diagonal Newton
  matrix; staggered costs one extra f evaluation per step and redoes the state step when the sensitivity corrector
  fails.
- Error control: errconS on, pbar = 1 (CVodeSensEEtolerances, CVodeSetSensParams with pbar all ones, or
  CVodeSensSStolerances with the shared rtol/atol). This is the same accuracy as today's augmented path (one shared
  atol) and as AMICI, Data2Dynamics and COPASI. (user, overrides the issue's "scaled by pbar"; the rejected
  pbar=|p| makes atolS = atol/|p|, an untested cost cliff for large parameters.)
- Sensitivity RHS: always user-supplied fS, never CVODES difference quotients. sundials4py's CVodeSetSensParams
  keeps only a raw pointer, and user_data is None in its callbacks.
  - Python: `CVodeSensInit` (all directions per call: one callback, J evaluated once, J·S as one matmul plus
    df/dθ·chain from the symbolic `_Derivatives`). sundials4py 7.9.0's fS signature is `(Ns, t, y, ydot, yS: list,
    ySdot: list, _, tmp1, tmp2) -> int`; it builds lists of N_Vectors per call.
  - Native: a new compiled all-directions fS that evaluates J and df/dθ once per call. Reusing the per-direction
    augmented RHS would recompute J m times (O(m·n²) per call).
- Seeding and chain are unchanged: S(0)=0 for parameter directions, state-seeded y0 directions; initial-assignment
  parameters keep their FD chain rows (`_parameter_fd`); outputs = gx@S + gp@chain (`_assemble`). Protocols:
  CVodeReInit + CVodeSensReInit per IntegrateTo segment from the carried (x, S). Moving-boundary shifts
  (`_switch_times`) stay outside the solver as today. Events stay unsupported for forward sensitivities.
- Nonlinear solver mirrors the state solve. Python `Sundials` attaches Newton + dense for both methods today, so
  sensitivities use Newton too. Native Adams uses fixed point, so it attaches `SUNNonlinSol_FixedPointSens` via
  `CVodeSetNonlinearSolverSensStg`/`Sim`. Don't force Newton + an LU onto Adams.
- Failures: raise, with no fallback to the augmented system. The message says "sensitivity solve failed" when the
  CVODES counters show it (CVodeGetNumStepSensSolveFails, CVodeGetStgrSensNumNonlinSolvConvFails,
  CVodeGetSensNumErrTestFails) and handles the CV_*SRHSFUNC* codes. maxncf=10 for sensitivity solves (as
  `_AUGMENTED_MAXNCF`, #284); sensitivity failures share maxncf/maxnef with the states. BREAKING (behaviour): a model
  that works today with Sundials/Native CVODE + forward sensitivities may raise; commit type `!` and a release-note
  line. (user)
- mxl-solvers: replace CVODE entirely with CVODES 7.9.0. They clash on 413/414 symbols; sundials4py ships CVODES
  only. Extend `scripts/import-sundials.sh` with src/cvodes + include/cvodes + the senswrapper .c, and port
  `scripts/patches/sundials-nordsieck-tape.patch` to cvodes.c/cvodes_impl.h (same cv_zn layout, znQ/znS added).
  Plain solves and the discrete adjoint run with sensitivities off. The user asked "is it slower on
  non-sensitivity paths? If so vendor both with a prefix, else replace". With sensitivities off CVODES adds only
  per-step flag checks and allocates sensitivity memory at SensInit; a timing of 4 SUNDIALS examples (200 runs
  each) showed CVODE vs CVODES within ±5% noise, mixed sign. Gates:
  - Equal step/nfe/nni/netf counts and ≤1e-14 relative state difference against the pre-swap CVODE on the C test
    problems, plus all existing CVODE/discrete-adjoint tests unchanged. Bit-identity is not the gate (brittle
    across compilers/-O/wasm).
  - Plain native CVODE solves on the MxlPy native test models no slower than before (≤5%, median of repeats, time
    + memory limited). If this fails, switch to two copies with a symbol prefix (the user's fallback).
- Compiled fit loop: a new CVODE solver id (BDF and Adams) in fit_experiments.c / jacobian_wrapper.c, using CVODES
  sensitivities, working with the cancel hook (ABI 6) and priors/bounds. `fit/_native.py` `_SOLVERS` gains
  CVODE_BDF/CVODE_Adams; `_solver_settings` maps a runner with `Sundials(method=m)` to the compiled CVODE m. The
  default stays Radau. BEHAVIOUR CHANGE: Sundials-runner fits move from Radau to CVODE (commit body release-note
  line). (user)
- ABI: MXN_ABI_VERSION / mxlpy_native ABI_VERSION / MxlPy NATIVE_ABI 7 → 8 (new sensitivity and fit-CVODE entry
  points), shipped as mxlpy-native 0.10.0. solvers.wasm is rebuilt from CVODES (`scripts/build_native_wasm.sh`);
  the size change is reported in the commit body.
- Tests:
  - The existing analytic tests in tests/test_forward_sensitivities.py are parametrised over the CVODES paths
    (Python Sundials BDF/Adams, Native CVODE_BDF/Adams) with their current tolerances.
  - A parity test per model against a tight reference (rtol=1e-12 augmented or analytic), with a per-model bound;
    metric max over t,i of |ΔS| / (|S| + atol/rtol), stated in the test.
  - `test_forward_sensitivities_past_convergence_failures` (#284) on the CVODES path.
  - Native fit parity: CVODE id vs Radau on tests/fit/test_native_fit.py problems.
- Benchmark (in the commit body; every case under `systemd-run --user --scope -p MemoryMax=8G -p
  MemorySwapMax=0` + a 120 s per-case timeout):
  - Grid: n∈{2,20,100} × m∈{2,10,50}, plus m=200 at n=20; one nonstiff and one stiff model; Python Sundials and
    Native CVODE.
  - Compared: staggered vs simultaneous, with augmented as a capped baseline whose timeouts are recorded. The ~7×
    augmented overhead is already measured; don't redo it at scale.
  - Errors relative to an rtol=1e-12 reference. Decides ism.

Fold-ins:
- mxlpy-native 0.9.0 release (user: "actually do a release" instead of the git-rev bump). FIRST step, before any
  CVODES work: tag v0.9.0 from the current HEAD 4fa9aa5 (ABI 7, already version 0.9.0) and publish a GitHub
  release (release.yml → cibuildwheel → PyPI). Then MxlPy requires mxlpy-native>=0.9.0 in the native extra
  (pyproject.toml:96), drops the git source (:257–261), re-locks, syncs the shared venv (uv sync --frozen
  --all-extras --all-groups) and checks solvers.wasm. The CVODES + lmder_bc work goes back on a git-rev pin while
  it lands and ships as 0.10.0 (ABI 8) at the end (second release, user-approved). The 0.9.0 release goes out
  before the 0.10.0 tag. (user: two releases, was offered "one 0.9.0 after CVODES")
- mxlweb-core re-vendor + trap rebuild: early and independent of the swap. Re-vendor mxl-solvers 473a244 (still
  CVODE: the additive cancel hook `jacobian_set_cancel_fn` and `jacobian_set_priors`) with mxl-solvers'
  `scripts/vendor.sh`, and rebuild the wasm solver instance in mxlweb-core's JS loader after a trap (MxlPy rule
  since #278, `fit/_native.py:341–345` + `wasm_backend._Runtime`; the loader is not yet located, nothing in
  src/backends/wasm/*.ts matches "trap"). There are no new JS features (no prior API, no CVODES). After the swap
  mxlweb-core stays on 473a244. A new TODO.md entry: "mxlweb-core: next re-vendor brings CVODES + lmder_bc;
  cvode_wrapper.c → cvodes headers; report the cvode.wasm size change, fail if > +50%". (user)
- lmder_bc (TODO.md "Map Uniform / LogUniform priors to bounds…"):
  - Vendor cminpack lmder_bc by SHA (PR #211, merge 8e47b67daa, 2026-12-03; unreleased, latest release v1.3.16)
    into mxl-solvers c/minpack, with the MINPACK copyright already shipped. It is a projection method: frozen
    outward-pushed variables, steps snapped into the box, never evaluates outside, bit-identical to lmder with
    inf bounds.
  - jacobian_wrapper uses it with bounds in the fit's transformed (log) space. Uniform lo ≤ 0 → -inf, hi=inf →
    +inf; LogUniform → [log lo, log hi]. The Uniform/LogUniform pseudo-residual rows are dropped; Normal/LogNormal
    stay rows (`fit/penalties.py:_prior_row`, `jacobian_set_priors`). Residual count/dof no longer include those
    rows; check every chi²/dof consumer.
  - A start outside the box raises ValueError in Python before entering C (lmder_bc returns info=0 on an
    infeasible start; scipy and Optim.jl raise).
  - A parameter that ends on an active bound keeps the edge warning, and its covariance row/col is NaN instead of
    a zero variance from the zero Jacobian column. (user)
  - The Python (scipy) fit keeps penalty rows; the divergence at a boundary MAP is documented in the fit
    docstrings.
  - Tests: compiled fit vs scipy least_squares(bounds=...) on a boundary-MAP problem (the mxl-solvers
    test_fit.c `test_prior_hard_box` case should now converge on the bound instead of stopping at the xtol
    limit), and an infeasible start raises.

Devil's advocate (2026-12-08):
- Release: don't bundle an unproven solver-core swap into the irreversible first 0.9.0 wheel → release 0.9.0 now,
  CVODES as 0.10.0. The user kept the critique.
- CVODES swap: bit-identity is brittle → gate on step/nfe/nni counts + 1e-14 relative (folded in). Its "keep both
  with a symbol prefix" alternative is decided by the user's rule: replace unless the non-sensitivity path is
  slower; prefixing becomes the fallback if the ≤5% gate fails.
- mxlweb-core: don't couple it to the swap or take ungated wasm growth → re-vendor 473a244 now, CVODES later with a
  size gate. The user kept the critique.
- lmder_bc: "no parity change" was false; active-bound variance is meaningless; lo ≤ 0 in log space; dof shift →
  documented split, NaN variance, -inf mapping, dof check (folded in; NaN chosen by the user).
- Benchmark: same-rtol augmented reference is weak and the large corners time out → rtol=1e-12 reference, augmented
  only as a capped baseline, ism-focused grid, m=200 case added (folded in).
- Parity bound 100·rtol vs augmented was loose and flaky → analytic tests at current tolerances + a tight
  reference (folded in).
- Adams: don't force Newton on native Adams → mirror the state solver, FixedPointSens (folded in).
- Failures: an augmented fallback would avoid regressions → the user chose raise, marked BREAKING.
- pbar=max(|v|,1) cost cliff → the user chose pbar=1.
- Native fS per-direction recomputes J → all-directions fS (folded in).
- Fit-loop CVODE id is scope creep → the user kept it ("second native Jacobian solve" in the TODO entry) and the
  Sundials → CVODE mapping as a marked behaviour change.
- The benefit only reaches users on CVODE methods (Radau/Scipy defaults stay augmented): accepted, and said so in
  the docstrings of forward_sensitivities / Sundials / Native.

Start here (order; push each repo as it lands, per CLAUDE.md the sync.sh rule for mxl-solvers):
1. mxlpy-native v0.9.0 release from 4fa9aa5 → MxlPy >=0.9.0, drop the git source, re-lock, sync the venv.
2. mxlweb-core: vendor.sh at mxl-solvers 473a244 + trap rebuild in the JS wasm loader; npm run check/build/test.
3. mxl-solvers: import-sundials.sh → CVODES, port the tape patch, C gates (counts, 1e-14, discrete adjoint).
4. mxl-solvers: vendor lmder_bc, bounds in jacobian_wrapper (+ tests/test_fit.c), CVODE solver id with CVODES
   sensitivities + all-directions fS hook in fit_experiments.c / jacobian_wrapper.c.
5. mxlpy-native: vendor.sh, ABI 8, entry points (sensitivity solve, fit CVODE id, bounds), wasm exports
   (MxlPy scripts/build_native_wasm.sh FIT[] list); MxlPy back on a git-rev pin.
6. MxlPy: `integrators/int_sundials.py:92` Sundials — CVODES sensitivity path (CVodeSensInit, SensReInit, errconS,
   sensitivity failure messages); `forward_sensitivities/_core.py:840` `_resolve` / :494 `_python_time_course` /
   :514 `_resume` — dispatch CVODE methods to it; `forward_sensitivities/_native.py:84` — CVODE_* via the CVODES
   entry point with a compiled all-directions fS (`integrators/_native/compiled.py:435`,
   `differentiate.py:91`); `fit/_native.py:66` `_SOLVERS` + :596 `_solver_settings` (CVODE ids, Sundials
   mapping); `fit/penalties.py` ~:168 `_prior_row` / `fit/_native.py:156,173` — Uniform/LogUniform → bounds, NaN
   variance on active bounds, infeasible start raises; `integrators/_native/backends.py:22` NATIVE_ABI = 8.
7. Benchmark + tests, then the mxlpy-native v0.10.0 release → MxlPy >=0.10.0, drop the git source, rebuild
   solvers.wasm. TODO.md: delete the #233, lmder_bc and mxlweb-core entries, add the mxlweb-core CVODES entry.
- Dependents to keep working: discrete adjoint (#256, Nordsieck tape), `fit.time_course(sensitivities="forward")`,
  mca, analysis ops (`analysis/_ops.py` ForwardCarrier ~:617), #294 op-tree derivatives, the #288 Phase 1 C
  executor (segmented protocols), tests/test_planned_api.py `_flow_*`.
- Files to read: int_sundials.py:92–240; forward_sensitivities/_core.py:207–520, :780–900;
  forward_sensitivities/_native.py; integrators/_native/{compiled,differentiate}.py; fit/_native.py:60–200,
  :330–350, :590–620; fit/penalties.py:160–200; fit/_single.py:78–102, :644; mxl-solvers
  c/{jacobian_wrapper,fit_experiments,discrete_adjoint}.c, c/minpack/, scripts/{import-sundials,vendor}.sh,
  scripts/patches/sundials-nordsieck-tape.patch, tests/test_fit.c; mxlpy-native c/mxn_solvers.c:29,:261,:375–430,
  setup.py:115–125, .github/workflows/release.yml, README.md:44; MxlPy pyproject.toml:92–96,:235,:257–261,
  scripts/build_native_wasm.sh; mxlweb-core src-c/VENDORED, src-c/cvode_wrapper.c, src/backends/wasm/*.ts;
  tests: test_forward_sensitivities.py, integrators/test_int_sundials.py:215–260, fit/test_native_fit.py.
"""
