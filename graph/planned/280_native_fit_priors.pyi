"""Priors and penalties in the compiled native Levenberg–Marquardt loop (with #278 phase C folded in).

Issue: 280
Title: feat(fit): priors and penalties in the compiled native Levenberg–Marquardt loop
Blocked-by:

No skeleton code exists for #280 (`graph.py query planned '#280'` is empty from the start), so this header is the
whole spec. Done = the decisions below are implemented, the parity tests pass on both backends, #278 and #280 are
closed, and both TODO.md entries are deleted. Today `fit/_native.py` `least_squares` falls back to scipy whenever
the residual is (or wraps) `_Penalised` ("priors and penalties can't be compiled").

User note (2026-12-08): ABI changes to mxl-solvers / mxlpy-native may land without a release; nothing is released
until the whole TODO.md is done. So #278 phase C no longer waits for mxlpy-native 0.9.0 on PyPI.

Grill decisions (2026-12-08):
- Compiled prior families: Normal, LogNormal, SoftBounds (linear and log10), Uniform and LogUniform (hard box).
  Also a PriorPenalty wrapped in `_FixedPenalty` (some prior parameters fixed: rows of the free ones only) and
  several penalties / duplicate priors on one parameter (one row each, in `_PenalisedGradient.residuals` order, so
  the C residual vector has Python's layout). weight 0 keeps its rows with mult 0 (same m and layout). Anything
  else (Laplace: infinite derivative at loc, as the issue says; Beta / Skewnorm / GaussianKde: generic
  `_sqrt_residual`; any custom Penalty) → whole-fit scipy fallback with the one-time warning naming the first
  offender, e.g. "the prior of 'k1' (Laplace) can't be compiled". (researched: pyPESTO turns explicit uniform
  priors into 0/inf rows like MxlPy; D2D / COPASI / Ceres put hard boxes into bounds; cminpack upstream added
  `lmder_bc` 2026-12-03, not vendored) → new TODO.md entry: map Uniform / LogUniform to bounds once lmder_bc is
  vendored into mxl-solvers.
- One generic row form, per row: col (theta index), transform T ∈ {0 id, 1 ln, 2 log10}, lo, hi, scale, mult.
  r = mult · f(T(θ)) with f(u) = (u − hi)/s above hi, (u − lo)/s below lo, 0 in between; scale = 0 = hard box
  (infeasible outside, see below). Normal: id, lo = hi = loc, s = scale. LogNormal: ln, lo = hi = mean, s = sigma.
  SoftBounds: id or log10 (bounds through `_bounds_u`), s = scale. Uniform / LogUniform: id, natural bounds, s = 0.
  mult = sqrt(PriorPenalty.weight) · `_PenalisedGradient._residual_scale()` (1/sqrt(c), c = squares_factor:
  GaussianNll 1, mean_squared 2/n). Bounds inclusive exactly like `_box_residual` (`lo <= u <= hi` is inside);
  C compares the same way, so Python and C agree on feasibility to the ULP.
- One private Python helper maps a prior to (transform, lo, hi, scale) or None. It builds the C table AND gives
  `PriorPenalty.jacobian` an analytic diagonal for the five families (central differences stay for the rest).
  At a kink (u == lo / hi) the derivative is the inside value 0. BEHAVIOUR CHANGE on the scipy path at kinks
  (central differences gave ~half the slope there): release-note line in the commit body.
- C Jacobian: analytic. dr/dx = mult · f'(u) · dT/dx, with x = ln θ for log-flagged columns (the C loop fits ln θ;
  MxlPy's minimizer works in log10 outside, `_TransformedGradient`). For log-flagged columns T is applied to x
  DIRECTLY, never through θ = exp(x): ln → u = x, du/dx = 1; log10 → u = x/ln10, du/dx = 1/ln10; id → u = exp(x),
  du/dx = exp(x). Then exp(x) under/overflow (LM steps in ln space are unbounded) can't produce ln 0 = −inf or
  inf·0 = NaN in fjac. Any non-finite prior row or Jacobian entry takes the infeasible path.
- Infeasible trial point (θ ≤ 0 under ln / log10 on a non-log column, outside a hard box, or a non-finite row):
  mirror the scipy-path rule (`minimizers/_scipy.py` `fun`): the WHOLE fvec := P, P = max(1e5, 1e3 · max|r|),
  Jacobian rows zero, so lmder always takes its actred = −1 reject branch and shrinks delta. P lives in
  `JacobianSession` (initialised to 1e5 once in init, kept across the 100-evaluation chunk restarts), updated only
  from evaluations that are finite and contain no penalty rows (an ODE failure's EXP_PENALTY 1e3 rows must not
  inflate it). Prior rows are evaluated BEFORE the ODE walk, so an infeasible point costs no simulation (it still
  counts as an evaluation); that early return still runs the cancel poll and the progress report.
  (researched: Ceres / scipy TRF / fides / LsqFit / COPASI all reject and shrink; P ≥ 1e3·‖r‖ always hits lmder's
  reject branch, while a fixed per-row penalty can be outweighed by the data.)
- Start point outside the support: checked in Python before the C loop (all researched tools reject a non-finite
  start) → FitFailure "p0 of 'k' lies outside the support of its prior" (the scipy path ends in a FitFailure via an
  inf loss today). A start exactly on a box edge or a kink is legal.
- Edge warning: repeated infeasible rejections end in lmder info 2 at a non-stationary point. After the fit,
  Python warns "the fit stopped at the edge of the support of the prior of 'k'" when a hard-box / support bound is
  within the xtol scale of the optimum (|u − bound| <= 1e-6 · max(1, |bound|) in T space); the result is still
  returned. No extra C getter.
- Rows count towards m (init's m >= n check), so priors allow fits with fewer data than parameters, as on the
  scipy path. target_residual_norm (MxlPy passes −1) and progress reports use the full vector incl. prior rows.
- C API: a SETTER, not a longer init (user, was the TODO.md idea "extend `_init_args`"). mxl-solvers
  `jacobian_set_priors(n, int *col, int *transform, double *lo, double *hi, double *scale, double *mult)` stores a
  PENDING table (copied); the next `jacobian_init` takes it into the session and clears the pending one, so a
  following fit without the setter has no priors (no leak), and m includes the rows. `jacobian_init`'s signature
  is unchanged (mxlweb-core calls it from JS; no priors there). Prior rows go strictly after the data rows
  (`exp_index` counts the data); `compute_jacobian` memsets the whole fjac, so prior rows are written after it; an
  experiment's ODE-failure branch must not touch prior rows. mxlpy-native: `mxn_fit_set_priors(...)`, exported in
  scripts/build_native_wasm.sh. `mxn_fit_init`'s 29 arguments and `_init_args` stay; the priors' 7 arguments are a
  second backend-neutral list marshalled by the same adapters (`integrators/_native/calls.py`), and the arity guard
  test covers the new export. MxlPy calls the setter on every compiled fit (n = 0 without priors).
- ABI 7 for cancel hook + priors (DA: ABI 6 already names a concrete 29-argument init in mxlpy-native 2ca59fd, so
  reusing it would let a stale local / wasm build pass the check with the wrong exports). MXN_ABI_VERSION 7,
  NATIVE_ABI 5 → 7 once, mxlpy-native version 0.9.0 in its pyproject (unreleased).
- Native pin until the release (user, DA): MxlPy `[tool.uv.sources] mxlpy-native = { git = <mxlpy-native repo>,
  rev = <sha> }`, re-locked; CI (ubuntu + windows) and the shared venv build the real extension, so the llvm half of
  every parity test runs in CI and nothing skips silently on an ABI mismatch. Each later mxlpy-native change needs a
  rev bump + re-lock. Release task (TODO.md): drop the git source, pin `mxlpy-native>=0.9.0` from PyPI, re-lock.
  (Rejected: keep the PyPI >=0.8.0 pin → llvm skipped in CI, local-only coverage.)
- #278 phase C (as decided in 278_wasm_native_fit.pyi, except ABI 7 and the git source instead of the PyPI pin):
  rebuild solvers.wasm ONCE, after the priors C is final (exports `_mxn_fit_set_cancel_fn` and
  `_mxn_fit_set_priors`; emcc at /home/marvin/git-temp/emsdk/upstream/emscripten/emcc); cancel callback on llvm
  (ctypes CFUNCTYPE(c_int), kept alive for the fit) and wasm (host `wt.Func` () -> i32 grown into the table,
  re-added after a runtime rebuild), polled every evaluation; info −3 → mxn_fit_free → `_check_cancelled()`; test
  extends test_cancelled_token_stops_the_compiled_fit (stops within one evaluation, both backends).
  `test_infinite_vjp_fails_loudly_instead_of_a_nan_gradient` flips to expect LSODA / CVODE success (vendored
  04910cd). The C side (g_cancel_fn, FIT_CANCELLED) already exists. "Closes #278".
- Tests (researched: scipy's own tests compare at 1e-4, Ceres NIST at LRE >= 4; 1e-6 / 1e-5 hold with the same
  start, a scipy reference at tol 1e-10 and a well-identified MAP):
  - Parity compiled vs scipy MAP, both backends, compiled path asserted (no fallback warning + spy): objective
    rtol 1e-6, parameters rtol 1e-5. Cases: Normal on a linear parameter; LogNormal on a log-fitted parameter;
    SoftBounds(log=True) active at the optimum; Uniform box inactive; partly fixed PriorPenalty; weight != 1;
    mean_squared loss (c != 1). A MAP inside a flat SoftBounds region: objective only + parameter in [lo, hi].
  - Independent FD-vs-helper test for every family and transform, at, left of and right of the kinks (guards the
    shared helper against a common-mode derivative bug).
  - Binding hard box: the compiled fit ends inside the box and emits the edge warning (no parity: LM approaches the
    boundary asymptotically). Start outside the support → FitFailure naming the parameter. Extreme ln-space step
    (e.g. a forced huge trial step) → rejected, no NaN.
  - Fallbacks: Laplace, Beta, a custom Penalty → warning + scipy result. Rewrite test_priors_fall_back_to_scipy
    (tests/fit/test_native_fit.py:450) into these.
  - mxl-solvers C tests: prior rows + Jacobian vs finite differences (ln and id columns), infeasible rejection
    (whole-vector P, kept across chunks, not inflated by ODE-failure rows), m >= n with priors, pending table
    cleared by init.
- Docs: `least_squares` docstring drops "priors and penalties" from the fallbacks and lists the priors that still
  fall back; minimizers/_scipy.py native wording; any docs page saying priors force scipy.
Fold-ins:
- Native backend policy (TODO.md §11, no issue): one resolver, `integrators/_native/compiled.py` `native_options`.
  Native with an explicitly named backend that is unusable → ImportError("Native's X backend can't be used: …",
  Native's constructor message) on EVERY path: fits (`_solver_settings` builds on `native_options`), forward
  sensitivities, adjoints (continuous + discrete) and the strategy predicates (forward_sensitivities/_native.py
  `supports()` :56-62, `_core.py` `_native_too_large`), which let it propagate (user, DA argued for "reason,
  callers decide"). "auto" with none working → NativeUnsupported, silent fallback as today. BEHAVIOUR CHANGE
  (release-note line). Tests: supports() and mca with an explicit broken backend raise that message; auto still
  falls back. Own commit, "no issue".
- #294 follow-up (first item only): `fit/_augmented.py:467` calls `check_condition(..., differentiable=True)` like
  fit/_problem.py. Test (DA-strengthened): the gradient of the residual objects the augmented fit actually builds
  (`_settings_for`, scenario kind, Python executor) vs finite differences of the residuals at a non-trivial point
  (rtol 1e-5), with a scenario setting `k = 2·param.k`, with fit_h0=True and a `local` mapping; a negative test
  that a constant set of a fitted name still raises on the augmented path. "Fit recovers the true value" alone is
  not evidence. The other #294 follow-ups (lab unfittable / overridden, min_spacing) stay in TODO.md.
Devil's advocate (9 points):
- Folded in: ABI 7 instead of reusing 6; T applied to x directly for log columns + finite guard; P in the session,
  once, not inflated by ODE-failure rows; cancel / progress on the infeasible early return; row placement after
  the data rows and after compute_jacobian's memset; FD-vs-helper test against the common-mode bug; kink change
  noted as a release note; stronger #294 test; solvers.wasm rebuilt once after the C is final; inclusive bounds
  matched in C.
- Tradeoffs put to the user: setter vs longer init (user: setter, DA's proposal); git source vs PyPI pin (user:
  git source, DA's proposal); info-2 false convergence (user: edge warning); backend policy (user kept "raise
  everywhere" over DA's "reason, callers decide").
- Survived: the compiled prior set, Uniform as rows, weight 0 rows, rows in m, tolerances, docs, the order, the
  existing cancel C.
Order (no PRs, no branches; commits on main):
1. mxl-solvers: jacobian_set_priors + rows / Jacobian / infeasible rule + C tests → push via ./sync.sh (git
   dependency of mxlweb-core; never tag or release mxl-solvers).
2. mxlpy-native: vendor (misc/mxl-solvers scripts/vendor.sh), mxn_fit_set_priors, MXN_ABI_VERSION 7, version 0.9.0
   → push.
3. MxlPy: git source + re-lock (systemd-run memory bound), shared venv synced (`uv sync --frozen --all-extras
   --all-groups`, then check `backends.problem("llvm") is None`); NATIVE_ABI 7; solvers.wasm rebuild; cancel
   callback ("Closes #278"); priors ("Closes #280"); fold-ins as own commits. mxlweb-core not re-vendored (its
   TODO.md entry stays, now also naming jacobian_set_priors as additive).
Start here:
- ../../misc/mxl-solvers/c/jacobian_wrapper.c:84-130 (JacobianSession: prior table, P), :238-300 (jacobian_fcn:
  prior rows before exp_residuals, infeasible rule, Jacobian rows after compute_jacobian), :316-400 (init takes the
  pending table, m includes rows).
- ../mxlpy-native/c/mxn_solvers.c:~345-410 — mxn_fit_set_priors, ABI 7; scripts/build_native_wasm.sh exports.
- src/mxlpy/fit/_native.py:~514 `least_squares` — replace the `_Penalised` guard: unwrap `_Penalised` /
  `_PenalisedGradient` (inner via `_unwrap`), build the prior table (helper) or fall back naming the offender,
  start-point check, edge warning; `_run` calls the setter before init; `_library` argtypes for the new export.
- src/mxlpy/fit/penalties.py:73-146 `PriorPenalty.jacobian` analytic via the helper; distributions.py priors.
- src/mxlpy/integrators/_native/backends.py:22 NATIVE_ABI 7; pyproject.toml `[tool.uv.sources]`.
- src/mxlpy/integrators/_native/compiled.py:70 `native_options` (fold-in A); fit/_augmented.py:467 (fold-in B).
- Dependents to keep working: #288 Phase 1 (scenario fits through `_build` / `_run`: prior rows must not depend
  on the experiment layout), #233 (second native Jacobian solve via `shared_augmented` / mxn_fit_set_fns), every
  `LeastSquaresMinimizer(method="lm", backend="native")` caller (fit.time_course, steady_state,
  protocol_time_course, lab; `penalised(...)` built in fit/_single.py:94, 718, _joint.py:275, _problem.py:988).
  No `_flow_*` check exists for #280.
- Files to read: src/mxlpy/fit/_native.py (all); fit/penalties.py:48-146, 440-612; distributions.py:60-145,
  234-610; fit/_gradient.py:884-960; minimizers/_scipy.py:420-470; integrators/_native/{calls,backends}.py,
  wasm_backend.py:204-384, compiled.py:70-110; tests/fit/test_native_fit.py; graph/planned/278_wasm_native_fit.pyi;
  ../../misc/mxl-solvers/c/{jacobian_wrapper.c,fit_experiments.c:355-430}; ../mxlpy-native/c/mxn_solvers.c.
"""
