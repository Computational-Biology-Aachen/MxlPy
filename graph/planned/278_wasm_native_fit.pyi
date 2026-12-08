"""Compiled Levenberg–Marquardt fits on the wasm backend of Native, with in-chunk cancellation.

Issue: 278
Title: feat(fit): compiled Levenberg–Marquardt fits on the wasm backend of Native
Blocked-by:

No skeleton code exists for #278 (`graph.py query planned '#278'` is empty from the start), so this header is the
whole spec. Done = the decisions below are implemented, the parity tests pass on both backends, the docstrings say
wasm runs compiled, and the TODO.md entry is deleted. The issue is closed only by phase C (below).

Status (2026-12-08): phase A done (MxlPy e9845e05), phase B done (mxl-solvers 288a095, mxlpy-native
b918246..2ca59fd, ABI 6, unreleased). Phase C is folded into #280 (2026-12-08, see
280_native_fit_priors.pyi): no release wait, ABI 7 instead of 6, a uv git source instead of the PyPI pin. Phase A extras beyond the
grill (review findings): the fit and the continuous adjoint share one marshaller,
`integrators/_native/calls.py` (`Arg`, `call_llvm`, `call_wasm`, `pointers`), so phase C adds the cancel
callback next to it; a trap in the checks of the compiled code (check_tangents etc.) also falls back for that
fit; discrete-adjoint wasm tape handles are `generation << 32 | pointer`. The flaky
`test_native_models_with_equal_content_share_the_code[wasm]` passed in both full runs after phase A.

Grill decisions (2026-12-08):
- Wasm export: already done. The shipped solvers.wasm (ABI 5) exports mxn_fit_set_fns/init/chunk/params/free/
  jacobian (scripts/build_native_wasm.sh:17), so phase A needs no C change or rebuild.
- Backend selection follows the runner's integrator (`_solver_settings` reads the `functools.partial` keywords):
  Native(backend="llvm"/"wasm") uses that backend. "auto", or an integrator that isn't Native, takes Native's
  `_pick_backend()` order (llvm, else wasm). BEHAVIOUR CHANGE: today Native(backend="wasm") fits with llvm whenever
  llvm is installed, and without llvm it falls back to scipy. Non-Native integrators on wasm-only installs now get a
  compiled fit. The implementation measures wasm against scipy (end to end, compile time included) on the existing
  fit tests and reports it in the commit body. The behaviour change goes in the commit body as a release-note line.
- Explicitly requested backend unusable (`problem(backend)` is not None) → raise with the message of Native's
  construction ("Native's wasm backend can't be used: …"), checked before `_LOCK` is taken. Under auto: the next
  backend, else the scipy fallback as today. Unsupported model features (events, postprocess_fn, fitted initial
  values, relative noise, scenarios, priors, joint fits) keep falling back to scipy with the one-time warning on
  both backends. (Research: JAX with explicit JAX_PLATFORMS, numba ≥0.59 and SciMLSensitivity raise when the user
  named the backend, and fall back only under auto.)
- One `_run`, one call sequence: the 29 mxn_fit_init arguments are built ONCE as a backend-neutral typed list of
  (kind, value) entries (int / double array / int array / scalar). A small per-backend adapter only marshals them:
  ctypes for llvm (`_library`), `_Runtime.solver[...]` with `write` / `write_ints` for wasm. #280 then extends one
  list. Compiled functions come from `shared_plain` / `shared_augmented` / `shared_derived(backend=...)`, which are
  already keyed per backend; wasm table indices are the intptr function arguments of mxn_fit_set_fns. Both backends
  hold `int_native._LOCK` for the whole fit (set_fns → free).
- Wasm buffers: jacobian_init / exp_problem_init copy every input (ALLOC_COPY / memcpy, mxl-solvers
  c/jacobian_wrapper.c), so the input buffers are freed in a `finally` right after mxn_fit_init. Only the params
  out-buffer lives on, read with `view(...).copy()` immediately (memory can move on growth). State that C contract
  in the adapter's comment.
- Arity guard test: the wasm export's `Func.type` parameter count equals the ctypes `argtypes` length for every
  mxn_fit_* entry point. It catches one backend drifting when #280 or the cancel hook change a signature.
- Traps: rebuild the wasm instance (user: mxlweb-core ships only wasm, so disabling wasm after a trap would leave no
  compiled path; was: "catch + mark wasm unhealthy"). Research: wasmtime says a trap is "not resumable", and
  re-entering an LLVM-compiled core instance after a trap may run on a half-updated heap, shadow stack or globals.
  Shape:
  - `_Runtime` keeps its `wt.Engine`, so every compiled `wt.Module` stays valid. On a trap, `_runtime()` rebuilds
    Store + solver instance + memory + table and bumps a generation counter.
  - Each `_Compiled` remembers the generation it was instantiated in. On use (`address`, calls) it re-instantiates
    its module against the new runtime and re-grows the table if stale: no recompilation. `_Entry` caches holding
    `_Compiled` keep working through this.
  - The trapping call abandons its buffers (no `free` and no mxn_fit_free into the dead instance).
  - The fit that trapped falls back to scipy for this fit (warning once, naming the trap). Later fits and solves
    use the fresh instance.
  - All four existing trap sites switch to this too: wasm_backend.py:366 (solve), adjoint_sensitivities/
    _native.py:261, adjoint_sensitivities/_discrete.py:327 and :355. Today they keep the instance and free into it.
  - Test: force a trap (e.g. an out-of-range table index through mxn_fit_set_fns, or a monkeypatched solver call
    raising wt.Trap). Then the fit falls back, the generation bumps, and a following wasm solve AND wasm fit of a
    cached model give the pre-trap results.
  mxlweb-core runs the same C through its own JS loader: TODO.md entry for the same rule there (not part of #278).
- Chunks: 100 evaluations per mxn_fit_chunk on both backends. Each chunk restarts lmder with fresh work arrays
  (jacobian_chunk mallocs fvec/fjac/diag/… per call), so the chunk size changes the result, and equal chunking is
  required for parity. Fix `used += _MAXFEV_CHUNK` to count the evaluations actually requested.
- In-chunk cancellation (user: wire it now; was: defer to a TODO). The existing `ProgressFn` (void, report-only)
  can't stop a fit, and mxlweb-core registers functions of that type: changing its return type would make wasm's
  call_indirect trap there. So it gets a NEW, additive hook:
  - mxl-solvers c/jacobian_wrapper.c: `typedef int (*CancelFn)(void)`; `jacobian_set_cancel_fn(intptr_t)` (NULL =
    never). Polled in jacobian_fcn wherever report_jacobian_progress runs (after the iflag==1 residuals and after
    the iflag==2 Jacobian). Non-zero → `return FIT_CANCELLED` (-3, next to FIT_TARGET_REACHED -2; negative iflag =
    lmder early abort), with s->x kept at the last accepted point.
  - mxl-solvers C tests for it (cancel after k evaluations → info -3, params = last accepted point).
  - mxlpy-native c/mxn_solvers.c: `mxn_fit_set_cancel_fn(intptr_t)`; MXN_ABI_VERSION 6; build_native_wasm.sh exports
    `_mxn_fit_set_cancel_fn`.
  - MxlPy: llvm = ctypes CFUNCTYPE(c_int) kept alive for the fit; wasm = a host `wt.Func` of type () -> i32 grown
    into the table, re-added after a runtime rebuild. The callback returns 1 when the token is cancelled. On info
    -3, `_run` calls mxn_fit_free and then `_check_cancelled()` (which raises). It is polled on every evaluation
    (one augmented ODE solve; the callback costs µs). The chunk loop keeps its own `_check_cancelled()` too.
  - Test: a token cancelled from the callback after a few evaluations stops within one evaluation on both
    backends (extends test_cancelled_token_stops_the_compiled_fit).
- Parity tests (user: as proposed):
  - The test_native_fit.py cases that reach the compiled loop are parametrized over backend [llvm, wasm]. Each
    asserts the compiled path actually ran (no fallback warning in caplog, plus a spy on `_run` / the adapter), so a
    silent scipy fallback can't pass.
  - Fallback cases stay single-backend.
  - The module-level llvm skip (test_native_fit.py:30) becomes per-parameter skips (llvm: mxlpy_native; wasm:
    wasmtime + asset).
  - One direct parity test: Radau and LSODA × (time course with derived target, steady state, protocol with derived
    target). Three assertions: objective rtol 1e-6, fitted parameters rtol 1e-5, and the objective at the llvm optimum
    evaluated by both backends' compiled residuals (separates integrator noise from path divergence).
  - A case that needs looser tolerances gets them with a measured, recorded reason. (Research: not bit-identical,
    since libm and FMA contraction differ while wasm floats themselves are IEEE-deterministic; PEtab's suite tests at
    1e-3, scipy's least_squares tests at 1e-4.)
- `check_tangents` self-check: unchanged, runs per backend inside `shared_augmented`. The derived functions are
  covered only by the parity test's derived targets, which therefore must not be optional.
- Docs: least_squares docstring (fit/_native.py:368; drop "the wasm backend" from the fallbacks),
  minimizers/_scipy.py:366-369 ("llvm backend, falls back to scipy otherwise"), and any docs page saying the native
  fit is llvm-only.
Order (no PRs, no branches; nothing on MxlPy main may need an unreleased mxlpy-native):
- Phase A, MxlPy only, ABI 5: backend selection, adapter + wasm path, buffer handling, trap rebuild (all sites),
  chunk counter fix, parity + arity + trap tests, docs. Commits with "Part of #278".
- Phase B, C: mxl-solvers cancel hook + C tests → push via ./sync.sh (mxl-solvers is a git dependency). Vendor into
  mxlpy-native with mxl-solvers scripts/vendor.sh (this also ships the unshipped 04910cd: delete that TODO item);
  mxn_fit_set_cancel_fn, ABI 6 → push. mxlweb-core is not re-vendored here (additive change; its own TODO). Then
  STOP: the user cuts the mxlpy-native release (0.9.0). Leave a TODO.md entry "#278 phase C waits for mxlpy-native
  0.9.0 on PyPI" until then.
- Phase C, MxlPy, after the release is on PyPI: NATIVE_ABI 6 (integrators/_native/backends.py:22), pin
  mxlpy-native>=0.9.0, rebuild solvers.wasm (scripts/build_native_wasm.sh, emcc at
  /home/marvin/git-temp/emsdk/upstream/emscripten/emcc), cancel callback on both backends + its test. "Closes #278".
Fold-ins:
- None. The flaky `test_native_models_with_equal_content_share_the_code[wasm]` was offered and dropped (user); it
  stays in TODO.md. Its suspects, for whoever takes it: `_GENERATED` (symbolic/jacobian.py) is a WeakKeyDictionary,
  so GC timing changes how often `_compile_augmented` runs, and a leftover `check_tangents` monkeypatch. The trap
  rebuild touches the same runtime code; re-check the test after phase A.
Devil's advocate (10 points):
- Folded in: inputs are freed right after init (the C side copies them; the earlier "keep alive until free" rested
  on a false premise); the init argument list is built once; the arity guard test; the `used` counter fix; the
  parity tests assert the compiled path ran, skip per parameter and cross-evaluate the objective at the llvm
  optimum; release-note line + wasm-vs-scipy measurement for the behaviour change.
- Trap handling: DA argued the keep-instance convention can mask errors (mxn_fit_free trapping again) and poison
  later results, and proposed a "wasm unhealthy" flag. User overturned both in favour of rebuilding the instance
  (wasm-only consumers).
- Cancellation: DA pointed at the C progress hook instead of accepting coarse cancellation. User chose to wire it
  now; a separate additive cancel hook, because the progress hook's signature is shared with mxlweb-core.
- Survived: the exports already exist; raise for an explicitly named unusable backend; docstrings; equal chunk
  size on both backends.
- DA's flaky-test hypotheses are recorded above (fold-in dropped).
Start here:
- src/mxlpy/fit/_native.py:114 `_build`: take the backend (from `_solver_settings`, extended to return it), replace
  the hard-coded "llvm" at :119, :240, :241, :244.
- src/mxlpy/fit/_native.py:268-333 `_library` / `_run`: backend-neutral init argument list + ctypes / wasm
  adapters; free wasm inputs after init; trap → rebuild + NativeUnsupported; `used` counter.
- src/mxlpy/fit/_native.py:341 `_solver_settings`: also return the backend ("auto" → `_pick_backend()`); explicit +
  unusable → raise.
- src/mxlpy/integrators/_native/wasm_backend.py:208-300 `_Runtime` / `_runtime` / `_Compiled`: generation counter,
  rebuild keeping the Engine, lazy re-instantiation of stale `_Compiled`. Then the trap sites (:366,
  adjoint_sensitivities/_native.py:261, _discrete.py:327, :355).
- Dependents to keep working: #280 (priors as extra residual rows in mxn_fit_init: one argument list), #233 (second
  native Jacobian solve via shared_augmented / mxn_fit_set_fns), #288 Phase 1 (scenario fits through the same
  `_build` / `_run`); every `LeastSquaresMinimizer(method="lm", backend="native")` caller (fit.time_course,
  steady_state, protocol_time_course, lab). No `_flow_*` check exists for #278.
- Files to read: src/mxlpy/fit/_native.py (all); integrators/_native/wasm_backend.py:204-384;
  integrators/_native/compiled.py:70-130, 190-310, 400-547; integrators/_native/backends.py;
  integrators/int_native.py (`_LOCK`, `_pick_backend` :271, Native.backend :651, :676-689);
  minimizers/_scipy.py:355-420; tests/fit/test_native_fit.py, test_native_tangent_check.py;
  scripts/build_native_wasm.sh; ../mxlpy-native/c/mxn_solvers.c:345-410; ../../misc/mxl-solvers/c/
  jacobian_wrapper.c:70-120, 240-300, 320-470.
"""
