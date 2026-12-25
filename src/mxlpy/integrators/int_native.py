# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Native integrator: compiles a lowerable model and solves it outside Python.

This is far faster than the Python integrators, but only works for models that can be
represented symbolically. Install with `mxlpy[native]` (llvmlite and the compiled
solvers from mxlpy-native, where wheels exist, otherwise the WASM backend) or
`mxlpy[native-wasm]` (wasmtime only, works everywhere but slower). If a backend is
installed but broken, the error says how to fix it; `python -m mxlpy_native` diagnoses
the llvm backend.

References
----------
- RADAU5: Hairer & Wanner (1996). Solving ordinary differential equations II: stiff and
  differential-algebraic problems. Springer. https://doi.org/10.1007/978-3-642-05221-7
- LSODA: Petzold (1983). Automatic selection of methods for solving stiff and nonstiff
  systems of ordinary differential equations. SIAM J. Sci. Stat. Comput. 4(1).
  https://doi.org/10.1137/0904010
- CVODE (SUNDIALS): Hindmarsh et al. (2005). SUNDIALS: suite of nonlinear and
  differential/algebraic equation solvers. ACM Trans. Math. Softw. 31(3).
  https://doi.org/10.1145/1089014.1089020
- CVODE (SUNDIALS): Gardner, Reynolds, Woodward & Balos (2022). Enabling new flexibility
  in the SUNDIALS suite of nonlinear and differential/algebraic equation solvers. ACM
  Trans. Math. Softw. 48(3). https://doi.org/10.1145/3539801
"""

from __future__ import annotations

import atexit
import importlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, get_args

import numpy as np
import pandas as pd

from mxlpy.integrators._events import EventRows, EventState, model_events
from mxlpy.integrators._native.backends import installed, problem
from mxlpy.integrators._native.interrupt import interruptible
from mxlpy.integrators._native.lower import (
    NativeLoweringError,
    content_key,
    fingerprint,
    lower,
    lower_outputs,
)
from mxlpy.integrators.abstract import AbstractIntegrator, TimeCourse
from mxlpy.integrators.utils import (
    RHS_CHECK_RTOL,
    RHS_CHECK_STATES,
    OscillationDetector,
    check_states,
    no_oscillation_detection,
    rhs_disagreement,
)
from mxlpy.parallel import register_worker_state
from mxlpy.symbolic.jacobian import all_parameter_values
from mxlpy.types import ArrayLike, IntegrationFailure, NoSteadyState, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from numpy.typing import NDArray

    from mxlpy.integrators._native.events import CompiledEvents
    from mxlpy.types import Array, Rhs

__all__ = ["Native", "NativeLoweringError", "args_time_course"]

_AVAILABLE = installed()
if not _AVAILABLE:
    msg = (
        'Native needs an optional backend: pip install "mxlpy[native]" (fastest), or '
        '"mxlpy[native-wasm]" (no compiled dependencies, works everywhere)'
    )
    raise ImportError(msg)

Method = Literal["Radau", "LSODA", "CVODE_BDF", "CVODE_Adams"]
METHODS: tuple[str, ...] = get_args(Method)

_LOGGER = logging.getLogger(__name__)
_CACHE_SIZE = 32
# `_SHARED` holds the code of every compiled caller (simulation, Jacobian,
# outputs, sensitivities, adjoints, fits) and is sent to parallel workers, so
# it's larger, but bounded in bytes too
_SHARED_SIZE = 128
_SHARED_BYTES = 256 * 2**20
# Central differences of the compiled model agree with an exact Jacobian to ~1e-8
_JAC_CHECK_RTOL = 1e-5
# Second step of `derivatives_agree`, relative to `check_step`
_COARSE_STEP = 100.0
# Outputs and Jacobian checks (the rhs check uses utils.RHS_CHECK_*)
_CHECK_RTOL = 1e-8
_CHECK_STATES = 3
_EPS = float(np.finfo(float).eps)
# Relative difference step of the solvers' finite Jacobian (mxl-solvers c/finite_jacobian.h)
_JAC_STEP_REL = float(np.cbrt(_EPS))
# Relative step of its one-sided fallback differences (error-optimal for them)
_JAC_ONE_SIDED_STEP_REL = float(np.sqrt(_EPS))
# Allowance for the check's own rounding error, in units of eps * |f| / h
_JAC_ROUNDING = 10.0
# The solver keeps global state, so only one solve can run at a time in a process.
_LOCK = threading.RLock()


class _Compiled(Protocol):
    blob: bytes

    def rhs(self, t: float, y: Array, pars: Array) -> Array: ...

    def solve(
        self,
        y0: Array,
        pars: Array,
        t_out: Array,
        *,
        rtol: float,
        atol: float,
        nmax: int,
        method: str,
        reuse_jacobian: bool,
        jacobian: int = 0,
    ) -> tuple[int, Array]: ...

    @property
    def address(self) -> int: ...

    def eval_rows(self, t: Array, y: Array, pars: Array, n_out: int) -> Array: ...


@dataclass
class _Entry:
    """Compiled code, with what's needed to load it in another process."""

    backend: str
    blob: bytes
    par_names: list[str]
    # The output names, for the compiled simulation outputs
    names: list[str] = field(default_factory=list)
    _compiled: _Compiled | None = None
    # Its `_SHARED` key, refreshed by `_CACHE` hits
    shared: Hashable | None = None

    @property
    def compiled(self) -> _Compiled:
        if (compiled := self._compiled) is None:
            compiled = self._compiled = _backend_module(self.backend).load(self.blob)
        return compiled


# Compiled simulation outputs are None for models that need the Python path.
type _Cached = _Entry | None

# By `fingerprint`: hits are certain, but only for the very same model objects.
_CACHE: OrderedDict[Hashable, _Cached] = OrderedDict()
# By `content_key`: survives pickling, so it serves a model's copies in parallel
# workers (and is sent to them), but hits have to be checked.
_SHARED: OrderedDict[Hashable, _Cached] = OrderedDict()
# wasmtime objects can't be freed once the interpreter has started shutting down.
atexit.register(_CACHE.clear)
atexit.register(_SHARED.clear)


def _backend_module(backend: str) -> Any:
    return importlib.import_module(f"mxlpy.integrators._native.{backend}_backend")


def _store(
    cache: OrderedDict[Hashable, _Cached],
    key: Hashable,
    entry: _Cached,
    *,
    size: int = _CACHE_SIZE,
    max_bytes: float = float("inf"),
) -> None:
    """Store `entry`, evicting the oldest ones beyond `size` entries or `max_bytes` of blobs.

    The newest entry stays, even if it alone exceeds `max_bytes`.
    """
    cache[key] = entry
    cache.move_to_end(key)
    total = sum(len(e.blob) for e in cache.values() if e is not None)
    while len(cache) > 1 and (len(cache) > size or total > max_bytes):
        _, old = cache.popitem(last=False)
        total -= 0 if old is None else len(old.blob)


# Bumped whenever `_SHARED` gains code parallel workers started before lack
_VERSION = 0


def _exported(entry: _Cached) -> tuple[str, bytes, list[str], list[str]] | None:
    return (
        None
        if entry is None
        else (entry.backend, entry.blob, entry.par_names, entry.names)
    )


def _share(key: Hashable, entry: _Cached) -> None:
    """Store `entry` in `_SHARED`. Call it holding `_LOCK`.

    New keys and changed values (e.g. None to compiled code) bump the version
    that restarts reused pools, evictions don't: their workers keep the code.
    """
    global _VERSION  # noqa: PLW0603
    if key not in _SHARED or _exported(_SHARED[key]) != _exported(entry):
        _VERSION += 1
    _store(_SHARED, key, entry, size=_SHARED_SIZE, max_bytes=_SHARED_BYTES)


def _shared_hit(
    key: Hashable | None, check: Callable[[_Entry], None]
) -> _Cached | bool:
    """Return a checked `_SHARED` entry, or False if there's none to use."""
    if key is None or key not in _SHARED:
        return False
    if (entry := _SHARED[key]) is None:
        return None
    try:
        check(entry)
    except (NativeLoweringError, ArithmeticError, ValueError) as e:
        _LOGGER.debug("Native recompiles a model whose content key matched: %s", e)
        return False
    except Exception as e:  # noqa: BLE001  loading code shipped by another process
        _LOGGER.debug("Native can't load shared compiled code: %r", e)
        return False
    _SHARED.move_to_end(key)
    return entry


def _cache_hit(key: Hashable) -> _Cached:
    """A `_CACHE` entry, keeping its shared code from being evicted as unused.

    Code already evicted from `_SHARED` isn't shared again, which would
    restart reused pools.
    """
    with _LOCK:
        _CACHE.move_to_end(key)
        entry = _CACHE[key]
        if entry is not None and entry.shared is not None and entry.shared in _SHARED:
            _SHARED.move_to_end(entry.shared)
        return entry


def _cache(key: Hashable, entry: _Cached, shared: Hashable | None) -> None:
    """Store `entry` in `_CACHE`, with its `_SHARED` key."""
    if entry is not None and shared is not None:
        entry.shared = shared
    _store(_CACHE, key, entry)


def _export() -> (
    list[tuple[Hashable, tuple[str, bytes, list[str], list[str]] | None]] | None
):
    """The shared compiled code, for parallel workers."""
    with _LOCK:
        return [(k, _exported(e)) for k, e in _SHARED.items()] or None


def _version() -> int:
    """Version of the shared compiled code (cheap fingerprint of `_export`).

    Cache hits reorder `_SHARED` and evictions shrink it, neither of which
    restarts pools.
    """
    return _VERSION


def _install(
    entries: list[tuple[Hashable, tuple[str, bytes, list[str], list[str]] | None]],
) -> None:
    with _LOCK:
        for key, entry in entries:
            _share(key, None if entry is None else _Entry(*entry))


register_worker_state(_export, _install, version=_version)


def _parameters(model: Any, names: list[str]) -> Array:
    """Runtime arguments, including weights and parameters set by initial assignments."""
    values = all_parameter_values(model)
    # The solver reads pars even when a model has none, so never hand it an empty array.
    return np.array([values[p] for p in names] or [0.0], dtype=float)


def _check_rhs(
    compiled: _Compiled, model: Any, names: list[str], t: float, y0: Array
) -> None:
    """Compare compiled code with the model itself, to catch lowering errors.

    Uses perturbed states, because at a steady state the right-hand side is only
    rounding noise, which can't be compared. Models that can't evaluate a state skip it.
    """
    pars = _parameters(model, names)
    if bad := rhs_disagreement(
        lambda y: compiled.rhs(t, y, pars),
        model,
        t,
        y0,
        n_states=RHS_CHECK_STATES,
        rtol=RHS_CHECK_RTOL,
    ):
        msg = f"Compiled model disagrees with the model at variables {bad}"
        raise NativeLoweringError(msg)


def _pick_backend() -> str:
    """Return the fastest working backend, warning about installed ones that are broken."""
    broken = {}
    for backend in _AVAILABLE:
        if (reason := problem(backend)) is None:
            for skipped, why in broken.items():
                _LOGGER.warning(
                    "Native uses %s, not the broken %s backend: %s",
                    backend,
                    skipped,
                    why,
                )
            return backend
        broken[backend] = reason
    details = "\n".join(f"  {b}: {why}" for b, why in broken.items())
    msg = f"None of Native's installed backends can be used:\n{details}"
    raise ImportError(msg)


def _compile(model: Any, backend: str, t: float, y0: Array) -> _Entry:
    key = (backend, fingerprint(model))
    with _LOCK:
        if (hit := _CACHE.get(key)) is not None:
            _cache_hit(key)
            return hit
        shared = None if (c := content_key(model)) is None else ("rhs", backend, c)
        entry = _shared_hit(
            shared,
            lambda e: _check_rhs(e.compiled, model, e.par_names, t, y0),
        )
        if not isinstance(entry, _Entry):
            low = lower(model)
            compiled = _backend_module(backend).compile_model(low)
            _check_rhs(compiled, model, low.par_names, t, y0)
            entry = _Entry(backend, compiled.blob, low.par_names, _compiled=compiled)
            if shared is not None:
                _share(shared, entry)
        _cache(key, entry, shared)
        return entry


def check_step(value: float) -> float:
    """Central-difference step for a derivative check, relative to the value.

    Parameters can be tiny (pfennig2024's cf_cytoplasm is 4.6e-6), where an
    absolute step of 1e-6 would make the check itself inaccurate.
    """
    return 1e-6 * (abs(value) or 1.0)


def jacobian_step(value: float) -> float:
    """The solvers' finite-difference step for a state, h = cbrt(eps) * max(|y|, 1e-5).

    Mirrors mxl-solvers c/finite_jacobian.h, so the Jacobian check differences
    a state exactly where the solvers' fallback would.
    """
    return _JAC_STEP_REL * max(abs(value), 1e-5)


def one_sided_jacobian_step(value: float) -> float:
    """The solvers' one-sided difference step for a state, h = sqrt(eps) * max(|y|, 1e-5).

    Mirrors mxl-solvers c/finite_jacobian.h, which falls back to forward, then
    backward differences with this step where central ones aren't finite.
    """
    return _JAC_ONE_SIDED_STEP_REL * max(abs(value), 1e-5)


def checked_entries(got: Array, expected: Array, *, strict: bool) -> NDArray[np.bool_]:
    """Mask of the entries a derivative check compares.

    Entries the central differences can't evaluate are skipped. With
    `strict=False`, so are non-finite compiled entries: a symbolic derivative
    can overflow where the model is finite (d/dx 1 / (1 + exp(x)) is inf / inf
    once exp(x) overflows), which a state off the trajectory may reach.
    """
    mask = np.isfinite(expected)
    return mask if strict else mask & np.isfinite(got)


def central_differences(
    f: Callable[[Array, Array], Array],
    y: Array,
    pars: Array,
    columns: list[int],
    *,
    scale: float = 1.0,
) -> Array:
    """Central differences of `f(y, pars)` w.r.t. `z = (y, pars)`.

    One column per index into `z`, with value-relative steps (`check_step`) times
    `scale`.
    """
    n = len(y)
    z = np.concatenate([y, pars])
    out = []
    for j in columns:
        h = scale * check_step(float(z[j]))
        dz = np.zeros_like(z)
        dz[j] = h
        up, down = z + dz, z - dz
        out.append((f(up[:n], up[n:]) - f(down[:n], down[n:])) / (2 * h))
    return np.stack(out, axis=-1)


def derivatives_agree(
    got: Array,
    differences: Callable[[float], Array],
    *,
    strict: bool,
    rtol: float,
) -> bool | None:
    """Whether compiled derivatives match central differences, None if none compare.

    Compares the entries `checked_entries` selects, with an absolute tolerance
    relative to the largest expected value. `differences` takes the factor of the
    step: entries disagreeing at 1 are differenced again with 100 times the step,
    where values close to zero (e.g. a hidden state starting at 1e-6) aren't
    rounding noise. A wrong derivative disagrees with both.
    """
    expected = differences(1.0)
    if not np.allclose(got, expected, rtol=rtol, atol=0.0):
        coarse = differences(_COARSE_STEP)
        closer = np.abs(coarse - got) < np.abs(expected - got)
        expected = np.where(closer, coarse, expected)
    mask = checked_entries(got, expected, strict=strict)
    if not mask.any():
        return None
    got, expected = got[mask], expected[mask]
    atol = rtol * max(1.0, float(np.abs(expected).max()))
    return bool(np.allclose(got, expected, rtol=rtol, atol=atol))


def _check_jacobian(
    jac: _Compiled,
    rhs: _Compiled,
    model: Any,
    names: list[str],
    *,
    t: float,
    y0: Array,
) -> None:
    """Compare a compiled Jacobian with central differences of the compiled model.

    Its finite entries must agree, at y0 and at random states. Non-finite
    entries are allowed: the solvers replace columns holding them by central
    differences, or where those aren't finite by forward, then backward
    differences (mxl-solvers' finite_jacobian). Not at y0, where the solvers
    start, if such a column's central, forward and backward differences all
    have a non-finite entry (d (sqrt(x) + sqrt(-x)) / dx at x = 0).
    """
    pars = _parameters(model, names)
    n = len(y0)
    checked = 0
    states = check_states(np.asarray(y0, dtype=float), _CHECK_STATES, seed=1)
    for i, y in enumerate(states):
        got = jac.eval_rows(np.array([t]), y[None, :], pars, n * n)[0].reshape(n, n).T
        expected = np.empty((n, n))
        # Rounding error of each difference, eps * |f| / h: the solvers' step is
        # small near 0, where a large constant term in f swamps the difference.
        rounding = np.empty((n, n))
        for j in range(n):
            h = jacobian_step(float(y[j]))
            up, down = y.copy(), y.copy()
            up[j] += h
            down[j] -= h
            f_up, f_down = rhs.rhs(t, up, pars), rhs.rhs(t, down, pars)
            expected[:, j] = (f_up - f_down) / (2 * h)
            rounding[:, j] = _EPS * np.maximum(np.abs(f_up), np.abs(f_down)) / h
        broken = ~np.isfinite(got).all(axis=0) & ~np.isfinite(expected).all(axis=0)
        if i == 0 and broken.any():
            _check_one_sided(rhs, t, y, pars, np.flatnonzero(broken))
        mask = checked_entries(got, expected, strict=False)
        if not mask.any():
            continue
        checked += 1
        expected, got, rounding = expected[mask], got[mask], rounding[mask]
        atol = _JAC_CHECK_RTOL * np.abs(expected).max() + 1e-12
        if not np.allclose(
            got, expected, rtol=_JAC_CHECK_RTOL, atol=atol + _JAC_ROUNDING * rounding
        ):
            msg = "Compiled Jacobian disagrees with the model"
            raise NativeLoweringError(msg)
    if n and not checked:
        msg = "Compiled Jacobian can't be checked, the model isn't finite"
        raise NativeLoweringError(msg)


def _check_one_sided(
    rhs: _Compiled, t: float, y: Array, pars: Array, columns: NDArray[np.intp]
) -> None:
    """Raise unless the solvers' one-sided differences of each column are finite.

    The forward difference (f(y + h) - f(y)) / h, else the backward one
    (f(y) - f(y - h)) / h, with h = `one_sided_jacobian_step`, as mxl-solvers'
    finite_jacobian tries them for columns whose central differences aren't
    finite.
    """
    f0 = rhs.rhs(t, y, pars)
    for j in columns:
        h = one_sided_jacobian_step(float(y[j]))
        up, down = y.copy(), y.copy()
        up[j] += h
        down[j] -= h
        forward = (rhs.rhs(t, up, pars) - f0) / h
        if np.isfinite(forward).all():
            continue
        backward = (f0 - rhs.rhs(t, down, pars)) / h
        if not np.isfinite(backward).all():
            msg = "Compiled Jacobian and its finite differences aren't finite at y0"
            raise NativeLoweringError(msg)


def _compile_jacobian(
    model: Any, backend: str, t: float, y0: Array, rhs: _Entry
) -> _Entry | None:
    """The model's compiled Jacobian.

    None if it can't be compiled, then the solvers use finite differences.
    """
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415

    key = ("jac", backend, fingerprint(model))
    if key in _CACHE:
        return _cache_hit(key)
    shared = None if (c := content_key(model)) is None else ("jac", backend, c)

    def check(entry: _Entry) -> None:
        _check_jacobian(
            entry.compiled, rhs.compiled, model, entry.par_names, t=t, y0=y0
        )

    entry: _Entry | None = None
    try:
        if (hit := _shared_hit(shared, check)) is not False:
            entry = hit  # type: ignore[assignment]
        else:
            low = differentiate.jacobian(lower(model))
            compiled = _backend_module(backend).compile_model(low)
            _check_jacobian(compiled, rhs.compiled, model, low.par_names, t=t, y0=y0)
            entry = _Entry(backend, compiled.blob, low.par_names, _compiled=compiled)
            if shared is not None:
                _share(shared, entry)
    except (NativeLoweringError, ArithmeticError, ValueError) as e:
        _LOGGER.debug("Native uses finite-difference Jacobians: %s", e)
        if shared is not None:
            _share(shared, None)
    _cache(key, entry, shared)
    return entry


def _check_outputs(
    compiled: _Compiled,
    model: Any,
    par_names: list[str],
    variables: pd.DataFrame,
    python: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    """Compare compiled outputs with the Python path, at perturbed states."""
    rng = np.random.default_rng(0)
    values = variables.to_numpy(dtype=float)[:1]
    scale = np.where(values > 0, values, 1.0)
    states = scale * rng.uniform(0.5, 1.5, (_CHECK_STATES, values.shape[1]))
    index = np.asarray(variables.index[:1], dtype=float)[0] + np.arange(
        _CHECK_STATES, dtype=float
    )
    expected = python(pd.DataFrame(states, index=index, columns=variables.columns))
    got = compiled.eval_rows(
        index, states, _parameters(model, par_names), expected.shape[1]
    )
    want = expected.to_numpy(dtype=float)
    finite = want[np.isfinite(want)]
    atol = _CHECK_RTOL * (np.abs(finite).max() if finite.size else 1.0) + 1e-12
    close = np.isclose(got, want, rtol=_CHECK_RTOL, atol=atol, equal_nan=True).all(
        axis=0
    )
    if not close.all():
        msg = f"Compiled outputs disagree with the model for {list(expected.columns[~close])}"
        raise NativeLoweringError(msg)


def _compile_outputs(
    model: Any,
    backend: str,
    variables: pd.DataFrame,
    python: Callable[[pd.DataFrame], pd.DataFrame],
) -> _Entry | None:
    """Compile every reportable value of a model, or return None if that's not possible."""
    key = ("outputs", backend, fingerprint(model))
    if key in _CACHE:
        return _cache_hit(key)
    shared = None if (c := content_key(model)) is None else ("outputs", backend, c)
    names: list[str] = []

    def check(entry: _Entry) -> None:
        if entry.names != names:
            msg = "Compiled outputs have other names"
            raise NativeLoweringError(msg)
        _check_outputs(entry.compiled, model, entry.par_names, variables, python)

    entry: _Entry | None = None
    try:
        names = [str(c) for c in python(variables.iloc[:1]).columns]
        if (hit := _shared_hit(shared, check)) is not False:
            entry = hit  # type: ignore[assignment]
        else:
            low = lower_outputs(model, names)
            compiled = _backend_module(backend).compile_model(low)
            _check_outputs(compiled, model, low.par_names, variables, python)
            entry = _Entry(backend, compiled.blob, low.par_names, names, compiled)
            if shared is not None:
                _share(shared, entry)
    except (NativeLoweringError, ArithmeticError, ValueError) as e:
        _LOGGER.debug("Native falls back to Python for simulation outputs: %s", e)
        if shared is not None:
            _share(shared, None)
    _cache(key, entry, shared)
    return entry


def args_time_course(
    model: Any,
    variables: pd.DataFrame,
    python: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    backend: str,
) -> pd.DataFrame | None:
    """Compute a simulation's reportable values in compiled code.

    `python` is the regular computation. It defines the columns and validates the
    compiled code once per model. Returns None if the model has to use it instead.
    """
    with _LOCK:
        if (entry := _compile_outputs(model, backend, variables, python)) is None:
            return None
        values = entry.compiled.eval_rows(
            np.asarray(variables.index, dtype=float),
            variables.to_numpy(dtype=float),
            _parameters(model, entry.par_names),
            len(entry.names),
        )
    return pd.DataFrame(values, index=variables.index, columns=entry.names)


@dataclass
class Native(AbstractIntegrator):
    """Integrator running compiled model code and a C solver outside Python.

    Attributes
    ----------
    rhs
        The model. Plain callables can't be compiled.
    y0
        Initial conditions.
    jacobian
        Ignored, see `jacobian_method`.
    atol
        Absolute tolerance for the solver.
    rtol
        Relative tolerance for the solver.
    t0
        Initial time point.
    backend
        `llvm`, `wasm`, or `auto` to take the fastest one installed.
    method
        `Radau` (RADAU5, for stiff models), `LSODA`, which switches between Adams
        and BDF methods as stiffness changes (SciPy's own C code), or SUNDIALS' CVODE
        with BDF (`CVODE_BDF`, stiff) or Adams-Moulton (`CVODE_Adams`, non-stiff)
        methods, the solver Assimulo's `CVode` runs too.
    jacobian_method
        `finite_difference` lets the solver build the Jacobian from differences of the
        model, `analytic` compiles it (generated symbolically, checked against finite
        differences, falling back to them if it can't be compiled). Measured on
        mxl-models with Radau, `analytic` costs 3-25x more compile time and solves
        about as fast (median 1.1x slower), so it isn't the default.
    reuse_jacobian
        Radau only. Reuse Jacobians for longer. Faster on larger stiff models, but less accurate
        on some small ones, and too rough for fits that use finite differences.
    nmax
        Maximal number of solver steps.
    max_tape_bytes
        Memory bound of the solve a discrete adjoint records (see
        `mxlpy.adjoint_sensitivities`), 1 GiB by default. Beyond it,
        `discrete_adjoint` raises `TapeTooLarge`, `adjoint` and `auto` use the
        continuous adjoint. For op trees run in C it is the budget of all live
        tree tapes of the solver library together: a new tape gets what the
        live ones leave, and beyond that checkpoints and recomputes (slower,
        the same gradient).
    event_state
        What the model's events carry over between integrations, cleared by `reset`.
        Events run in the solver library too, with Scipy's rules. An event
        function that can't be compiled raises `NativeLoweringError` naming it.

    """

    compiles_model: ClassVar[bool] = True
    supports_events: ClassVar[bool] = True

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    atol: float = 1e-8
    rtol: float = 1e-8
    t0: float = 0.0
    backend: Literal["auto", "llvm", "wasm"] = "auto"
    method: Method = "Radau"
    jacobian_method: Literal["analytic", "finite_difference"] = "finite_difference"
    reuse_jacobian: bool = False
    nmax: int = 2_000_000
    max_tape_bytes: float = 2**30
    event_state: EventState = field(default_factory=EventState)
    _y0_orig: tuple[float, ...] = field(default_factory=tuple)
    _t0_orig: float = 0.0

    def __post_init__(self) -> None:
        """Pick a backend and compile, so an unsupported model fails right away."""
        self._y0_orig = self.y0
        if self.method not in METHODS:
            msg = (
                f"Native supports the methods {', '.join(METHODS)}, not {self.method!r}"
            )
            raise ValueError(msg)
        if self.jacobian_method not in ("analytic", "finite_difference"):
            msg = (
                "Native's jacobian_method must be 'analytic' or 'finite_difference', "
                f"not {self.jacobian_method!r}"
            )
            raise ValueError(msg)
        if self.reuse_jacobian and self.method != "Radau":
            msg = "reuse_jacobian only applies to Radau"
            raise ValueError(msg)
        if self.backend not in ("auto", "llvm", "wasm"):
            msg = f"Native's backend must be 'auto', 'llvm' or 'wasm', not {self.backend!r}"
            raise ValueError(msg)
        if self.backend == "auto":
            self.backend = _pick_backend()  # type: ignore[assignment]
        elif (reason := problem(self.backend)) is not None:
            msg = f"Native's {self.backend} backend can't be used: {reason}"
            raise ImportError(msg)
        y0 = np.asarray(self.y0, dtype=float)
        _compile(self.rhs, self.backend, self.t0, y0)
        if model_events(self.rhs):
            self._compile_events(y0)

    def _compile_events(self, y0: Array) -> CompiledEvents:
        from mxlpy.integrators._native.events import compile_events  # noqa: PLC0415

        with _LOCK:
            return compile_events(self.rhs, self.backend, self.t0, y0)

    @property
    def args_fn(self) -> Callable:
        """Compiled replacement for the Python computation of simulation outputs."""
        return partial(args_time_course, backend=self.backend)

    def reset(self) -> None:
        """Reset the integrator."""
        self.t0 = self._t0_orig
        self.y0 = self._y0_orig
        self.event_state = EventState()

    def continue_from(self, t0: float, state: EventState) -> None:
        """Start at `t0` instead of 0, with what the events carried over."""
        self.t0 = self._t0_orig = float(t0)
        self.event_state = state

    def _solve(
        self, t_out: Array, *, both_rows: bool | None = None
    ) -> tuple[Array, EventRows] | None:
        """The state at the end and the rows; None if the solver failed.

        `both_rows`: in place of the event state's.
        """
        if model_events(self.rhs):
            if both_rows is None:
                both_rows = self.event_state.both_rows
            return self._solve_events(t_out, both_rows=both_rows)
        if (res := self._solve_plain(t_out)) is None:
            return None
        t, y = res
        return y[-1], EventRows(t, y, [])

    def _solve_events(
        self, t_out: Array, *, both_rows: bool
    ) -> tuple[Array, EventRows] | None:
        """`_solve` of a model with events, continuing from `event_state`."""
        from mxlpy.integrators._native import events  # noqa: PLC0415

        y0 = np.asarray(self.y0, dtype=float)
        with _LOCK:
            entry = _compile(self.rhs, self.backend, self.t0, y0)
            compiled = self._compile_events(y0)
            jac = (
                _compile_jacobian(self.rhs, self.backend, self.t0, y0, entry)
                if self.jacobian_method == "analytic"
                else None
            )
            code, y, rows = events.integrate(
                self.rhs,
                self.event_state,
                compiled,
                backend=self.backend,
                rhs=entry.compiled,
                jacobian=None if jac is None else jac.compiled,
                method=self.method,
                reuse_jacobian=self.reuse_jacobian,
                rtol=self.rtol,
                atol=self.atol,
                nmax=self.nmax,
                y0=y0,
                pars=_parameters(self.rhs, entry.par_names),
                t_out=t_out,
                both_rows=both_rows,
            )
        return None if code < 0 else (y, rows)

    def _solve_plain(self, t_out: Array) -> tuple[Array, Array] | None:
        y0 = np.asarray(self.y0, dtype=float)
        if t_out[-1] == t_out[0]:
            return t_out, np.tile(y0, (len(t_out), 1))
        with _LOCK:
            entry = _compile(self.rhs, self.backend, self.t0, y0)
            jac = (
                _compile_jacobian(self.rhs, self.backend, self.t0, y0, entry)
                if self.jacobian_method == "analytic"
                else None
            )
            pars = _parameters(self.rhs, entry.par_names)
            with interruptible(self.backend):
                idid, values = entry.compiled.solve(
                    y0,
                    pars,
                    t_out,
                    rtol=self.rtol,
                    atol=self.atol,
                    nmax=self.nmax,
                    method=self.method,
                    reuse_jacobian=self.reuse_jacobian,
                    jacobian=0 if jac is None else jac.compiled.address,
                )
        return None if idid <= 0 else (t_out, values)

    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system.

        Parameters
        ----------
        t_end
            End time of the integration.
        steps
            Number of evenly spaced steps. Defaults to 99 if None, like Scipy.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        steps = 100 if steps is None else steps + 1
        return self.integrate_time_course(
            time_points=np.linspace(self.t0, t_end, steps, dtype=float)
        )

    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system, returning values at the given time points.

        Parameters
        ----------
        time_points
            Time points for the integration, in increasing order.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        t_out = np.asarray(time_points, dtype=float)
        if t_out[0] != self.t0:
            t_out = np.insert(t_out, 0, self.t0)
        if (np.diff(t_out) < 0).any():
            msg = (
                "Native needs time points in increasing order, starting at or after t0"
            )
            raise ValueError(msg)
        if (res := self._solve(t_out)) is None:
            return Result(IntegrationFailure())
        y, rows = res
        self.t0 = float(t_out[-1])
        self.y0 = tuple(y)
        return Result(
            TimeCourse(time=rows.time, values=rows.values, parameters=rows.parameters)
        )

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
        step_size: int = 100,
        max_steps: int = 1000,
        n_time_points: int = 100,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system to steady state.

        Parameters
        ----------
        tolerance
            Tolerance for determining steady state.
        rel_norm
            Whether to use relative normalization.
        oscillation_detector
            Callable that returns an exception if a segment oscillates, or None.
            Pass `detect_oscillations` to enable detection.
            Default: `no_oscillation_detection` (disabled).
        step_size
            Length of each integration segment.
        max_steps
            Maximum number of segments.
        n_time_points
            Number of points per segment that the oscillation detector sees.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing the steady-state time and values.

        """
        state = self.event_state.search()
        if self.event_state.pending or any(
            ev.is_delayed for ev in model_events(self.rhs).values()
        ):
            # A re-firing delayed event would never drain the queue.
            msg = "simulate_to_steady_state does not support delayed events"
            raise NotImplementedError(msg)
        self.reset()
        # As Scipy: a fresh run, but `once` events that fired stay fired
        self.event_state = state
        y1 = np.asarray(self.y0, dtype=float)
        for _ in range(max_steps):
            t_start = self.t0
            t_end = t_start + step_size
            grid = np.linspace(t_start, t_end, n_time_points)
            if (res := self._solve(grid, both_rows=True)) is None:
                return Result(IntegrationFailure())
            y2, (t, y, _) = res
            # An event that executed added a row: not steady, however small the change
            executed = len(t) > n_time_points
            diff = (y2 - y1) / y1 if rel_norm else y2 - y1
            if not executed and np.linalg.norm(diff, ord=2) < tolerance:
                if model_events(self.rhs):  # they carry on from here
                    self.t0, self.y0 = t_end, tuple(y2)
                overrides = self.event_state.overrides
                return Result(
                    TimeCourse(
                        time=np.array([t_end], dtype=float),
                        values=np.array([y2], dtype=float),
                        parameters=[(0, dict(overrides))] if overrides else [],
                    )
                )
            if oscillation_detector is not None:
                var_names = [str(i) for i in range(y.shape[1])]
                if (osc := oscillation_detector(y, var_names, times=t)) is not None:
                    return Result(osc)
            y1 = y2
            self.t0 = t_end
            self.y0 = tuple(y2)
        return Result(NoSteadyState())
