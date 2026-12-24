# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""What compiled fits and sensitivities share before running Native's code.

The compiled Levenberg-Marquardt fit (`fit._native`), the compiled forward
sensitivities and the compiled adjoints lower the model, map the parameters
they differentiate to the compiled parameter vector, compile with one of
Native's backends and check the derivatives against central differences.
Problems they can't run raise `NativeUnsupported`, and callers fall back to
the Python paths. `shared` keeps the compiled code in Native's content-keyed
store, which parallel workers receive, so they don't compile it again.

Imports no backend at module level, so the checks work without one.
"""

from __future__ import annotations

import ctypes as ct
import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy.symbolic.jacobian import _GENERATED, all_parameter_values

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from mxlpy.integrators import IntegratorType
    from mxlpy.integrators._native.lower import Lowered
    from mxlpy.integrators.int_native import _Entry
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "CHECK_RTOL",
    "CheckFailed",
    "NativeBackendUnusable",
    "NativeUnsupported",
    "backend_module",
    "cached",
    "check_tangents",
    "initial_values",
    "library",
    "lower_checked",
    "native_options",
    "parameters",
    "shared",
    "shared_augmented",
    "shared_derived",
    "shared_plain",
]

_LOGGER = logging.getLogger(__name__)

# Compiled derivatives vs central differences of the compiled model
CHECK_RTOL = 1e-5


class NativeUnsupported(Exception):
    """Compiled code can't run this problem."""


class CheckFailed(NativeUnsupported):
    """Compiled derivatives failed their check at the model's current values.

    Other values (e.g. another start of a fit) may pass it.
    """

    # The values it was checked at, see `cached`
    at: Hashable = None


class NativeBackendUnusable(ImportError):
    """An explicitly named Native backend can't be used (see `native_options`).

    Code falling back on errors (finite differences, scipy, another method)
    re-raises it: the user named the backend, so silently running something
    else would hide the problem.
    """


def native_module() -> Any:
    """`mxlpy.integrators.int_native`, which needs a Native backend installed.

    Raises `NativeUnsupported` with its install hint (`pip install
    "mxlpy[native]"`) if none is: callers that can run without Native fall
    back, those that need it say what to install.
    """
    try:
        from mxlpy.integrators import int_native  # noqa: PLC0415
    except ImportError as e:
        raise NativeUnsupported(str(e)) from e
    return int_native


def native_options(integrator: IntegratorType) -> tuple[str, Callable[[str], Any]]:
    """Backend of a Native integrator and a getter of its other options.

    The one resolver of Native's backend for compiled derivatives and fits.
    The getter returns the integrator's keyword argument, else Native's
    default. "auto" takes Native's order (llvm, else wasm) and raises
    `NativeUnsupported` (callers fall back) if none works, as for other
    integrators. An explicitly named backend that can't be used raises
    ImportError with the message of Native's constructor, like a simulation
    with that integrator does, rather than silently running something else.
    """
    from mxlpy.forward_sensitivities._core import _unwrap  # noqa: PLC0415
    from mxlpy.integrators._native.backends import problem  # noqa: PLC0415

    native = native_module()
    Native, _pick_backend = native.Native, native._pick_backend  # noqa: SLF001
    base, kwargs = _unwrap(integrator)
    if not (isinstance(base, type) and issubclass(base, Native)):
        msg = "the integrator isn't Native"
        raise NativeUnsupported(msg)

    def get(name: str) -> Any:
        return kwargs.get(name, getattr(base, name))

    backend = str(get("backend"))
    if backend == "auto":
        try:
            return _pick_backend(), get
        except ImportError as e:
            raise NativeUnsupported(str(e)) from e
    if (reason := problem(backend)) is not None:
        msg = f"Native's {backend} backend can't be used: {reason}"
        raise NativeBackendUnusable(msg)
    return backend, get


def backend_module(name: str) -> Any:
    """Native's `llvm` or `wasm` backend module."""
    if name == "wasm":
        from mxlpy.integrators._native import wasm_backend  # noqa: PLC0415

        return wasm_backend
    from mxlpy.integrators._native import llvm_backend  # noqa: PLC0415

    return llvm_backend


def library(backend: str) -> Callable[[str, list[Any]], Any]:
    """A caller of the solver library's exports: name, then (kind, value) arguments."""
    from mxlpy.integrators._native.calls import call_llvm, call_wasm  # noqa: PLC0415

    if backend == "wasm":
        from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

        return lambda name, args: call_wasm(_runtime(), name, args)
    import mxlpy_native  # noqa: PLC0415

    lib = mxlpy_native.load()
    lib.mxn_event_state_new.restype = ct.c_ssize_t
    return lambda name, args: call_llvm(getattr(lib, name), args)


def lower_checked(
    model: DynamicModel, wrt: list[str], *, label: str = ""
) -> tuple[Lowered, list[int]]:
    """The lowered model and the compiled parameter indices of `wrt`.

    Raises `NativeUnsupported` for models that don't lower or use arrays or
    data, and for `wrt` that aren't parameters (`label` prefixes them in the
    message).
    """
    from mxlpy.integrators._native.lower import (  # noqa: PLC0415
        NativeLoweringError,
        lower,
    )

    try:
        low = lower(model)
    except NativeLoweringError as e:
        raise NativeUnsupported(str(e)) from e
    if low.arrays or low.data:
        msg = "the model uses arrays or data"
        raise NativeUnsupported(msg)
    if unknown := [k for k in wrt if k not in low.par_names]:
        msg = f"{label}{unknown} aren't model parameters"
        raise NativeUnsupported(msg)
    return low, [low.par_names.index(k) for k in wrt]


def parameters(model: DynamicModel, names: list[str]) -> Array:
    """Compiled parameter vector, including parameters set by initial assignments.

    The solvers read it even when a model has none, so it's never empty.
    """
    values = all_parameter_values(model)
    return np.array([values[k] for k in names] or [0.0], dtype=float)


def initial_values(model: DynamicModel) -> Array:
    """The model's initial values, in variable order."""
    x0 = model.get_initial_conditions()
    return np.array([x0[k] for k in model.get_variable_names()], dtype=float)


def cached[T](
    model: DynamicModel,
    key: tuple,
    build: Callable[[], T],
    *,
    at: Hashable = None,
) -> T:
    """`build()` once per model structure, raising its cached `NativeUnsupported`.

    Failures are cached too, so a fit doesn't retry them for every gradient.
    A `CheckFailed` depends on the values it was checked at (`at`, e.g. the
    parameters and initial values): it's only raised again at the same ones,
    otherwise built again. Compiling for wasm uses the process-wide store,
    like Native's own calls, so this holds Native's lock.
    """
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    def attempt() -> T | NativeUnsupported:
        try:
            return build()
        except CheckFailed as e:
            e.at = at
            return e
        except NativeUnsupported as e:
            return e

    with _LOCK:
        entries = _GENERATED.setdefault(model._structure, {})  # noqa: SLF001
        if key not in entries or (
            isinstance(old := entries[key], CheckFailed) and old.at != at
        ):
            entries[key] = attempt()
        result = entries[key]
    if isinstance(result, NativeUnsupported):
        raise result
    return result


def shared(
    model: DynamicModel,
    key: tuple,
    backend: str,
    roles: tuple[str, ...],
    *,
    build: Callable[[], tuple[list[str], list[Any]]],
    check: Callable[[list[str], list[Any]], None],
) -> tuple[list[str], list[Any]]:
    """Compiled functions (one per role) and the parameter order they read.

    Shared through Native's `_SHARED`, by the model's content key, so they
    serve copies of the model in parallel workers and are sent to them. Hits
    have to pass `check(par_names, functions)`, otherwise, or without a hit,
    `build()` compiles and checks them. Failures aren't shared, `cached` keeps
    them per structure. Call it holding Native's lock, as `cached` does.
    """
    from mxlpy.integrators._native.lower import content_key  # noqa: PLC0415
    from mxlpy.integrators.int_native import _SHARED, _Entry, _share  # noqa: PLC0415

    c = content_key(model)
    keys = [] if c is None else [(*key, backend, c, role) for role in roles]
    hits = [e for k in keys if isinstance(e := _SHARED.get(k), _Entry)]
    if keys and len(hits) == len(keys):
        par_names = hits[0].par_names
        try:
            functions = [e.compiled for e in hits]
            check(par_names, functions)
        except Exception as e:  # noqa: BLE001  code another process compiled
            _LOGGER.debug("Recompiling, as shared compiled code failed: %r", e)
        else:
            for k in keys:
                _SHARED.move_to_end(k)
            return par_names, functions
    par_names, functions = build()
    for k, f in zip(keys, functions, strict=True):
        _share(k, _Entry(backend, f.blob, par_names, _compiled=f))
    return par_names, functions


def check_tangents(
    compiled: Any,
    plain: Any,
    *,
    theta: list[int],
    pars: Array,
    y0: Array,
    n_free: int = 0,
) -> None:
    """Compare the compiled sensitivities with central differences of the model.

    Like the adjoint check: at the model's parameters, at y0 every entry the
    differences can evaluate must agree, at random states around y0 the
    finite ones. The expected tangent `J s_j + df/dp_k` (`J s_j` for the
    `n_free` directions after `theta`, see `differentiate.augmented`) uses
    value-relative steps per state and parameter.
    """
    from mxlpy.integrators.int_native import (  # noqa: PLC0415
        central_differences,
        derivatives_agree,
    )
    from mxlpy.integrators.utils import check_states  # noqa: PLC0415

    rng = np.random.default_rng(0)
    n, m = len(y0), len(theta) + n_free
    columns = [*range(n), *(n + k for k in theta)]
    for i, y in enumerate(check_states(np.asarray(y0, dtype=float), 2, seed=0)):
        s = rng.uniform(-1, 1, n * m)
        out = compiled.rhs(0.0, np.concatenate([y, s]), pars)

        # The states' rhs, then the j-th tangent J s_j + df/dp_k, parameter-major
        # like the outputs. The states matter for code shared by another
        # process, whose model only had the same content key.
        def expected(scale: float, y: Array = y, s: Array = s) -> Array:
            d = central_differences(
                lambda x, p: plain.rhs(0.0, x, p), y, pars, columns, scale=scale
            )
            return np.concatenate(
                [
                    plain.rhs(0.0, y, pars),
                    *(
                        d[:, :n] @ s[j * n : (j + 1) * n]
                        + (d[:, n + j] if j < len(theta) else 0.0)
                        for j in range(m)
                    ),
                ]
            )

        got = out[: n + n * m]
        agree = derivatives_agree(got, expected, strict=i == 0, rtol=CHECK_RTOL)
        if agree is None:
            if i == 0:
                msg = "compiled sensitivities can't be checked, the model isn't finite at y0"
                raise CheckFailed(msg)
            continue
        if not agree:
            msg = "compiled sensitivities disagree with the model"
            raise CheckFailed(msg)


def _compile_augmented(
    low: Lowered,
    theta: list[int],
    *,
    backend: Any,
    plain: Any,
    pars: Array,
    y0: Array,
    n_free: int = 0,
) -> Any:
    """Compile the augmented system (`differentiate.augmented`'s), checked against `plain`."""
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415

    try:
        augmented = backend.compile_model(
            differentiate.augmented(low, theta, n_free=n_free)
        )
    except Exception as e:
        msg = f"the sensitivities can't be compiled ({e})"
        raise NativeUnsupported(msg) from e
    check_tangents(augmented, plain, theta=theta, pars=pars, y0=y0, n_free=n_free)
    return augmented


def _check_gradients(
    gradient_fn: Any,
    derived_fn: Any,
    *,
    n: int,
    n_derived: int,
    theta: list[int],
    pars: Array,
    y0: Array,
    at_y0: bool = True,
) -> None:
    """Compare the compiled derived-target gradients with central differences.

    At y0 (unless not `at_y0`: functions evaluated at other states, which may
    have a kink there) every entry the differences can evaluate must agree, at
    a random state around it the finite ones (see `checked_entries`). Uses `eval_rows`
    with explicit output sizes: `rhs` sizes its output like the state, but
    these functions have other numbers of outputs.
    """
    from mxlpy.integrators.int_native import (  # noqa: PLC0415
        central_differences,
        derivatives_agree,
    )
    from mxlpy.integrators.utils import check_states  # noqa: PLC0415

    m = len(theta)
    t = np.zeros(1)

    def derived(state: Array, parameters: Array) -> Array:
        return derived_fn.eval_rows(t, state[None, :], parameters, n_derived)[0]

    columns = [*range(n), *(n + k for k in theta)]
    for i, y in enumerate(check_states(np.asarray(y0, dtype=float), 1, seed=1)):
        if i == 0 and not at_y0:
            continue
        grads = gradient_fn.eval_rows(t, y[None, :], pars, n_derived * (n + m))[0]
        for col in range(n + m):
            # Per derived target: its derivatives along all n + m directions
            got = grads[col :: n + m]

            def fd(scale: float, y: Array = y, col: int = col) -> Array:
                return central_differences(derived, y, pars, columns, scale=scale)[
                    :, col
                ]

            if derivatives_agree(got, fd, strict=i == 0, rtol=CHECK_RTOL) is False:
                msg = "compiled derived-target gradients disagree with the model"
                raise CheckFailed(msg)


def _compile_derived(
    model: Any,
    derived: list[str],
    theta: list[int],
    *,
    n: int,
    pars: Array,
    y0: Array,
    backend: Any,
) -> tuple[Any, Any]:
    """Compile derived targets and their gradients [d/dy, d/dtheta], checked numerically."""
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415
    from mxlpy.integrators._native.lower import (  # noqa: PLC0415
        NativeLoweringError,
        lower_outputs,
    )

    try:
        outputs = lower_outputs(model, derived)
    except NativeLoweringError as e:
        raise NativeUnsupported(str(e)) from e
    if outputs.arrays or outputs.data:
        msg = "derived targets use arrays or data"
        raise NativeUnsupported(msg)
    try:
        derived_fn = backend.compile_model(outputs)
        gradient_fn = backend.compile_model(differentiate.gradients(outputs, theta))
    except Exception as e:
        msg = f"the derived targets can't be compiled ({e})"
        raise NativeUnsupported(msg) from e
    _check_gradients(
        gradient_fn,
        derived_fn,
        n=n,
        n_derived=len(derived),
        theta=theta,
        pars=pars,
        y0=y0,
    )
    return derived_fn, gradient_fn


def _checked_at(model: DynamicModel, par_names: list[str]) -> tuple[float, ...]:
    """The parameters and initial values the checks use, as a `cached` `at`."""
    return (*parameters(model, par_names), *initial_values(model))


def shared_plain(model: DynamicModel, *, backend: str, par_names: list[str]) -> _Entry:
    """Native's compiled model (its own cached entry), checked to read `par_names`.

    Call it after `lower_checked`: Native also compiles models with arrays or
    data, which the compiled fits and sensitivities reject.
    """
    from mxlpy.integrators._native.lower import NativeLoweringError  # noqa: PLC0415
    from mxlpy.integrators.int_native import _compile  # noqa: PLC0415

    try:
        entry = _compile(model, backend, 0.0, initial_values(model))
    except (NativeLoweringError, ArithmeticError, ValueError) as e:
        raise NativeUnsupported(str(e)) from e
    if entry.par_names != par_names:
        msg = "the compiled model reads other parameters"
        raise NativeUnsupported(msg)
    return entry


def shared_augmented(
    model: DynamicModel,
    wrt: list[str],
    n_free: int,
    *,
    backend: str,
    plain: _Entry,
    low: Lowered | None = None,
) -> Any:
    """The checked augmented system, cached per structure and shared by content.

    One unit for the forward sensitivities and the fit (`n_free=0`), keyed by
    `wrt` in order: its sensitivities are parameter-major in that order.
    `plain` is Native's compiled model, which the check differences; `low`
    the model lowered by `lower_checked`, if the caller has it.
    """
    y0 = initial_values(model)

    def build() -> tuple[list[str], list[Any]]:
        lowered, theta = (
            lower_checked(model, wrt)
            if low is None
            else (low, [low.par_names.index(k) for k in wrt])
        )
        if lowered.par_names != plain.par_names:
            msg = "the compiled model reads other parameters"
            raise NativeUnsupported(msg)
        augmented = _compile_augmented(
            lowered,
            theta,
            backend=backend_module(backend),
            plain=plain.compiled,
            pars=parameters(model, lowered.par_names),
            y0=y0,
            n_free=n_free,
        )
        return lowered.par_names, [augmented]

    def check(par_names: list[str], functions: list[Any]) -> None:
        if par_names != plain.par_names:
            msg = "the compiled model reads other parameters"
            raise NativeUnsupported(msg)
        check_tangents(
            functions[0],
            plain.compiled,
            theta=[par_names.index(k) for k in wrt],
            pars=parameters(model, par_names),
            y0=y0,
            n_free=n_free,
        )

    def unit() -> Any:
        _, (augmented,) = shared(
            model,
            ("native_forward", tuple(wrt), n_free),
            backend,
            ("augmented",),
            build=build,
            check=check,
        )
        return augmented

    return cached(
        model,
        ("native_forward", backend, tuple(wrt), n_free),
        unit,
        at=_checked_at(model, plain.par_names),
    )


def shared_derived(
    model: DynamicModel,
    wrt: list[str],
    derived: list[str],
    *,
    backend: str,
    plain: _Entry,
) -> list[Any]:
    """The checked derived targets and their gradients, cached and shared.

    One unit for the fit and the adjoint. `plain` is Native's compiled model,
    whose parameter order the functions must read too.
    """
    par_names = plain.par_names
    y0 = initial_values(model)
    theta = [par_names.index(k) for k in wrt]

    def build() -> tuple[list[str], list[Any]]:
        functions = _compile_derived(
            model,
            derived,
            theta,
            n=len(y0),
            pars=parameters(model, par_names),
            y0=y0,
            backend=backend_module(backend),
        )
        return par_names, list(functions)

    def check(names: list[str], functions: list[Any]) -> None:
        if names != par_names:
            msg = "the derived targets read other parameters"
            raise NativeUnsupported(msg)
        _check_gradients(
            functions[1],
            functions[0],
            n=len(y0),
            n_derived=len(derived),
            theta=theta,
            pars=parameters(model, par_names),
            y0=y0,
        )

    def unit() -> list[Any]:
        return shared(
            model,
            ("native_derived", tuple(wrt), tuple(derived)),
            backend,
            ("derived", "gradient"),
            build=build,
            check=check,
        )[1]

    return cached(
        model,
        ("native_derived", backend, tuple(wrt), tuple(derived)),
        unit,
        at=_checked_at(model, par_names),
    )
