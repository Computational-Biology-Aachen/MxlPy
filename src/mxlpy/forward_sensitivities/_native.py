# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Forward sensitivities in compiled code, for the `Native` integrator.

The augmented system (states and their sensitivities, `differentiate.augmented`)
is compiled by Native's LLVM or wasm backend and solved like a model by the
same C solvers, as the compiled Levenberg-Marquardt fit does. The solvers
difference the Jacobian of the whole augmented system.

The compiled code only depends on the model's structure: one direction per
compiled parameter with S(0) = 0, and one state-seeded direction per requested
name with non-zero initial sensitivities. The requested sensitivities are their
linear combination with the (numeric) chain-rule factors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy.adjoint_sensitivities._native import (
    NativeUnsupported,
    _backend,
    native_options,
)
from mxlpy.symbolic.jacobian import _generated, all_parameter_values
from mxlpy.types import IntegrationFailure

if TYPE_CHECKING:
    from mxlpy.integrators import IntegratorType
    from mxlpy.integrators._native.lower import Lowered
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "RADAU_MAX_SIZE",
    "NativeUnsupported",
    "TooLarge",
    "free_directions",
    "supports",
    "time_course",
    "too_large",
]

# Largest augmented system n (1 + directions) Radau solves faster than finite
# differences of Native simulations: it factorises the dense system nearly
# every step. Measured 2026-12-01 on the mxl-perf chain (rtol 1e-8, 20 points):
# 1.4x faster at 294, 2.1x slower at 448. LSODA and CVODE reuse their
# factorisations and have no cap.
RADAU_MAX_SIZE = 300


class TooLarge(NativeUnsupported):
    """Finite differences are faster than this augmented system."""


@dataclass
class _Compiled:
    """The compiled augmented system, with the parameter order it reads."""

    low: Lowered
    function: Any


def supports(integrator: IntegratorType) -> bool:
    """Whether the integrator is a usable Native (models may still fail)."""
    try:
        native_options(integrator)
    except NativeUnsupported:
        return False
    return True


def free_directions(s0: Array) -> list[int]:
    """Requested names with non-zero initial sensitivities: state-seeded directions."""
    return [r for r in range(s0.shape[1]) if np.any(s0[:, r] != 0)]


def too_large(method: str, n: int, n_directions: int) -> str | None:
    """Why finite differences are faster than this augmented system, if they are."""
    size = n * (1 + n_directions)
    if method == "Radau" and size > RADAU_MAX_SIZE:
        return (
            f"Radau is slower than finite differences for {size} > {RADAU_MAX_SIZE}"
            " states and sensitivities (use LSODA or method='forward')"
        )
    return None


def _compile(
    model: DynamicModel, wrt: list[str], n_free: int, backend_name: str
) -> _Compiled:
    from mxlpy.fit._native import _check_tangents, _Unsupported  # noqa: PLC0415
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415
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
        msg = f"{unknown} aren't model parameters"
        raise NativeUnsupported(msg)
    theta = [low.par_names.index(k) for k in wrt]

    backend = _backend(backend_name)
    try:
        plain = backend.compile_model(low)
        augmented = backend.compile_model(
            differentiate.augmented(low, theta, n_free=n_free)
        )
    except Exception as e:
        msg = f"the sensitivities can't be compiled ({e})"
        raise NativeUnsupported(msg) from e
    values = all_parameter_values(model)
    pars = np.array([values[k] for k in low.par_names] or [0.0], dtype=float)
    y0 = np.array(list(model.get_initial_conditions().values()), dtype=float)
    try:
        _check_tangents(
            augmented, plain, low, theta=theta, pars=pars, y0=y0, n_free=n_free
        )
    except _Unsupported as e:
        raise NativeUnsupported(str(e)) from e
    return _Compiled(low=low, function=augmented)


def _try_compile(
    model: DynamicModel, wrt: list[str], n_free: int, backend: str
) -> _Compiled | NativeUnsupported:
    try:
        return _compile(model, wrt, n_free, backend)
    except NativeUnsupported as e:
        return e


def time_course(
    model: DynamicModel,
    time_points: Array,
    *,
    x0: Array,
    compiled_wrt: list[str],
    chain: Array,
    s0: Array,
    integrator: IntegratorType,
    capped: bool = False,
) -> tuple[Array, Array, Array] | Exception:
    """States and sensitivities to the requested names at `time_points`.

    `compiled_wrt` are parameters (including those set by initial
    assignments), `chain` is d (compiled_wrt) / d (requested), `s0` the
    initial sensitivities (states x requested), at the integrator's `t0`.
    Returns the time points (`t0` prepended if missing), the states
    (time x states) and the sensitivities (time x states x requested), or the
    solver's failure. Raises `NativeUnsupported` for problems it can't run,
    `TooLarge` if `capped` and Radau would be slower than finite differences.
    """
    from mxlpy.integrators._native.lower import NativeLoweringError  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    native_options(integrator)
    # The integrator itself checks its options and resolves the backend, like
    # for a simulation (compiling the plain model, which is cached)
    try:
        native: Any = integrator(model, tuple(x0), None)  # type: ignore[arg-type]
    except NativeLoweringError as e:
        raise NativeUnsupported(str(e)) from e
    backend, method, t0 = str(native.backend), str(native.method), float(native.t0)
    t_out = np.asarray(time_points, dtype=float)
    if len(t_out) == 0 or t_out[0] != t0:
        t_out = np.insert(t_out, 0, t0)
    if (np.diff(t_out) < 0).any():
        msg = "Native needs time points in increasing order, starting at or after t0"
        raise ValueError(msg)

    n, m_c = len(x0), len(compiled_wrt)
    free = free_directions(s0)
    if capped and (reason := too_large(method, n, m_c + len(free))) is not None:
        raise TooLarge(reason)
    # Failures are cached too, so a fit doesn't retry them for every gradient.
    # Compiling for wasm uses the process-wide store, like Native's own calls
    with _LOCK:
        c = _generated(
            model,
            ("native_forward", backend, tuple(compiled_wrt), len(free)),
            lambda: _try_compile(model, compiled_wrt, len(free), backend),
        )
    if isinstance(c, NativeUnsupported):
        raise c

    values = all_parameter_values(model)
    pars = np.array([values[k] for k in c.low.par_names] or [0.0], dtype=float)
    z0 = np.concatenate([x0, np.zeros(n * m_c), *(s0[:, r] for r in free)]).astype(
        float
    )
    if t_out[-1] == t_out[0]:
        z = np.tile(z0, (len(t_out), 1))
    else:
        with _LOCK:
            idid, z = c.function.solve(
                z0,
                pars,
                t_out,
                rtol=float(native.rtol),
                atol=float(native.atol),
                nmax=int(native.nmax),
                method=method,
                reuse_jacobian=bool(native.reuse_jacobian),
            )
        if idid <= 0:
            return IntegrationFailure()
    z = np.asarray(z, dtype=float)
    x = z[:, :n]
    # Direction-major: all states of the first direction, then the second, ...
    directions = z[:, n:].reshape(len(t_out), m_c + len(free), n)
    s = np.einsum("tjn,jr->tnr", directions[:, :m_c], chain)
    for i, r in enumerate(free):
        s[:, :, r] += directions[:, m_c + i]
    return t_out, x, s
