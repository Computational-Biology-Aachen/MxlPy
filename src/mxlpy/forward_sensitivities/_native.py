# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Forward sensitivities in compiled code, for the `Native` integrator.

The augmented system (states and their sensitivities, `differentiate.augmented`)
is compiled by Native's LLVM or wasm backend and solved like a model by the
same C solvers, as the compiled Levenberg-Marquardt fit does. The solvers
difference the Jacobian of the whole augmented system.

The compiled code only depends on the model's structure: one direction per
compiled parameter with S(0) = 0, and one state-seeded direction per requested
name with non-zero initial sensitivities. The requested sensitivities are their
linear combination with the (numeric) chain-rule factors. It's checked
against Native's compiled model and shared with parallel workers by content
(`integrators._native.compiled.shared`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    backend_module,
    cached,
    check_tangents,
    compile_augmented,
    initial_values,
    lower_checked,
    native_options,
    parameters,
    shared,
)
from mxlpy.types import IntegrationFailure

if TYPE_CHECKING:
    from mxlpy.integrators import IntegratorType
    from mxlpy.integrators.int_native import _Entry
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

    par_names: list[str]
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
    model: DynamicModel, wrt: list[str], n_free: int, backend: str, plain: _Entry
) -> _Compiled:
    """The checked augmented system, shared with parallel workers.

    `plain` is Native's compiled model, which the check differences.
    """
    y0 = initial_values(model)

    def build() -> tuple[list[str], list[Any]]:
        low, theta = lower_checked(model, wrt)
        if low.par_names != plain.par_names:
            msg = "the compiled model reads other parameters"
            raise NativeUnsupported(msg)
        _, augmented = compile_augmented(
            low,
            theta,
            backend=backend_module(backend),
            pars=parameters(model, low.par_names),
            y0=y0,
            n_free=n_free,
            plain=plain.compiled,
        )
        return low.par_names, [augmented]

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

    par_names, (augmented,) = shared(
        model,
        ("native_forward", tuple(wrt), n_free),
        backend,
        ("augmented",),
        build=build,
        check=check,
    )
    return _Compiled(par_names=par_names, function=augmented)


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
    t0: float | None = None,
) -> tuple[Array, Array, Array] | Exception:
    """States and sensitivities to the requested names at `time_points`.

    `compiled_wrt` are parameters (including those set by initial
    assignments), `chain` is d (compiled_wrt) / d (requested), `s0` the
    initial sensitivities (states x requested), at `t0` (default: the
    integrator's).
    Returns the time points (`t0` prepended if missing), the states
    (time x states) and the sensitivities (time x states x requested), or the
    solver's failure. Raises `NativeUnsupported` for problems it can't run,
    `TooLarge` if `capped` and Radau would be slower than finite differences.
    """
    from mxlpy.integrators._native.lower import NativeLoweringError  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415
    from mxlpy.integrators.int_native import _compile as _compile_plain  # noqa: PLC0415

    native_options(integrator)
    # The integrator itself checks its options and resolves the backend, like
    # for a simulation (compiling the plain model, which is cached)
    try:
        native: Any = integrator(model, tuple(x0), None)  # type: ignore[arg-type]
    except NativeLoweringError as e:
        raise NativeUnsupported(str(e)) from e
    backend, method = str(native.backend), str(native.method)
    t0 = float(native.t0) if t0 is None else float(t0)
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
    c = cached(
        model,
        ("native_forward", backend, tuple(compiled_wrt), len(free)),
        lambda: _compile(
            model,
            compiled_wrt,
            len(free),
            backend,
            # Cached, Native compiled it when it was created
            _compile_plain(model, backend, t0, np.asarray(x0, dtype=float)),
        ),
    )
    pars = parameters(model, c.par_names)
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
