# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Forward sensitivities in compiled code, for the `Native` integrator.

The augmented system (states and their sensitivities, `differentiate.augmented`)
is compiled by Native's LLVM or wasm backend. Radau and LSODA solve it like a
model, differencing the Jacobian of the whole augmented system. The CVODE
methods integrate only the states as a model (with Native's Jacobian) and the
sensitivities with CVODES' own corrector (mxlpy-native's `mxn_cvode_sens`),
the compiled augmented system as their right-hand side for all directions at
once: the Newton matrix stays n x n.

The compiled code only depends on the model's structure: one direction per
compiled parameter with S(0) = 0, and one state-seeded direction per requested
name with non-zero initial sensitivities. The requested sensitivities are their
linear combination with the (numeric) chain-rule factors. It's checked
against Native's compiled model and shared with parallel workers by content
(`integrators._native.compiled.shared_augmented`, which the compiled fit uses
too).

References
----------
- CVODES: Serban & Hindmarsh (2005). CVODES: the sensitivity-enabled ODE solver in
  SUNDIALS. Proc. ASME IDETC/CIE, vol. 6. https://doi.org/10.1115/DETC2005-85597
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    native_options,
    parameters,
    shared_augmented,
)
from mxlpy.types import IntegrationFailure

if TYPE_CHECKING:
    from mxlpy.integrators import IntegratorType
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "RADAU_MAX_SIZE",
    "NativeUnsupported",
    "SensitivityFailure",
    "TooLarge",
    "free_directions",
    "supports",
    "time_course",
    "too_large",
]

# Largest augmented system n (1 + directions) Radau solves faster than finite
# differences of Native simulations: it factorises the dense system nearly
# every step. Measured 2026-12-01 on the mxl-perf chain (rtol 1e-8, 20 points):
# 1.4x faster at 294, 2.1x slower at 448. LSODA reuses its factorisations and
# CVODE factorises only the states' n x n matrix (CVODES), so they have no cap.
RADAU_MAX_SIZE = 300

# CVODES' sensitivity corrector for the CVODE methods: 1 simultaneous, 2 staggered.
# Simultaneous: as fast as staggered here, and staggered stalled on a stiff case
# simultaneous solves (#233 benchmark, 2026-12-08)
_SENS_ISM = 1
# mxn_cvode_sens' flags of a sensitivity right-hand side that kept failing
_SENS_RHS_FLAGS = range(-44, -40)


class SensitivityFailure(IntegrationFailure):
    """Native's CVODE failed on the forward sensitivities' time course.

    Names the sensitivity solve when mxn_cvode_sens' counters show it failed:
    they only count in CVODES' staggered corrector, so with the simultaneous
    one (`_SENS_ISM`) only a failing sensitivity right-hand side is named.
    """

    def __init__(self, flag: int, stats: Array) -> None:
        """From mxn_cvode_sens' flag and counters."""
        msg = f"CVODE failed with flag {flag}"
        _, _, _, err, solve, conv = (int(v) for v in stats)
        if flag in _SENS_RHS_FLAGS:
            msg += ": the sensitivity solve failed (its right-hand side kept failing)"
        elif flag in (-3, -4) and (err or solve or conv):
            msg += (
                f": the sensitivity solve failed ({solve} steps with failed "
                f"sensitivity solves, {conv} sensitivity convergence failures, "
                f"{err} sensitivity error test failures)"
            )
        Exception.__init__(self, msg)
        self.flag = flag


class TooLarge(NativeUnsupported):
    """Finite differences are faster than this augmented system."""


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
    from mxlpy.integrators._native.interrupt import interruptible  # noqa: PLC0415
    from mxlpy.integrators._native.lower import NativeLoweringError  # noqa: PLC0415
    from mxlpy.integrators.int_native import (  # noqa: PLC0415
        _LOCK,
        _compile_jacobian,
    )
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
    # Cached, Native compiled it when it was created
    plain = _compile_plain(model, backend, t0, np.asarray(x0, dtype=float))
    augmented = shared_augmented(
        model, compiled_wrt, len(free), backend=backend, plain=plain
    )
    pars = parameters(model, plain.par_names)
    z0 = np.concatenate([x0, np.zeros(n * m_c), *(s0[:, r] for r in free)]).astype(
        float
    )
    if t_out[-1] == t_out[0]:
        z = np.tile(z0, (len(t_out), 1))
    elif method.startswith("CVODE"):
        with _LOCK:
            jac = (
                _compile_jacobian(
                    model, backend, t0, np.asarray(x0, dtype=float), plain
                )
                if native.jacobian_method == "analytic"
                else None
            )
            with interruptible(backend):
                flag, z, stats = augmented.solve_sensitivities(
                    z0,
                    pars,
                    t_out,
                    model=plain.compiled.address,
                    n=n,
                    rtol=float(native.rtol),
                    atol=float(native.atol),
                    nmax=int(native.nmax),
                    adams=method == "CVODE_Adams",
                    ism=_SENS_ISM,
                    jacobian=0 if jac is None else jac.compiled.address,
                )
        if flag <= 0:
            return SensitivityFailure(flag, stats)
    else:
        with _LOCK, interruptible(backend):
            idid, z = augmented.solve(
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
