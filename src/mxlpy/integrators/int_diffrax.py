# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Diffrax integrator for solving ODEs.

Models that `generate_model_code_jax` can lower are compiled once per model
structure, with all parameters as runtime arguments, so parameter changes and
protocol steps reuse the compiled solve. Everything runs in float64.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from diffrax import (
    AbstractSolver,
    AbstractStepSizeController,
    Kvaerno5,
    ODETerm,
    PIDController,
    SaveAt,
    diffeqsolve,
)

from mxlpy._kinetic_builder import ArityMismatchError
from mxlpy.integrators._native.lower import NativeLoweringError, fingerprint
from mxlpy.integrators.abstract import (
    AbstractIntegrator,
    TimeCourse,
)
from mxlpy.integrators.utils import (
    OscillationDetector,
    check_states,
    no_oscillation_detection,
)
from mxlpy.meta._via_sym_repr import generate_model_code_jax
from mxlpy.types import ArrayLike, NoSteadyState, Result

__all__ = ["Diffrax"]

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from mxlpy.types import Rhs

_LOGGER = logging.getLogger(__name__)
_CACHE_SIZE = 32
_CHECK_RTOL = 1e-9
_CHECK_STATES = 2
# What generate_model_code_jax raises for models it can't lower
_CODEGEN_ERRORS = (ArityMismatchError, NotImplementedError, ValueError)


@dataclass(frozen=True)
class _Compiled:
    """A jitted `solve(y0, args, ts) -> ys` and the parameter order of `args`."""

    solve: Callable[[jax.Array, jax.Array, jax.Array], jax.Array]
    par_names: list[str]


# None for models that need the Python right-hand side
_CACHE: OrderedDict[Hashable, _Compiled | None] = OrderedDict()


def _solve(
    term: ODETerm,
    y0: Any,
    args: Any,
    ts: jax.Array,
    *,
    solver: AbstractSolver,
    stepsize_controller: AbstractStepSizeController,
) -> Any:
    return diffeqsolve(
        term,
        solver=solver,
        t0=ts[0],
        t1=ts[-1],
        dt0=None,
        y0=y0,
        args=args,
        max_steps=None,
        saveat=SaveAt(ts=ts),
        stepsize_controller=stepsize_controller,
    ).ys


def _disagreement(
    rhs: Callable[[float, jax.Array, jax.Array], jax.Array],
    model: Any,
    par_names: list[str],
    t: float,
    y0: tuple[float, ...],
) -> list[int]:
    """Variables where the generated rhs disagrees with the model itself.

    Compares at y0 and at random states around it, as the codegen can silently
    miscompile functions it doesn't understand. States the model can't
    evaluate are skipped, as are its non-finite entries.
    """
    pars = model.get_parameter_values()
    for y in check_states(np.asarray(y0, dtype=float), _CHECK_STATES, seed=0):
        try:
            expected = np.asarray(model(t, y), dtype=float)
        except (ArithmeticError, ValueError):
            continue
        with jax.enable_x64(new_val=True):
            args = jnp.asarray([pars[k] for k in par_names])
            got = np.asarray(rhs(t, jnp.asarray(y), args), dtype=float)
        finite = np.isfinite(expected)
        scale = np.abs(expected[finite]).max() if finite.any() else 1.0
        close = np.isclose(got, expected, rtol=_CHECK_RTOL, atol=_CHECK_RTOL * scale)
        if not close[finite].all():
            return np.flatnonzero(finite & ~close).tolist()
    return []


def _compile(
    model: Any,
    solver: AbstractSolver,
    stepsize_controller: AbstractStepSizeController,
    t: float,
    y0: tuple[float, ...],
) -> _Compiled | None:
    """Jitted solve for the model's structure, None if it needs the Python path.

    Whether the generated rhs agrees with the model is checked once per
    structure, at the first `t` and `y0` it is compiled for.
    """
    try:
        key = (fingerprint(model), solver, stepsize_controller)
        hash(key)
    except (NativeLoweringError, TypeError) as e:
        # Not a model, or a solver / controller holding arrays
        _LOGGER.debug("Diffrax uses the Python rhs: %s", e)
        return None
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]

    par_names = model.get_parameter_names()
    try:
        codegen = generate_model_code_jax(model, free_parameters=par_names)
    except _CODEGEN_ERRORS as e:
        _LOGGER.debug("Diffrax uses the Python rhs, codegen failed: %s", e)
        return _store(key, None)
    namespace: dict[str, Any] = {}
    exec(codegen.imports, namespace)  # noqa: S102
    exec(codegen.model, namespace)  # noqa: S102
    rhs = namespace["model"]
    if bad := _disagreement(rhs, model, par_names, t, y0):
        _LOGGER.debug(
            "Diffrax uses the Python rhs, codegen disagrees with the model at variables %s",
            bad,
        )
        return _store(key, None)
    term = ODETerm(rhs)
    return _store(
        key,
        _Compiled(
            solve=jax.jit(
                lambda y0, args, ts: _solve(
                    term,
                    y0,
                    args,
                    ts,
                    solver=solver,
                    stepsize_controller=stepsize_controller,
                )
            ),
            par_names=par_names,
        ),
    )


def _store(key: Hashable, entry: _Compiled | None) -> _Compiled | None:
    _CACHE[key] = entry
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return entry


@dataclass
class Diffrax(AbstractIntegrator):
    """Diffrax integrator for solving ODEs.

    Solves in float64. Models `generate_model_code_jax` can lower are traced
    once per structure and number of time points; others (and a plain callable
    `rhs`) use the model's Python right-hand side.
    """

    compiles_model: ClassVar[bool] = True

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    solver: AbstractSolver = field(default=Kvaerno5())
    stepsize_controller: AbstractStepSizeController = field(
        default=PIDController(rtol=1e-8, atol=1e-8)
    )
    t0: float = 0.0

    def __post_init__(self) -> None:
        """Create copy of initial state.

        This method creates a copy of the initial state `y0` and stores it in the `_y0_orig` attribute.
        This is useful for preserving the original initial state for future reference or reset operations.

        """
        self._y0_orig = self.y0

    def reset(self) -> None:
        """Reset the integrator."""
        self.t0 = 0
        self.y0 = self._y0_orig

    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system over a time course.

        Parameters
        ----------
        t_end
            End time of the integration.
        steps
            Number of integration steps. Defaults to 100 if None.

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
        """Integrate the ODE system over a time course.

        Parameters
        ----------
        time_points
            Time points for the integration.

        Returns
        -------
        tuple[Array, Array]
            Tuple containing the time points and the integrated values.

        """
        if time_points[0] != self.t0:
            time_points = np.insert(time_points, 0, self.t0)

        t = np.atleast_1d(np.asarray(time_points, dtype=float))
        with jax.enable_x64(new_val=True):
            compiled = _compile(
                self.rhs, self.solver, self.stepsize_controller, self.t0, self.y0
            )
            ts = jnp.asarray(t)
            if compiled is None:
                ys = _solve(
                    ODETerm(lambda t, y, _: self.rhs(t, y)),  # type: ignore
                    self.y0,
                    None,
                    ts,
                    solver=self.solver,
                    stepsize_controller=self.stepsize_controller,
                )
                y = np.array(ys, dtype=float).T
            else:
                pars = self.rhs.get_parameter_values()  # type: ignore[attr-defined]
                ys = compiled.solve(
                    jnp.asarray(self.y0),
                    jnp.asarray([pars[k] for k in compiled.par_names]),
                    ts,
                )
                y = np.array(ys, dtype=float)
        y = np.atleast_2d(y)

        self.t0 = float(t[-1])
        self.y0 = tuple(float(i) for i in y[-1])
        return Result(TimeCourse(time=t, values=y))

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
        t_max: float = 1_000_000_000,
        n_time_points: int = 1000,
    ) -> Result[TimeCourse]:
        """Integrate the ODE system to steady state.

        Parameters
        ----------
        tolerance
            Tolerance for determining steady state.
        rel_norm
            Whether to use relative normalization.
        oscillation_detector
            Callable that analyses each trajectory segment and returns an
            :class:`~mxlpy.types.OscillationDetected` exception when
            oscillatory behaviour is found, or ``None`` otherwise.  Pass
            :func:`detect_oscillations` (autocorrelation-based) or
            :func:`detect_oscillations_scipy` (peak-finding) to enable detection.
            Default: :func:`no_oscillation_detection` (disabled).
        t_max
            Maximum time point for the integration (default: 1,000,000,000).
        n_time_points
            Number of evenly-spaced evaluation points per integration segment.
            A higher value improves oscillation detection accuracy at the cost
            of more solver evaluations.  Default: 1,000.

        Returns
        -------
        tuple[float | None, Array | None]
            Tuple containing the final time point and the integrated values at steady state.

        """
        # Like the other integrators, search from the initial state
        self.reset()
        t_start = 0.0
        for t_end in np.geomspace(1000, t_max, 3):
            res = self.integrate_time_course(
                time_points=np.linspace(t_start, t_end, n_time_points, dtype=float)
            )
            match res.value:
                case TimeCourse(t, y):
                    diff = (y[-1] - y[-2]) / y[-1] if rel_norm else y[-1] - y[-2]
                    if np.linalg.norm(diff, ord=2) < tolerance:
                        return Result(
                            TimeCourse(
                                time=np.array([t[-1]], dtype=float),
                                values=np.array([y[-1]], dtype=float),
                            )
                        )

                    # Not converging - check the trajectory from this segment.
                    # Ensure shape is (N, n_vars): transpose if first axis is
                    # smaller than the second (variables stored as rows).
                    if oscillation_detector is not None:
                        values = np.asarray(y, dtype=float)
                        times = np.asarray(t, dtype=float)
                        if values.shape[0] < values.shape[1]:
                            values = values.T
                        var_names = [str(i) for i in range(values.shape[1])]
                        if (
                            osc := oscillation_detector(values, var_names, times=times)
                        ) is not None:
                            return Result(osc)

                case _:
                    return Result(res.value)
            t_start = t_end

        return Result(NoSteadyState())
