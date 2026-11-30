# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Diffrax integrator for solving ODEs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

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

from mxlpy.integrators.abstract import (
    AbstractIntegrator,
    TimeCourse,
)
from mxlpy.integrators.utils import OscillationDetector, no_oscillation_detection
from mxlpy.types import ArrayLike, NoSteadyState, Result

__all__ = ["Diffrax"]

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.types import Rhs


@dataclass
class Diffrax(AbstractIntegrator):
    """Diffrax integrator for solving ODEs."""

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

        res = diffeqsolve(
            ODETerm(lambda t, y, _: self.rhs(t, y)),  # type: ignore
            solver=self.solver,
            t0=time_points[0],
            t1=time_points[-1],
            dt0=None,
            y0=self.y0,
            max_steps=None,
            saveat=SaveAt(ts=time_points),  # type: ignore
            stepsize_controller=self.stepsize_controller,
        )

        # res.ts holds the requested time points, but in JAX's float32
        t = np.atleast_1d(np.asarray(time_points, dtype=float))
        y = np.atleast_2d(np.array(res.ys, dtype=float).T)

        # Keep the pytree structure of the rhs output (a tuple) so the next
        # protocol segment can continue from here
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
