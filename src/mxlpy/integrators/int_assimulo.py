# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Assimulo integrator for solving ODEs.

References
----------
- Assimulo: Andersson, Führer & Åkesson (2015). Assimulo: a unified framework for ODE
  solvers. Math. Comput. Simul. 116. https://doi.org/10.1016/j.matcom.2015.04.007
- CVODE (SUNDIALS): Hindmarsh et al. (2005). SUNDIALS: suite of nonlinear and
  differential/algebraic equation solvers. ACM Trans. Math. Softw. 31(3).
  https://doi.org/10.1145/1089014.1089020
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from mxlpy.integrators.abstract import (
    AbstractIntegrator,
    TimeCourse,
)
from mxlpy.integrators.utils import OscillationDetector, no_oscillation_detection
from mxlpy.parallel import Cancelled, _active_token
from mxlpy.types import NoSteadyState, Result

with contextlib.redirect_stderr(open(os.devnull, "w")):  # noqa: PTH123
    from assimulo.exception import AssimuloRecoverableError  # type: ignore
    from assimulo.problem import Explicit_Problem  # type: ignore
    from assimulo.solvers import CVode  # type: ignore
    from assimulo.solvers.sundials import CVodeError  # type: ignore

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.types import Array, ArrayLike, Rhs


__all__ = [
    "Assimulo",
]


@dataclass
class Assimulo(AbstractIntegrator):
    """Assimulo integrator for solving ODEs.

    Attributes
    ----------
    rhs
        Right-hand side function of the ODE.
    y0
        Initial conditions.
    atol
        Absolute tolerance for the solver.
    rtol
        Relative tolerance for the solver.
    maxnef
        Maximum number of error failures.
    maxncf
        Maximum number of convergence failures per step. 1 fails fast (cheap
        fits); models with kinks may need CVODE's default of 10 (#284).
    verbosity
        Verbosity level of the solver.

    Methods
    -------
        integrate: Integrate the ODE system.

    """

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    atol: float = 1e-8
    rtol: float = 1e-8
    maxnef: int = 4  # max error failures
    maxncf: int = 1  # max convergence failures
    verbosity: Literal[50, 40, 30, 20, 10] = 50

    def __post_init__(self) -> None:
        """Post-initialization method for setting up the CVode integrator with the provided parameters.

        This method initializes the CVode integrator with an explicit problem defined by the
        right-hand side function (`self.rhs`) and the initial conditions (`self.y0`). It also
        sets various integrator options such as absolute tolerance (`self.atol`), relative
        tolerance (`self.rtol`), maximum number of error test failures (`self.maxnef`), maximum
        number of convergence failures (`self.maxncf`), and verbosity level (`self.verbosity`).

        """
        self._cancelled = False
        problem = Explicit_Problem(self._cancellable_rhs, self.y0)
        if self.jacobian is not None:
            problem.jac = self.jacobian

        self.integrator = CVode(problem)
        self.integrator.atol = self.atol
        self.integrator.rtol = self.rtol
        self.integrator.maxnef = self.maxnef
        self.integrator.maxncf = self.maxncf
        self.integrator.verbosity = self.verbosity

    def _cancellable_rhs(self, t: float, y: Array) -> tuple[float, ...]:
        """The rhs, failing once the active `CancelToken` is cancelled.

        Assimulo turns errors of the rhs into a `CVodeError`, printing the
        traceback of all but a recoverable one, so the callers of `simulate`
        raise `Cancelled` themselves.
        """
        if (token := _active_token()) is not None and token.cancelled:
            self._cancelled = True
            raise AssimuloRecoverableError
        return self.rhs(t, y)

    def _raise_if_cancelled(self) -> None:
        """Raise `Cancelled` if the solve failed because of a cancellation."""
        if self._cancelled:
            self._cancelled = False
            raise Cancelled

    def reset(self) -> None:
        """Reset the integrator."""
        self.integrator.reset()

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
            Terminal time point for the integration.
        steps
            Number of steps for the integration.
        time_points
            Time points for the integration.

        Returns
        -------
        np.ndarray
            Array of integrated values.

        """
        if steps is None:
            steps = 0
        try:
            t, y = self.integrator.simulate(t_end, steps)
            return Result(
                TimeCourse(
                    time=np.atleast_1d(np.array(t, dtype=float)),
                    values=np.atleast_2d(np.array(y, dtype=float)),
                )
            )
        except CVodeError as e:
            self._raise_if_cancelled()
            return Result(e)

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
        tuple[ArrayLike | None, ArrayLike | None]
            Tuple containing the time points and the integrated values.

        """
        try:
            t, y = self.integrator.simulate(time_points[-1], 0, time_points)
            return Result(
                TimeCourse(
                    time=np.atleast_1d(np.array(t, dtype=float)),
                    values=np.atleast_2d(np.array(y, dtype=float)),
                )
            )
        except CVodeError as e:
            self._raise_if_cancelled()
            return Result(e)

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
        t_max: float = 1_000_000_000,
        max_detect_samples: int = 1000,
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
        max_detect_samples
            Maximum number of trajectory samples forwarded to the oscillation
            detector.  When a segment's trajectory is longer than this, it is
            uniformly downsampled before analysis to bound memory use and
            computation time.  Default: 1,000.

        Returns
        -------
        tuple[float | None, ArrayLike | None]
            Tuple containing the final time point and the integrated values at steady state.

        """
        self.reset()

        try:
            for t_end in np.geomspace(1000, t_max, 3):
                t: np.ndarray  # (N,)
                y: np.ndarray  # (N, n_vars)
                t, y = self.integrator.simulate(t_end)
                diff = (y[-1] - y[-2]) / y[-1] if rel_norm else y[-1] - y[-2]
                if np.linalg.norm(diff, ord=2) < tolerance:
                    return Result(
                        TimeCourse(
                            time=np.array([t[-1]], dtype=float),
                            values=np.array([y[-1]], dtype=float),
                        )
                    )

                # Not converging - check the full trajectory from this segment
                # for oscillatory behaviour and return early if detected.
                if oscillation_detector is not None:
                    stride = max(1, len(y) // max_detect_samples)
                    var_names = [str(i) for i in range(y.shape[1])]
                    if (
                        osc := oscillation_detector(
                            y[::stride],
                            var_names,
                            times=t[::stride],
                        )
                    ) is not None:
                        return Result(osc)
        except CVodeError as e:
            self._raise_if_cancelled()
            return Result(e)

        return Result(NoSteadyState())
