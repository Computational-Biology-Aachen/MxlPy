# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Scipy integrator for solving ODEs.

References
----------
- LSODA: Petzold (1983). Automatic selection of methods for solving stiff and nonstiff
  systems of ordinary differential equations. SIAM J. Sci. Stat. Comput. 4(1).
  https://doi.org/10.1137/0904010
- RK45: Dormand & Prince (1980). A family of embedded Runge-Kutta formulae. J. Comput.
  Appl. Math. 6(1). https://doi.org/10.1016/0771-050X(80)90013-3
- RK23: Bogacki & Shampine (1989). A 3(2) pair of Runge-Kutta formulas. Appl. Math.
  Lett. 2(4). https://doi.org/10.1016/0893-9659(89)90079-7
- DOP853: Hairer, Nørsett & Wanner (1993). Solving ordinary differential equations I:
  nonstiff problems. Springer. https://doi.org/10.1007/978-3-540-78862-1
- Radau: Hairer & Wanner (1996). Solving ordinary differential equations II: stiff and
  differential-algebraic problems. Springer. https://doi.org/10.1007/978-3-642-05221-7
- BDF: Shampine & Reichelt (1997). The MATLAB ODE suite. SIAM J. Sci. Comput. 18(1).
  https://doi.org/10.1137/S1064827594276424
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np

from mxlpy.integrators._events import (
    EventState,
    Step,
    integrate_with_events,
    model_events,
)
from mxlpy.integrators.abstract import (
    AbstractIntegrator,
    TimeCourse,
)
from mxlpy.integrators.utils import (
    OscillationDetector,
    cancellable,
    no_oscillation_detection,
)
from mxlpy.types import ArrayLike, IntegrationFailure, NoSteadyState, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mxlpy.types import Array, Rhs


__all__ = [
    "Scipy",
]


@dataclass
class Scipy(AbstractIntegrator):
    """Scipy integrator for solving ODEs.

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
    t0
        Initial time point.
    event_state
        What the model's events carry over between integrations, cleared by `reset`.
    _y0_orig
        Original initial conditions.

    """

    supports_events: ClassVar[bool] = True

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    atol: float = 1e-8
    rtol: float = 1e-8
    t0: float = 0.0
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "LSODA"
    _y0_orig: tuple[float, ...] = field(default_factory=tuple)
    _t0_orig: float = 0.0
    event_state: EventState = field(default_factory=EventState)

    def __post_init__(self) -> None:
        """Create copy of initial state."""
        self._y0_orig = self.y0

    def reset(self) -> None:
        """Reset the integrator."""
        self.t0 = self._t0_orig
        self.y0 = self._y0_orig
        self.event_state = EventState()

    def continue_from(self, t0: float, state: EventState) -> None:
        """Start at `t0` instead of 0, with what the events carried over."""
        self.t0 = self._t0_orig = float(t0)
        self.event_state = state

    def _steps(self, t0: float, t1: float, y0: Array) -> Iterator[Step]:
        """The solver's accepted steps from `t0` to `t1`; raises `IntegrationFailure`."""
        import scipy.integrate as spi  # noqa: PLC0415

        solver = getattr(spi, self.method)(
            cancellable(self.rhs),
            t0,
            np.array(y0, dtype=float),
            t1,
            rtol=self.rtol,
            atol=self.atol,
            # as `solve_ivp`: the explicit methods warn that they ignore it
            jac=self.jacobian,
        )
        while solver.status == "running":
            solver.step()
            if solver.status == "failed":
                raise IntegrationFailure
            yield Step(
                float(solver.t_old),
                float(solver.t),
                np.array(solver.y, dtype=float),
                solver.dense_output(),
            )

    def _integrate_with_events(self, time_points: Array) -> Result[TimeCourse]:
        """`integrate_time_course` of a model with events (`_events`)."""
        try:
            y, rows, _ = integrate_with_events(
                self.rhs,
                self.event_state,
                self._steps,
                rtol=self.rtol,
                t0=self.t0,
                t1=float(time_points[-1]),
                x=np.array(self.y0, dtype=float),
                grid=time_points,
            )
        except IntegrationFailure as e:
            return Result(e)
        self.t0 = float(time_points[-1])
        self.y0 = tuple(float(v) for v in y)
        return Result(
            TimeCourse(time=rows.time, values=rows.values, parameters=rows.parameters)
        )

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
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        time_points = np.asarray(time_points, dtype=float)

        if model_events(self.rhs):
            if time_points[0] != self.t0:
                time_points = np.concatenate([[self.t0], time_points])
            return self._integrate_with_events(time_points)

        if time_points[0] != self.t0:
            time_points = np.insert(time_points, 0, self.t0)

        import scipy.integrate as spi  # noqa: PLC0415

        res = spi.solve_ivp(
            fun=cancellable(self.rhs),
            y0=self.y0,
            t_span=(time_points[0], time_points[-1]),
            t_eval=time_points,
            jac=self.jacobian,
            atol=self.atol,
            rtol=self.rtol,
            method=self.method,
        )

        if res.success:
            t = np.atleast_1d(np.array(res.t, dtype=float))
            y = np.atleast_2d(np.array(res.y, dtype=float).T)

            self.t0 = t[-1]
            self.y0 = y[-1]
            return Result(TimeCourse(time=t, values=y))
        return Result(IntegrationFailure())

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
        step_size: int = 100,
        max_steps: int = 1000,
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
        step_size
            Step size for the integration (default: 100).
        max_steps
            Maximum number of steps for the integration (default: 1,000).

        Returns
        -------
        Result[TimeCourse]
            Integration result containing the steady-state time and values.

        """
        if events := model_events(self.rhs):
            if self.event_state.pending or any(ev.is_delayed for ev in events.values()):
                # A re-firing delayed event would never drain the queue.
                msg = "simulate_to_steady_state does not support delayed events"
                raise NotImplementedError(msg)
            # The search restarts at t0 from the initial state, so the initial-
            # time events fire again there.
            state = self.event_state.search()
            self.reset()
            self.event_state = state
            return self._integrate_to_steady_state_with_events(
                tolerance=tolerance,
                rel_norm=rel_norm,
                oscillation_detector=oscillation_detector,
                step_size=step_size,
                max_steps=max_steps,
            )
        self.reset()

        y1 = np.array(self.y0, dtype=float)
        t0 = self.t0

        for _ in range(max_steps):
            t_end = t0 + step_size
            import scipy.integrate as spi  # noqa: PLC0415

            res = spi.solve_ivp(
                fun=cancellable(self.rhs),
                y0=y1,
                t_span=(t0, t_end),
                method=self.method,
                atol=self.atol,
                rtol=self.rtol,
                jac=self.jacobian,
            )
            if not res.success:
                return Result(IntegrationFailure())

            y2 = res.y[:, -1]
            diff = (y2 - y1) / y1 if rel_norm else y2 - y1

            if np.linalg.norm(diff, ord=2) < tolerance:
                return Result(
                    TimeCourse(
                        time=np.array([t_end], dtype=float),
                        values=np.array([y2], dtype=float),
                    )
                )

            if oscillation_detector is not None:
                hist = res.y.T
                var_names = [str(i) for i in range(hist.shape[1])]
                if (
                    osc := oscillation_detector(hist, var_names, times=res.t)
                ) is not None:
                    return Result(osc)

            y1 = y2
            t0 = t_end

        return Result(NoSteadyState())

    def _integrate_to_steady_state_with_events(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None,
        step_size: int,
        max_steps: int,
    ) -> Result[TimeCourse]:
        """The steady-state search of a model with events, in the same increments.

        An increment in which an event executed is never the steady state, so
        periodic events don't converge.
        """
        y1 = np.array(self.y0, dtype=float)
        t0 = float(self.t0)
        for _ in range(max_steps):
            t_end = t0 + step_size
            try:
                y2, rows, executed = integrate_with_events(
                    self.rhs,
                    self.event_state,
                    self._steps,
                    rtol=self.rtol,
                    t0=t0,
                    t1=t_end,
                    x=y1,
                    grid=None,
                )
            except IntegrationFailure as e:
                return Result(e)
            diff = (y2 - y1) / y1 if rel_norm else y2 - y1
            if not executed and np.linalg.norm(diff, ord=2) < tolerance:
                # the events carry on from here
                self.t0, self.y0 = t_end, tuple(float(v) for v in y2)
                overrides = self.event_state.overrides
                return Result(
                    TimeCourse(
                        time=np.array([t_end], dtype=float),
                        values=np.array([y2], dtype=float),
                        parameters=[(0, dict(overrides))] if overrides else [],
                    )
                )
            if oscillation_detector is not None:
                var_names = [str(i) for i in range(rows.values.shape[1])]
                if (
                    osc := oscillation_detector(rows.values, var_names, times=rows.time)
                ) is not None:
                    return Result(osc)
            y1, t0 = y2, t_end
        return Result(NoSteadyState())
