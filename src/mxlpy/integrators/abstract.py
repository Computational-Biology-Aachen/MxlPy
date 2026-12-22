# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Integrator Interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar, Protocol

import numpy as np

from mxlpy.integrators.utils import OscillationDetector, no_oscillation_detection
from mxlpy.types import Array, ArrayLike, Result, Rhs

__all__ = [
    "AbstractIntegrator",
    "IntegratorProtocol",
    "IntegratorType",
    "MockIntegrator",
    "TimeCourse",
    "TimePoint",
]


@dataclass(slots=True)
class TimeCourse:
    """FIXME: Something I will fill out."""

    time: Array
    values: ArrayLike
    # The parameters the model's events assigned: from which row on which hold
    parameters: list[tuple[int, dict[str, float]]] = field(default_factory=list)


@dataclass(slots=True)
class TimePoint:
    """FIXME: Something I will fill out."""

    time: float
    values: Array


class AbstractIntegrator(ABC):
    """Protocol for numerical integrators."""

    # Whether the integrator compiles the model's rhs itself, so it can't
    # integrate other callables, e.g. the augmented forward-sensitivity system
    compiles_model: ClassVar[bool] = False
    # Whether the integrator runs the events of a model given as its rhs. It then
    # keeps what they carry over between integrations in `event_state`, and
    # `continue_from(t0, state)` starts it with those of another integrator
    supports_events: ClassVar[bool] = False

    @abstractmethod
    def __init__(
        self,
        rhs: Rhs,
        y0: tuple[float, ...],
        jacobian: Callable | None = None,
    ) -> None:
        """Initialise the integrator."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset the integrator."""
        ...

    @abstractmethod
    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate the system.

        Parameters
        ----------
        t_end
            End time of the integration.
        steps
            Number of integration steps. If None, the integrator chooses.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        ...

    @abstractmethod
    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike,
    ) -> Result[TimeCourse]:
        """Integrate the system over a time course.

        Parameters
        ----------
        time_points
            Array of time points at which to evaluate the solution.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        ...

    @abstractmethod
    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
    ) -> Result[TimeCourse]:
        """Integrate the system to steady state.

        Parameters
        ----------
        tolerance
            Convergence tolerance for steady-state detection.
        rel_norm
            Whether to use relative normalization for the convergence check.
        oscillation_detector
            Callable that analyses a trajectory segment and returns an
            :class:`~mxlpy.types.OscillationDetected` exception when
            oscillatory behaviour is found, or ``None`` otherwise.  Pass
            :func:`detect_oscillations` (autocorrelation-based) or
            :func:`detect_oscillations_scipy` (peak-finding) to enable detection.
            Default: :func:`no_oscillation_detection` (disabled).

        Returns
        -------
        Result[TimeCourse]
            Integration result containing the steady-state time and values.

        """
        ...


class IntegratorProtocol(Protocol):
    """Protocol for numerical integrators."""

    def __init__(
        self,
        rhs: Rhs,
        y0: tuple[float, ...],
        jacobian: Callable | None = None,
    ) -> None:
        """Initialise the integrator."""
        ...

    def reset(self) -> None:
        """Reset the integrator."""
        ...

    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate the system.

        Parameters
        ----------
        t_end
            End time of the integration.
        steps
            Number of integration steps. If None, the integrator chooses.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        ...

    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike,
    ) -> Result[TimeCourse]:
        """Integrate the system over a time course.

        Parameters
        ----------
        time_points
            Array of time points at which to evaluate the solution.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        ...

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
    ) -> Result[TimeCourse]:
        """Integrate the system to steady state.

        Parameters
        ----------
        tolerance
            Convergence tolerance for steady-state detection.
        rel_norm
            Whether to use relative normalization for the convergence check.
        oscillation_detector
            Callable that analyses a trajectory segment and returns an
            :class:`~mxlpy.types.OscillationDetected` exception when
            oscillatory behaviour is found, or ``None`` otherwise.  Pass
            :func:`detect_oscillations` (autocorrelation-based) or
            :func:`detect_oscillations_scipy` (peak-finding) to enable detection.
            Default: :func:`no_oscillation_detection` (disabled).

        Returns
        -------
        Result[TimeCourse]
            Integration result containing the steady-state time and values.

        """
        ...


type IntegratorType = Callable[
    [
        Rhs,  # model
        tuple[float, ...],  # y0
        Callable | None,  # jacobian
    ],
    IntegratorProtocol,
]


class MockIntegrator(AbstractIntegrator):
    """FIXME: Something I will fill out."""

    def __init__(
        self,
        rhs: Callable,  # noqa: ARG002
        y0: tuple[float, ...],
        jacobian: Callable | None = None,  # noqa: ARG002
    ) -> None:
        """FIXME: Something I will fill out."""
        self.y0 = y0

    def reset(self) -> None:
        """FIXME: Something I will fill out."""
        return

    def integrate(
        self,
        *,
        t_end: float,  # noqa: ARG002
        steps: int | None = None,  # noqa: ARG002
    ) -> Result[TimeCourse]:
        """Integrate the system.

        Parameters
        ----------
        t_end
            End time of the integration.
        steps
            Number of integration steps. If None, the integrator chooses.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        return Result(
            TimeCourse(
                time=np.array([0.0]),
                values=np.ones((1, len(self.y0))),
            )
        )

    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike | None = None,  # noqa: ARG002
    ) -> Result[TimeCourse]:
        """Integrate the system over a time course.

        Parameters
        ----------
        time_points
            Array of time points at which to evaluate the solution.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing time points and values.

        """
        return Result(
            TimeCourse(
                time=np.array([0.0]),
                values=np.ones((1, len(self.y0))),
            )
        )

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,  # noqa: ARG002
        rel_norm: bool,  # noqa: ARG002
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,  # noqa: ARG002
    ) -> Result[TimeCourse]:
        """Integrate the system to steady state.

        Parameters
        ----------
        tolerance
            Convergence tolerance for steady-state detection.
        rel_norm
            Whether to use relative normalization for the convergence check.
        oscillation_detector
            Ignored by the mock integrator.

        Returns
        -------
        Result[TimeCourse]
            Integration result containing the steady-state time and values.

        """
        return Result(
            TimeCourse(
                time=np.array([0.0], dtype=float),
                values=np.ones((1, len(self.y0))),
            )
        )
