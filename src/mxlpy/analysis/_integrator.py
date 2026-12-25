# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The default integrator of `execute`: Native where it applies, Scipy otherwise.

The file's method is a Scipy method. Native runs the same algorithm for Radau
(RADAU5) and LSODA (SciPy's own C code), so those hints run on Native if one of
its backends is installed. Native's CVODE_BDF is a different algorithm than
Scipy's BDF, and the explicit Runge-Kutta methods have no Native counterpart,
so they stay on Scipy.

RADAU5 runs at a relative tolerance of 0.1 rtol^(2/3) (and the absolute one
keeping atol / rtol): at rtol = 1e-8 that is 4.6e-7, much looser than Scipy's
Radau at the same rtol. Native's Radau gets the inverse, so it runs at the
file's tolerances.

Native never fails a solve by itself: a model it can't compile runs on Scipy,
and a solve it fails is repeated by Scipy from the same state.

References
----------
- RADAU5: Hairer & Wanner (1996). Solving ordinary differential equations II: stiff and
  differential-algebraic problems. Springer. https://doi.org/10.1007/978-3-642-05221-7
- LSODA: Petzold (1983). Automatic selection of methods for solving stiff and nonstiff
  systems of ordinary differential equations. SIAM J. Sci. Stat. Comput. 4(1).
  https://doi.org/10.1137/0904010
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Literal

from mxlpy.integrators._native.backends import installed
from mxlpy.integrators.abstract import AbstractIntegrator
from mxlpy.integrators.int_scipy import Scipy
from mxlpy.integrators.utils import no_oscillation_detection

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from mxlpy.analysis._spec import Scenario
    from mxlpy.integrators._events import EventState
    from mxlpy.integrators.abstract import (
        IntegratorProtocol,
        IntegratorType,
        TimeCourse,
    )
    from mxlpy.integrators.int_native import Native
    from mxlpy.integrators.utils import OscillationDetector
    from mxlpy.types import ArrayLike, Result, Rhs

__all__ = [
    "Fallbacks",
    "NativeOrScipy",
    "default_integrator",
    "native_available",
    "radau5_tolerances",
]

_LOGGER = logging.getLogger(__name__)

# Scipy methods Native runs with the same algorithm
_NATIVE_METHODS: dict[str, Literal["Radau", "LSODA"]] = {
    "Radau": "Radau",
    "LSODA": "LSODA",
}
# Native can't compile the model (NativeLoweringError is a ValueError, and
# int_native treats arithmetic errors of the checks alike) or no backend works
_COMPILE_ERRORS = (ArithmeticError, ValueError, ImportError)
# A failed solve, as the executor treats it
_SOLVE_ERRORS = (ArithmeticError, ValueError, RuntimeError)


# RADAU5 rejects rtol <= 10 * UROUND (Native leaves UROUND at its 1e-16 default)
_RADAU5_MIN_RTOL = 1e-15


def radau5_tolerances(rtol: float, atol: float) -> tuple[float, float]:
    """The tolerances that make RADAU5 run at `rtol` and `atol`.

    RADAU5 solves at 0.1 * rtol^(2/3) (keeping atol / rtol); this is its inverse.
    """
    r = (10.0 * rtol) ** 1.5
    return r, r * atol / rtol


def native_available() -> bool:
    """Whether a Native backend is installed."""
    if not installed():
        return False
    try:
        from mxlpy.integrators import int_native  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


@dataclass
class Fallbacks:
    """What one `execute` learned about Native, shared by its integrators.

    Attributes
    ----------
    logged
        Reasons for falling back to Scipy already logged
    uncompilable
        Fingerprints (structure, not values) of models Native failed to compile

    """

    logged: set[str] = field(default_factory=set)
    uncompilable: set[Hashable] = field(default_factory=set)


def default_integrator(s: Scenario, fallbacks: Fallbacks) -> IntegratorType:
    """Integrator of `s` with its method hint and tolerances."""
    method = _NATIVE_METHODS.get(s.method)
    if (
        method == "Radau"
        and radau5_tolerances(s.rtol, s.atol)[0] <= _RADAU5_MIN_RTOL
        and native_available()
    ):
        # Tighter than RADAU5 can run (file rtol below ~1e-11)
        reason = "Radau: tolerances below RADAU5's limit"
        if reason not in fallbacks.logged:
            fallbacks.logged.add(reason)
            _LOGGER.debug("Native %s (rtol=%g), Scipy runs instead", reason, s.rtol)
        method = None
    if method is None or not native_available():
        return partial(Scipy, method=s.method, rtol=s.rtol, atol=s.atol)  # type: ignore[return-value]
    return partial(  # type: ignore[return-value]
        NativeOrScipy, method=method, rtol=s.rtol, atol=s.atol, fallbacks=fallbacks
    )


class NativeOrScipy(AbstractIntegrator):
    """Native, with Scipy taking over where it fails.

    A model Native can't compile runs on Scipy, and so does every model of the
    same structure after it (lowering, compiling and checking it again would
    fail again, or rarely pass for other values only). A solve Native fails (a
    failed result or an error) is repeated by Scipy from the state the solve
    started at (its events included), and Scipy runs the rest of the simulation.

    Parameters
    ----------
    rhs, y0, jacobian
        As for every integrator; Native ignores the Jacobian, Scipy uses it
    method
        Method of both integrators
    rtol, atol
        Tolerances of both integrators (Native's Radau gets the ones that
        make RADAU5 run at them, see `radau5_tolerances`)
    fallbacks
        Shared by the integrators of one `execute`, so each reason is logged
        once and each structure compiled once

    """

    supports_events: ClassVar[bool] = True

    def __init__(
        self,
        rhs: Rhs,
        y0: tuple[float, ...],
        jacobian: Callable | None = None,
        *,
        method: Literal["Radau", "LSODA"],
        rtol: float,
        atol: float,
        fallbacks: Fallbacks,
    ) -> None:
        """Compile the model with Native, or take Scipy if that fails."""
        from mxlpy.integrators._native.lower import events_fingerprint  # noqa: PLC0415
        from mxlpy.integrators.int_native import Native  # noqa: PLC0415

        self._scipy = partial(
            Scipy, rhs, y0, jacobian, method=method, rtol=rtol, atol=atol
        )
        self._fallbacks = fallbacks
        self._native: Native | None = None
        key: Hashable | None = None
        try:
            key = events_fingerprint(rhs)
            if key not in fallbacks.uncompilable:
                r, a = (
                    radau5_tolerances(rtol, atol) if method == "Radau" else (rtol, atol)
                )
                self._native = Native(rhs, y0, method=method, rtol=r, atol=a)
        except _COMPILE_ERRORS as e:
            self._fall_back("can't compile the model", e)
            if key is not None:
                fallbacks.uncompilable.add(key)
        self.integrator: Native | Scipy = (
            self._scipy() if self._native is None else self._native
        )

    @property
    def t0(self) -> float:
        """The clock of the integrator running."""
        return self.integrator.t0

    @property
    def event_state(self) -> EventState:
        """What the model's events carry over, whichever integrator runs."""
        return self.integrator.event_state

    @event_state.setter
    def event_state(self, state: EventState) -> None:
        self.integrator.event_state = state

    def continue_from(self, t0: float, state: EventState) -> None:
        """Start at `t0` instead of 0, with what the events carried over."""
        self.integrator.continue_from(t0, state)

    def _fall_back(self, why: str, error: Exception) -> None:
        reason = f"{why}: {type(error).__name__}"
        if reason not in self._fallbacks.logged:
            self._fallbacks.logged.add(reason)
            _LOGGER.debug(
                "Native %s (%s: %s), Scipy runs instead",
                why,
                type(error).__name__,
                error,
            )

    def _solve(
        self, solve: Callable[[IntegratorProtocol], Result[TimeCourse]]
    ) -> Result[TimeCourse]:
        if (native := self._native) is None:
            return solve(self.integrator)
        t0, y0, events = native.t0, native.y0, native.event_state.copy()
        try:
            res = solve(native)
        except _SOLVE_ERRORS as e:
            failure: Exception = e
        else:
            if not isinstance(res.value, Exception):
                return res
            failure = res.value
        self._fall_back("failed a solve", failure)
        scipy = self._scipy()
        # Scipy starts where Native's failed solve started; reset() still
        # returns to the initial state, like Native's
        scipy.continue_from(native._t0_orig, events)  # noqa: SLF001
        scipy.t0, scipy.y0 = t0, y0
        self._native = None
        self.integrator = scipy
        return solve(scipy)

    def reset(self) -> None:
        """Reset the integrator."""
        self.integrator.reset()

    def integrate(
        self,
        *,
        t_end: float,
        steps: int | None = None,
    ) -> Result[TimeCourse]:
        """Integrate to `t_end`, see `Scipy.integrate`."""
        return self._solve(lambda i: i.integrate(t_end=t_end, steps=steps))

    def integrate_time_course(
        self,
        *,
        time_points: ArrayLike,
    ) -> Result[TimeCourse]:
        """Integrate over `time_points`, see `Scipy.integrate_time_course`."""
        return self._solve(lambda i: i.integrate_time_course(time_points=time_points))

    def integrate_to_steady_state(
        self,
        *,
        tolerance: float,
        rel_norm: bool,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
    ) -> Result[TimeCourse]:
        """Integrate to steady state, see `Scipy.integrate_to_steady_state`."""
        return self._solve(
            lambda i: i.integrate_to_steady_state(
                tolerance=tolerance,
                rel_norm=rel_norm,
                oscillation_detector=oscillation_detector,
            )
        )
