# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The default integrator: `Native` where it can compile the model, else a fallback.

Native runs `CVODE_BDF`, the algorithm of the Sundials and Assimulo integrators, at
their tolerances. There is no check up front: Auto constructs Native and takes the
fallback (`mxlpy.integrators.FallbackIntegrator`, Scipy for models with events) if
that raises. Only compile errors fall back, a failed solve is reported as it is.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

from mxlpy.integrators._events import model_events
from mxlpy.integrators.abstract import AbstractIntegrator
from mxlpy.integrators.int_scipy import Scipy
from mxlpy.integrators.utils import no_oscillation_detection

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from mxlpy.integrators._events import EventState
    from mxlpy.integrators.abstract import IntegratorType, TimeCourse
    from mxlpy.integrators.utils import OscillationDetector
    from mxlpy.types import ArrayLike, Result, Rhs

__all__ = ["Auto", "resolve_integrator"]

_LOGGER = logging.getLogger(__name__)

_METHOD = "CVODE_BDF"
_TOLERANCES = ("atol", "rtol")

# Model structures (not values) Native failed to compile, so that fits and scans
# don't lower them again for every simulation
_UNCOMPILABLE: OrderedDict[Hashable, None] = OrderedDict()
_UNCOMPILABLE_SIZE = 128


def _native(rhs: Any, y0: tuple[float, ...], **kwargs: Any) -> Any | None:
    """A Native integrator of `rhs`, None if it can't be had."""
    # Plain callables, e.g. augmented sensitivity systems
    if not hasattr(rhs, "get_parameter_values"):
        return None
    key: Hashable | None = None
    try:
        from mxlpy.integrators._native.lower import (  # noqa: PLC0415
            events_fingerprint,
        )
        from mxlpy.integrators.int_native import Native  # noqa: PLC0415

        key = events_fingerprint(rhs)
        if key in _UNCOMPILABLE:
            return None
        return Native(rhs, y0, method=_METHOD, **kwargs)
    except Exception as e:  # noqa: BLE001  whatever is wrong, the fallback reports it
        _LOGGER.debug("Auto doesn't use Native: %s: %s", type(e).__name__, e)
        # A missing or broken backend isn't the model's fault
        if key is not None and not isinstance(e, ImportError):
            _UNCOMPILABLE[key] = None
            while len(_UNCOMPILABLE) > _UNCOMPILABLE_SIZE:
                _UNCOMPILABLE.popitem(last=False)
        return None


def _fallback_type(rhs: Any) -> type:
    from mxlpy.integrators import FallbackIntegrator  # noqa: PLC0415

    # Sundials and Assimulo can't run events
    return Scipy if model_events(rhs) else FallbackIntegrator


@dataclass
class Auto(AbstractIntegrator):
    """`Native` if it can compile the model, else the fallback integrator.

    Attributes
    ----------
    rhs
        The model, or any right-hand side function (which Native can't compile).
    y0
        Initial conditions.
    jacobian
        Jacobian for the fallback, Native ignores it.
    atol
        Absolute tolerance of either integrator.
    rtol
        Relative tolerance of either integrator.
    integrator
        The integrator doing the work.

    """

    # On the instance: whether the integrator doing the work supports them
    supports_events: ClassVar[bool] = True

    rhs: Rhs
    y0: tuple[float, ...]
    jacobian: Callable | None = None
    atol: float = 1e-8
    rtol: float = 1e-8

    def __post_init__(self) -> None:
        """Compile with Native, or take the fallback."""
        native = _native(self.rhs, self.y0, atol=self.atol, rtol=self.rtol)
        self._use(
            native
            if native is not None
            else _fallback_type(self.rhs)(
                self.rhs, self.y0, self.jacobian, atol=self.atol, rtol=self.rtol
            )
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Pass changed tolerances on to the integrator doing the work."""
        super().__setattr__(name, value)
        if name in _TOLERANCES and (inner := self.__dict__.get("integrator")):
            setattr(inner, name, value)

    def _use(self, integrator: Any) -> None:
        self.integrator: Any = integrator
        object.__setattr__(self, "supports_events", integrator.supports_events)

    # The fallbacks have none of these three without events, so `getattr` with a
    # default sees them as missing
    @property
    def t0(self) -> float:
        """The clock of the integrator."""
        return self.integrator.t0

    @property
    def event_state(self) -> EventState:
        """What the model's events carry over."""
        return self.integrator.event_state

    @property
    def args_fn(self) -> Callable:
        """Compiled computation of simulation outputs (Native only)."""
        return self.integrator.args_fn

    def continue_from(self, t0: float, state: EventState) -> None:
        """Start at `t0` instead of 0, with what the events carried over."""
        self.integrator.continue_from(t0, state)

    def reset(self) -> None:
        """Reset the integrator."""
        self.integrator.reset()

    def _solve(self, solve: Callable[[Any], Result[TimeCourse]]) -> Result[TimeCourse]:
        # A model changed after construction may not compile anymore
        try:
            return solve(self.integrator)
        except ValueError as e:
            if not _is_lowering_error(e):
                raise
            _LOGGER.debug("Auto stops using Native: %s", e)
        native = self.integrator
        # Scipy, as it can start at any time and state
        scipy = Scipy(
            self.rhs,
            self.y0,
            self.jacobian,
            atol=self.atol,
            rtol=self.rtol,
        )
        scipy.continue_from(native._t0_orig, native.event_state.copy())  # noqa: SLF001
        scipy.t0, scipy.y0 = native.t0, native.y0
        self._use(scipy)
        return solve(scipy)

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


def _is_lowering_error(error: Exception) -> bool:
    try:
        from mxlpy.integrators._native.lower import (  # noqa: PLC0415
            NativeLoweringError,
        )
    except ImportError:
        return False
    return isinstance(error, NativeLoweringError)


def resolve_integrator(integrator: IntegratorType, *models: Any) -> IntegratorType:
    """The integrator `Auto` stands for on these models, other integrators as they are.

    For code that treats integrators differently by class, e.g. compiled
    derivatives. `Native` only if it compiles every model.
    """
    base, kwargs = integrator, {}
    if isinstance(integrator, partial):
        base, kwargs = integrator.func, integrator.keywords
    if base is not Auto:
        return integrator
    tolerances = {k: v for k, v in kwargs.items() if k in _TOLERANCES}
    natives = [
        _native(
            m,
            tuple(m.get_initial_conditions()[k] for k in m.get_variable_names()),
            **tolerances,
        )
        for m in models
    ]
    if all(n is not None for n in natives):
        from mxlpy.integrators.int_native import Native  # noqa: PLC0415

        return cast("IntegratorType", partial(Native, method=_METHOD, **tolerances))
    events = next((m for m in models if model_events(m)), models[0])
    return cast("IntegratorType", partial(_fallback_type(events), **tolerances))
