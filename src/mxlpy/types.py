# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Types Module.

This module provides type definitions and utility types for use throughout the project.
It includes type aliases for arrays, numbers, and callable functions, as well as re-exports
of common types from standard libraries.

Classes:
    DerivedFn: Callable type for derived functions.
    Array: Type alias for numpy arrays of float64.
    Number: Type alias for float, list of floats, or numpy arrays.
    Param: Type alias for parameter specifications.
    RetType: Type alias for return types.
    Axes: Type alias for numpy arrays of matplotlib axes.
    ArrayLike: Type alias for numpy arrays or lists of floats.
"""

from __future__ import annotations

import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    ParamSpec,
    TypeVar,
    cast,
)

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from wadler_lindig import pformat

__all__ = [
    "Annotation",
    "AnyModel",
    "Array",
    "ArrayLike",
    "DerivativeMethod",
    "Derived",
    "DiffEq",
    "DynamicModel",
    "Event",
    "FitFailure",
    "InitialAssignment",
    "IntegrationFailure",
    "Mechanism",
    "MechanismLike",
    "NoSteadyState",
    "Option",
    "OscillationDetected",
    "Param",
    "Parameter",
    "RateFn",
    "Reaction",
    "Readout",
    "Result",
    "RetType",
    "Rhs",
    "SerializationError",
    "Slider",
    "StructureToken",
    "Term",
    "Variable",
]

type RateFn = Callable[..., float]
# Any model builder, and the ones with a time course (no steady-state-only builder)
type AnyModel = KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder
type DynamicModel = KineticModelBuilder | OdeModelBuilder
# How a term combines with the quantity it targets, see `Mechanism`
type MechanismLike = Literal["additive", "relative"] | Callable[[Any, Any], Any]
# How runners compute derivatives of their results, see `mxlpy.runners` and
# `mxlpy.adjoint_sensitivities`: `adjoint` is the discrete adjoint where
# possible (`Native`), else the continuous one
type DerivativeMethod = Literal[
    "auto",
    "forward",
    "adjoint",
    "discrete_adjoint",
    "continuous_adjoint",
    "finite_difference",
]
type Array = NDArray[np.floating[Any]]
type ArrayLike = NDArray[np.floating[Any]] | pd.Index | list[float]
type Rhs = Callable[
    [
        float,  # t
        Iterable[float],  # y
    ],
    tuple[float, ...],
]

Param = ParamSpec("Param")
RetType = TypeVar("RetType")


if TYPE_CHECKING:
    import sympy

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy._steady_state_builder import SteadyStateModelBuilder


class StructureToken:
    """Identity of a model builder's structure.

    Builders replace their token on every structural change (adding, removing
    or redefining components), but not when only parameter or variable values
    change. Code generated from the structure alone, like compiled
    derivatives, is cached per token.

    Tokens are never mutated, only replaced, so copies of a model can share
    one: copying keeps it, and unpickling (e.g. in the workers of a parallel
    scan) resolves to the same token within a process. A copy changing its
    structure gets a new token.
    """

    __slots__ = ("__weakref__", "key")

    def __init__(self, key: str | None = None) -> None:
        self.key = uuid.uuid4().hex if key is None else key
        _STRUCTURE_TOKENS[self.key] = self

    def __reduce__(self) -> tuple[Callable[[str], StructureToken], tuple[str]]:
        """Unpickle to this process's token with the same key."""
        return _structure_token, (self.key,)

    def __copy__(self) -> StructureToken:
        """Share the token, it's immutable."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> StructureToken:
        """Share the token, it's immutable."""
        return self


_STRUCTURE_TOKENS: weakref.WeakValueDictionary[str, StructureToken] = (
    weakref.WeakValueDictionary()
)


def _structure_token(key: str) -> StructureToken:
    """The token with `key` in this process, created if there is none yet."""
    if (token := _STRUCTURE_TOKENS.get(key)) is None:
        token = StructureToken(key)
    return token


class IntegrationFailure(Exception):
    """Custom exception."""

    message: str = "Simulation failed because of integration problems."

    def __init__(self) -> None:
        """Initialise."""
        super().__init__(self.message)


class NoSteadyState(Exception):
    """Custom exception."""

    message: str = "Could not find a steady-state."

    def __init__(self) -> None:
        """Initialise."""
        super().__init__(self.message)


class OscillationDetected(Exception):
    """Raised when oscillatory behaviour is detected during steady-state search.

    Attributes
    ----------
    oscillating_species
        Names of the variables exhibiting oscillatory behaviour.
    period
        Estimated oscillation period in simulation time units, or ``None``
        if it could not be determined.

    """

    message: str = (
        "Oscillatory behaviour detected; the simulation does not converge to a "
        "steady state (an unstable one may exist)."
    )
    oscillating_species: list[str]
    period: float | None

    def __init__(
        self,
        oscillating_species: list[str],
        period: float | None = None,
    ) -> None:
        """Initialise.

        Parameters
        ----------
        oscillating_species
            Names (or index strings) of the variables identified as oscillating.
        period
            Estimated oscillation period, or ``None`` if undetermined.

        """
        super().__init__(self.message)
        self.oscillating_species = oscillating_species
        self.period = period


class FitFailure(Exception):
    """Custom exception."""

    message: str = "Could not find a good fit."
    extra_info: list[str]

    def __init__(self, extra_info: list[str] | None) -> None:
        """Initialise."""
        super().__init__(self.message)
        self.extra_info = [] if extra_info is None else extra_info


class SerializationError(Exception):
    """Raised when a model cannot be serialised to the native JSON format."""

    message: str = "Failed to serialize model."

    def __init__(self, detail: str | None = None) -> None:
        """Initialise.

        Parameters
        ----------
        detail
            Optional context, e.g. the name of the offending model element.

        """
        super().__init__(self.message if detail is None else f"{self.message} {detail}")
        self.detail = detail


@dataclass(slots=True)
class Option[T]:
    """Generic Option type."""

    value: T | None

    def unwrap_or_err(self) -> T:
        """Obtain value if Ok, else raise exception."""
        if (value := self.value) is None:
            msg = "Option contains None - use .default(fn) to provide a fallback value instead of .unwrap_or_err()"
            raise ValueError(msg)
        return value

    def default(self, fn: Callable[[], T]) -> T:
        """Obtain value if Ok, else create default one.

        Parameters
        ----------
        fn
            Factory function called to produce a default value when the option
            is None.

        Returns
        -------
        T
            The contained value if present, otherwise the result of calling *fn*.

        """
        if (value := self.value) is None:
            return fn()
        return value


@dataclass(slots=True)
class Result[T]:
    """Generic Result type."""

    value: T | Exception

    def unwrap_or_err(self) -> T:
        """Obtain value if Ok, else raise exception."""
        if isinstance(value := self.value, Exception):
            raise value
        return value

    def default(self, fn: Callable[[], T]) -> T:
        """Obtain value if Ok, else create default one.

        Parameters
        ----------
        fn
            Factory function called to produce a default value when the result
            contains an exception.

        Returns
        -------
        T
            The contained value if Ok, otherwise the result of calling *fn*.

        """
        if isinstance(value := self.value, Exception):
            return fn()
        return value


@dataclass
class Annotation:
    """MIRIAM annotation linking a model component to an ontology identifier.

    Attributes
    ----------
    uri
        Resource identifier, typically an ``identifiers.org`` URL
        (e.g. ``"https://identifiers.org/uniprot:P00533"``).
    predicate
        MIRIAM qualifier relating the component to the resource. Biological
        qualifiers (``bqbiol``) apply to components, model qualifiers
        (``bqmodel``) apply to the model itself.

    """

    uri: str
    predicate: str = "is"

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class Slider:
    """Interactive-slider configuration for mxlweb.

    Bounds are strings so the authored precision is preserved verbatim
    (mxl-schemas ``slider``).
    """

    min: str
    max: str
    step: str
    desc: str | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class Variable:
    """Container for variable meta information."""

    initial_value: float | InitialAssignment
    unit: sympy.Expr | None = None
    source: str | None = None
    annotations: list[Annotation] = field(default_factory=list)
    display_name: str | None = None
    tex_name: str | None = None
    slider: Slider | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class Parameter:
    """Container for parameter meta information."""

    value: float | InitialAssignment
    unit: sympy.Expr | None = None
    source: str | None = None
    annotations: list[Annotation] = field(default_factory=list)
    display_name: str | None = None
    tex_name: str | None = None
    slider: Slider | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass(kw_only=True, slots=True)
class Derived:
    """Container for a derived value."""

    fn: RateFn
    args: list[str]
    unit: sympy.Expr | None = None
    annotations: list[Annotation] = field(default_factory=list)
    display_name: str | None = None
    tex_name: str | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def calculate(self, args: dict[str, Any]) -> float:
        """Calculate the derived value.

        Parameters
        ----------
        args
            Dictionary of args variables.

        Returns
        -------
            The calculated derived value.

        """
        return cast(float, self.fn(*(args[arg] for arg in self.args)))

    def calculate_inpl(self, name: str, args: dict[str, Any]) -> None:
        """Calculate the derived value in place.

        Parameters
        ----------
        name
            Name of the derived variable.
        args
            Dictionary of args variables.

        """
        args[name] = cast(float, self.fn(*(args[arg] for arg in self.args)))


def _calculate_ieee(element: Any, name: str, args: dict[str, Any]) -> None:
    """`element.calculate_inpl`, dividing by zero as numpy and mxlweb do (inf / nan).

    For the one evaluation at the initial state that builds a model's cache: a
    value that is singular there (e.g. a conductance of zero flux) mustn't make
    the whole model unusable.
    """
    try:
        element.calculate_inpl(name, args)
    except ZeroDivisionError:
        ieee = {
            k: np.float64(v) if type(v) in (float, int) else v for k, v in args.items()
        }
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            element.calculate_inpl(name, ieee)
        for k, v in ieee.items():
            if k not in args:
                args[k] = float(v) if isinstance(v, np.floating) else v


@dataclass(kw_only=True, slots=True)
class InitialAssignment:
    """Container for a derived value."""

    fn: RateFn
    args: list[str]
    unit: sympy.Expr | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def calculate(self, args: dict[str, Any]) -> float:
        """Calculate the derived value.

        Parameters
        ----------
        args
            Dictionary of args variables.

        Returns
        -------
            The calculated derived value.

        """
        return cast(float, self.fn(*(args[arg] for arg in self.args)))

    def calculate_inpl(self, name: str, args: dict[str, Any]) -> None:
        """Calculate the derived value in place.

        Parameters
        ----------
        name
            Name of the derived variable.
        args
            Dictionary of args variables.

        """
        args[name] = cast(float, self.fn(*(args[arg] for arg in self.args)))


@dataclass(kw_only=True, slots=True)
class Readout:
    """Container for a readout."""

    fn: RateFn
    args: list[str]
    unit: sympy.Expr | None = None
    display_name: str | None = None
    tex_name: str | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def calculate(self, args: dict[str, Any]) -> float:
        """Calculate the derived value.

        Parameters
        ----------
        args
            Dictionary of args variables.

        Returns
        -------
            The calculated derived value.

        """
        return cast(float, self.fn(*(args[arg] for arg in self.args)))

    def calculate_inpl(self, name: str, args: dict[str, Any]) -> None:
        """Calculate the reaction in place.

        Parameters
        ----------
        name
            Name of the derived variable.
        args
            Dictionary of args variables.

        """
        args[name] = cast(float, self.fn(*(args[arg] for arg in self.args)))


@dataclass(kw_only=True, slots=True)
class Reaction:
    """Container for a reaction."""

    fn: RateFn
    stoichiometry: Mapping[str, float | Derived]
    args: list[str]
    unit: sympy.Expr | None = None
    annotations: list[Annotation] = field(default_factory=list)
    display_name: str | None = None
    tex_name: str | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def get_modifiers(self, model: KineticModelBuilder) -> list[str]:
        """Get the modifiers of the reaction.

        Parameters
        ----------
        model
            Model instance used to determine which args are variables.

        Returns
        -------
        list[str]
            Variable names that appear in args but not in the stoichiometry.

        """
        include = set(model.get_variable_names())
        exclude = set(self.stoichiometry)

        return [k for k in self.args if k in include and k not in exclude]

    def calculate(self, args: dict[str, Any]) -> float:
        """Calculate the derived value.

        Parameters
        ----------
        args
            Dictionary of args variables.

        Returns
        -------
            The calculated derived value.

        """
        return cast(float, self.fn(*(args[arg] for arg in self.args)))

    def calculate_inpl(self, name: str, args: dict[str, Any]) -> None:
        """Calculate the reaction in place.

        Parameters
        ----------
        name
            Name of the derived variable.
        args
            Dictionary of args variables.

        """
        args[name] = cast(float, self.fn(*(args[arg] for arg in self.args)))


@dataclass(kw_only=True, slots=True)
class DiffEq:
    """Container for a differential equation."""

    initial_value: float | InitialAssignment
    fn: RateFn
    args: list[str]
    unit: sympy.Expr | None = None
    source: str | None = None
    annotations: list[Annotation] = field(default_factory=list)
    display_name: str | None = None
    tex_name: str | None = None
    slider: Slider | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def calculate(self, args: dict[str, Any]) -> float:
        """Calculate the derived value.

        Parameters
        ----------
        args
            Dictionary of args variables.

        Returns
        -------
            The calculated derived value.

        """
        return cast(float, self.fn(*(args[arg] for arg in self.args)))

    def calculate_inpl(self, name: str, args: dict[str, Any]) -> None:
        """Calculate the reaction in place.

        Parameters
        ----------
        name
            Name of the derived variable.
        args
            Dictionary of args variables.

        """
        args[name] = cast(float, self.fn(*(args[arg] for arg in self.args)))


def _additive(base: float, term: float) -> float:
    return base + term


def _relative(base: float, term: float) -> float:
    return base * (1 + term)


@dataclass(kw_only=True, slots=True)
class Mechanism:
    """How a term combines with the quantity it targets.

    `fn(base, term)` is the combined value. The presets `"additive"`
    (`base + term`) and `"relative"` (`base * (1 + term)`) have exact
    contributions, so a zero term leaves the target bit-identical.
    """

    fn: Callable[[Any, Any], Any]
    name: Literal["additive", "relative"] | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    @classmethod
    def of(cls, mechanism: MechanismLike | Mechanism) -> Mechanism:
        """Normalise a preset name or a `(base, term) -> value` callable."""
        if isinstance(mechanism, Mechanism):
            return mechanism
        if mechanism == "additive":
            return cls(fn=_additive, name="additive")
        if mechanism == "relative":
            return cls(fn=_relative, name="relative")
        if callable(mechanism):
            return cls(fn=mechanism)
        msg = (
            f"Unknown mechanism {mechanism!r}: use 'additive', 'relative' or a "
            "callable (base, term) -> value"
        )
        raise ValueError(msg)

    @property
    def needs_base(self) -> bool:
        """Whether the contribution depends on the targeted value."""
        return self.name != "additive"

    def contribution(self, base: Any, term: Any) -> Any:
        """Change `fn(base, term) - base` the term makes to `base`."""
        if self.name == "additive":
            return term
        if self.name == "relative":
            return base * term
        return self.fn(base, term) - base


@dataclass(kw_only=True, slots=True)
class Term:
    """A quantity rewriting a variable's derivative or a reaction's rate.

    `fn(*args)` is the term value, combined with the target through
    `mechanism`. A term never enters the stoichiometric matrix.
    """

    fn: RateFn
    args: list[str]
    target: str
    mechanism: Mechanism
    unit: sympy.Expr | None = None
    display_name: str | None = None
    tex_name: str | None = None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def calculate(self, args: dict[str, Any]) -> float:
        """Calculate the term value (not its contribution)."""
        return cast(float, self.fn(*(args[arg] for arg in self.args)))


def _check_delay(delay: float) -> float:
    if not np.isfinite(delay) or delay < 0:
        msg = f"Event delay must be finite and non-negative, got {delay!r}"
        raise ValueError(msg)
    return delay


@dataclass(kw_only=True, slots=True)
class Event:
    """Zero-crossing trigger with state/parameter assignments.

    Runs with the `Scipy` and the `Native` integrator, by the same rules:

    - An event fires when its trigger crosses zero in its direction, and when a
      change from outside (a protocol step, an update of a parameter or
      variable) or another event turns its *condition* true. It doesn't fire
      because a run starts with a true condition (see *fire_at_initial_time*).
    - Events that cross within a short time window after the first one are
      simultaneous: ``max(100 eps, min(rtol, 1e-6)) * (|t| + step)``. An event
      that just fired ignores crossings within it, so a bounce whose period
      shrinks below the window is lost.
    - Two crossings within one step of the solver are missed.
    - Parameters that events assign change for the rest of the simulation
      (until ``reset()`` / ``clear_results()``), not in the model. Setting one
      with ``update_parameter`` wins over the event. In analyses every run
      (stage, ``pre``, ``from``) starts with the model's own values.
    - ``Simulator`` returns a time point on an event twice, with the state
      before and after it. Analyses and fits use the one after it, except
      where a protocol step's values fire the event: the step's start still
      belongs to the step before.

    Parameters
    ----------
    trigger_fn
        Returns a float; the event fires when this value crosses zero.
    trigger_args
        Model names passed as positional args to *trigger_fn*.
    assignments
        Map from target name to a :class:`Derived` that computes the new value.
        Use a zero-arg :class:`Derived` for static assignments.
    direction
        Which crossing fires the event: ``"rising"`` (negative→positive),
        ``"falling"`` (positive→negative), or ``"both"``.
    once
        If ``False`` (default) the event fires every time the trigger crosses
        zero. If ``True`` it fires once and is disabled for the rest of the
        simulation (until the integrator's ``reset()``).
    delay
        Time between the trigger and the execution of the assignments
        (default ``0.0``: applied at the trigger instant). Either a number or
        a :class:`Derived`, which is always evaluated at **trigger** time and
        must then be finite and non-negative (a ``ValueError`` is raised at
        trigger time otherwise). A repeating event that triggers again while
        an earlier execution is still pending queues both; a ``once`` event
        is consumed when it triggers, so it cannot queue a second execution.
        Pending executions survive repeated ``Simulator.simulate()`` calls
        (fire times are absolute model times) and are dropped by the
        integrator's ``reset()``. A delay shorter than the window above
        executes right away. Not supported in ``simulate_to_steady_state`` (a
        :class:`Derived` delay counts as delayed there even if it evaluates to
        0).
    condition
        Exact boolean form of the trigger (a :class:`Derived` returning a
        bool), used for state checks only: firing at the initial time,
        ``persistent_trigger`` cancellation and chaining (an event whose
        condition turns true through another event's assignments fires at the
        same instant). Root finding always uses *trigger_fn*. Defaults to
        ``trigger_fn(...) > 0`` (``< 0`` for ``direction="falling"``). Needed
        where ``>`` and ``>=`` differ at the boundary, e.g. ``time > 0`` must
        not hold at ``t = 0``.
    priority
        Execution order of events executing at the same instant: higher runs
        first. A :class:`Derived` is re-evaluated after every execution at
        that instant. Events without a priority run after all prioritised
        ones; equal priorities run in declaration order (deterministic, unlike
        SBML's random order).
    fire_at_initial_time
        If ``True`` the event fires at the initial time when its *condition*
        holds there (SBML ``initialValue=false``). Only on the first
        integration after the integrator's ``reset()``, never on
        ``Simulator.simulate()`` continuations.
        ``Simulator.simulate_to_steady_state()`` restarts from the initial
        state at t0, so it fires these events there again (``once`` events
        that already fired stay suppressed).
    values_at
        ``"trigger"`` (default): the assignment values are computed from the
        state at trigger time, so neither a delay nor higher-priority events
        executed earlier at the same instant change them. ``"execution"``:
        they are computed when the assignments execute (SBML
        ``useValuesFromTriggerTime=false``).
    persistent_trigger
        If ``False``, an execution that is pending (delayed, or queued behind
        higher-priority events at the same instant) is cancelled when the
        *condition* becomes false before it executes (SBML
        ``persistent=false``). A condition that is still false when the event
        fires, and one window later, only cancels it once an assignment moves
        the trigger back. Default ``True``: it executes regardless.

    Examples
    --------
    >>> def at_t5(t: float) -> float:
    ...     return t - 5.0
    >>> def set_zero() -> float:
    ...     return 0.0
    >>> event = Event(
    ...     trigger_fn=at_t5,
    ...     trigger_args=["time"],
    ...     assignments={"k1": Derived(fn=set_zero, args=[])},
    ... )

    """

    trigger_fn: RateFn
    trigger_args: list[str]
    assignments: dict[str, Derived]
    direction: Literal["rising", "falling", "both"] = "both"
    once: bool = False
    delay: float | Derived = 0.0
    condition: Derived | None = None
    priority: float | Derived | None = None
    fire_at_initial_time: bool = False
    values_at: Literal["trigger", "execution"] = "trigger"
    persistent_trigger: bool = True

    def __post_init__(self) -> None:
        """Validate the delay and values_at."""
        if not isinstance(self.delay, Derived):
            _check_delay(self.delay)
        if self.values_at not in ("trigger", "execution"):
            msg = (
                "Event values_at must be 'trigger' or 'execution', "
                f"got {self.values_at!r}"
            )
            raise ValueError(msg)

    @property
    def is_delayed(self) -> bool:
        """Whether the event may execute after its trigger time."""
        return isinstance(self.delay, Derived) or self.delay > 0

    def evaluate_delay(self, args: dict[str, Any]) -> float:
        """Evaluate the delay at trigger time; raise if negative or not finite."""
        if isinstance(self.delay, Derived):
            return _check_delay(float(self.delay.calculate(args)))
        return self.delay

    def evaluate_priority(self, args: dict[str, Any]) -> float | None:
        """Evaluate the priority, or None if the event has none."""
        if isinstance(self.priority, Derived):
            return float(self.priority.calculate(args))
        return self.priority

    def evaluate_condition(self, args: dict[str, Any]) -> bool:
        """Evaluate the exact boolean condition (default: sign of the trigger)."""
        if self.condition is not None:
            return bool(self.condition.calculate(args))
        value = self.evaluate_trigger(args)
        return value < 0 if self.direction == "falling" else value > 0

    def iter_args(self) -> list[str]:
        """Every model name the event reads (trigger, condition, delay, priority, assignments)."""
        args = list(self.trigger_args)
        for derived in (self.condition, self.delay, self.priority):
            if isinstance(derived, Derived):
                args.extend(derived.args)
        for assignment in self.assignments.values():
            args.extend(assignment.args)
        return args

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def evaluate_trigger(self, args: dict[str, Any]) -> float:
        """Evaluate the trigger function with named args.

        Parameters
        ----------
        args
            Dict containing all named model quantities (variables, parameters, time).

        Returns
        -------
        float
            Sign change means the event fires.

        """
        return cast(float, self.trigger_fn(*(args[k] for k in self.trigger_args)))

    def apply_assignments(self, args: dict[str, Any]) -> dict[str, float]:
        """Compute new values for all assignment targets.

        Assignments are applied in order, chaining through a copy of ``args``
        so a later assignment sees an earlier one's newly computed value.
        This matches the order the integrator applies them in during
        simulation.

        Parameters
        ----------
        args
            Dict containing all named model quantities at the event time.

        Returns
        -------
        dict[str, float]
            Map from target name to its new value.

        """
        args = dict(args)
        updates: dict[str, float] = {}
        for name, derived in self.assignments.items():
            value = derived.calculate(args)
            updates[name] = value
            args[name] = value
        return updates
