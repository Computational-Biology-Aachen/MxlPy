# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Simulation Module.

This module provides classes and functions for simulating metabolic models.
It includes functionality for running simulations, normalizing results, and
retrieving simulation data.

Classes:
    Simulator: Class for running simulations on a metabolic model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Generic, Self, cast, overload

import numpy as np
import pandas as pd
from typing_extensions import TypeVar
from wadler_lindig import pformat

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._ode_builder import OdeModelBuilder
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.integrators import DefaultIntegrator
from mxlpy.integrators._events import model_events
from mxlpy.integrators.abstract import TimeCourse
from mxlpy.integrators.utils import OscillationDetector, no_oscillation_detection
from mxlpy.simulation import OdeSimulation, Simulation
from mxlpy.symbolic import jacobian_fn
from mxlpy.symbolic.jacobian import all_parameter_values
from mxlpy.types import IntegrationFailure, OscillationDetected, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mxlpy.integrators import IntegratorProtocol, IntegratorType
    from mxlpy.integrators._events import EventState
    from mxlpy.types import ArrayLike

_LOGGER = logging.getLogger(__name__)

_EVENTS_UNSUPPORTED = (
    "Events require the Scipy or Native integrator; "
    "switch with integrator=Scipy or integrator=Native"
)

# Defaults to the KineticModelBuilder, so a bare `Simulator` keeps its meaning
M = TypeVar(
    "M",
    bound=KineticModelBuilder | OdeModelBuilder,
    default=KineticModelBuilder,
)

__all__ = [
    "Simulator",
]


def _normalise_protocol_index(protocol: pd.DataFrame) -> pd.DataFrame:
    if isinstance(protocol.index, pd.TimedeltaIndex):
        return protocol

    protocol = protocol.copy()
    if isinstance(protocol.index, pd.DatetimeIndex):
        _LOGGER.warning(
            "Got DatetimeIndex for protocol. Assuming seconds as simulation time."
        )
        protocol.index = protocol.index - protocol.index[0].floor(freq="Min")
    if isinstance(protocol.index, pd.Index):
        protocol.index = pd.to_timedelta(protocol.index, unit="s")
    return protocol


@dataclass(
    init=False,
    slots=True,
    eq=False,
)
class Simulator(Generic[M]):
    """Simulator class for running simulations on a metabolic model.

    Attributes
    ----------
    model
        Model instance to simulate.
    y0
        Initial conditions for the simulation.
    integrator
        Integrator protocol to use for the simulation.
    variables
        List of DataFrames containing concentration results.
    dependent
        List of DataFrames containing argument values.
    simulation_parameters
        List of dictionaries containing simulation parameters.

    """

    model: M
    y0: dict[str, float]
    integrator: IntegratorProtocol
    variables: list[pd.DataFrame] | None
    dependent: list[pd.DataFrame] | None
    simulation_parameters: list[dict[str, float]] | None
    use_jacobian: bool

    # For resets (e.g. update variable)
    _integrator_type: IntegratorType
    _time_shift: float | None
    _errors: list[Exception]
    # Compiled jacobian (None if unsupported) and the model structure it was
    # built for: valid until the structure changes, see `StructureToken`
    _jacobian: tuple[object, Callable | None] | None

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def __init__(
        self,
        model: M,
        y0: dict[str, float] | None = None,
        integrator: IntegratorType | None = None,
        *,
        use_jacobian: bool = False,
        test_run: bool = True,
    ) -> None:
        """Initialize the Simulator.

        Parameters
        ----------
        model
            The model to be simulated.
        y0
            Initial conditions for the model variables.
            If None, the initial conditions are obtained from the model.
        integrator
            The integrator to use for the simulation. Defaults to `Auto`.
        use_jacobian
            Whether to use the Jacobian for the simulation.
        test_run : bool, optional
            If True, performs a test run for better error messages

        """
        if isinstance(model, SteadyStateModelBuilder):
            msg = "A SteadyStateModelBuilder has nothing to simulate - use model.evaluate(), scan.steady_state or fit.steady_state instead"
            raise TypeError(msg)
        self.model = model
        self.y0 = model.get_initial_conditions() if y0 is None else y0

        self._integrator_type = DefaultIntegrator if integrator is None else integrator
        self._time_shift = None
        self.variables = None
        self.dependent = None
        self.simulation_parameters = None
        self.use_jacobian = use_jacobian
        self._errors = []
        self._jacobian = None

        if test_run:
            self.model.get_right_hand_side(self.y0, time=0)

        self._initialise_integrator()

    def _check_events_supported(self) -> None:
        """Raise if the model has events but the active integrator can't run them.

        Events can be added to ``self.model`` after this ``Simulator`` was
        constructed (the model is a live, shared reference), so this must be
        re-checked at every simulation entry point, not just at construction
        time in ``_initialise_integrator``.
        """
        if model_events(self.model) and not getattr(
            self.integrator, "supports_events", False
        ):
            raise NotImplementedError(_EVENTS_UNSUPPORTED)

    @property
    def _event_state(self) -> EventState | None:
        return getattr(self.integrator, "event_state", None)

    def _initialise_integrator(self, *, keep_events: bool = False) -> None:
        integrator_type = self._integrator_type
        # Unwrap partial(Scipy, atol=..., ...) to the class it configures
        base_type = (
            integrator_type.func
            if isinstance(integrator_type, partial)
            else integrator_type
        )
        if model_events(self.model) and not getattr(
            base_type, "supports_events", False
        ):
            raise NotImplementedError(_EVENTS_UNSUPPORTED)

        jac_fn = None
        model = self.model
        if self.use_jacobian:
            jac_fn = self._get_jacobian(model)

        # update_variable(s) rebuilds the integrator (new y0) within a run: the
        # events carry on, on the same clock (their triggers can read time)
        old = cast(Any, self.integrator) if keep_events else None

        y0 = self.y0
        self.integrator = self._integrator_type(
            self.model,
            tuple(y0[k] for k in self.model.get_variable_names()),
            jac_fn,
        )

        if old is not None and model_events(self.model):
            cast(Any, self.integrator).continue_from(old.t0, old.event_state)

    def _get_jacobian(
        self, model: KineticModelBuilder | OdeModelBuilder
    ) -> Callable | None:
        # The compiled Jacobian reads the current values itself, so it stays
        # valid until the structure of the model changes
        structure = model._structure  # noqa: SLF001
        if self._jacobian is not None and self._jacobian[0] is structure:
            return self._jacobian[1]
        jac_fn = None
        try:
            jac_fn = jacobian_fn(model)
        except Exception as e:  # noqa: BLE001
            _LOGGER.warning(
                "Not using a jacobian, as it couldn't be compiled: %s", e, stacklevel=3
            )
        self._jacobian = (structure, jac_fn)
        return jac_fn

    def _one_row_per_time(self) -> Self:
        """An output time on an event only has the state after it (analyses and fits).

        One at the start of a call (e.g. fired by a protocol step's values)
        comes after that time's row, which belongs to the previous call.
        """
        if (state := self._event_state) is not None:
            state.both_rows = False
        return self

    def _release(self, parameters: Iterable[str]) -> None:
        """The user set these parameters: their values win over the events'."""
        if (state := self._event_state) is not None:
            state.release(parameters)

    def clear_results(self) -> None:
        """Clear simulation results, and what events carry over (e.g. `once` ones that fired)."""
        self.variables = None
        self.dependent = None
        self.simulation_parameters = None
        self._time_shift = None
        self._errors = []
        self._initialise_integrator()

    def update_parameter(self, parameter: str, value: float) -> Self:
        """Updates the value of a specified parameter in the model.

        Examples
        --------
            >>> Simulator(model).update_parameter("k1", 0.1)

        Parameters
        ----------
        parameter
            The name of the parameter to update.
        value
            The new value to set for the parameter.

        """
        return self.update_parameters({parameter: value})

    def update_parameters(self, parameters: dict[str, float]) -> Self:
        """Updates the model parameters with the provided dictionary of parameters.

        Examples
        --------
            >>> Simulator(model).update_parameters({"k1": 0.1, "k2": 0.2})

        Parameters
        ----------
        parameters
            A dictionary where the keys are parameter names
            and the values are the new parameter values.

        """
        self.model.update_addressable(parameters)
        self._release(parameters)
        return self

    def scale_parameter(self, parameter: str, factor: float) -> Self:
        """Scales the value of a specified parameter in the model.

        Examples
        --------
            >>> Simulator(model).scale_parameter("k1", 0.1)

        Parameters
        ----------
        parameter
            The name of the parameter to scale.
        factor
            The factor by which to scale the parameter.

        """
        return self.scale_parameters({parameter: factor})

    def scale_parameters(self, parameters: dict[str, float]) -> Self:
        """Scales the values of specified parameters in the model.

        Examples
        --------
            >>> Simulator(model).scale_parameters({"k1": 0.1, "k2": 0.2})

        Parameters
        ----------
        parameters
            A dictionary where the keys are parameter names
            and the values are the scaling factors.

        """
        # A parameter an event changed is scaled from the event's value
        state = self._event_state
        if state is not None and (
            now := {k: v for k, v in state.overrides.items() if k in parameters}
        ):
            self.update_parameters(now)
        self.model.scale_parameters(parameters)
        return self

    def update_variable(self, variable: str, value: float) -> Self:
        """Updates the value of a specified value in the simulation.

        Examples
        --------
            >>> Simulator(model).update_variable("k1", 0.1)

        Parameters
        ----------
        variable
            name of the model variable
        value
            new value

        """
        return self.update_variables({variable: value})

    def update_variables(self, variables: dict[str, float]) -> Self:
        """Updates the value of a specified value in the simulation.

        Examples
        --------
            >>> Simulator(model).update_variables({"k1": 0.1})

        Parameters
        ----------
        variables
            {variable: value} pairs

        """
        sim_variables = self.variables

        # In case someone calls this before the first simulation
        if sim_variables is None:
            self.y0 = self.y0 | variables
            self._initialise_integrator(keep_events=True)
            return self

        self.y0 = cast(dict, sim_variables[-1].iloc[-1, :].to_dict()) | variables
        if not model_events(self.model):
            # The integrator's clock restarts at 0
            self._time_shift = float(sim_variables[-1].index[-1])
        self._initialise_integrator(keep_events=True)
        return self

    ###############################################################################
    # Actual simulation fns
    ###############################################################################

    def _handle_simulation_results(
        self,
        result: Result[TimeCourse],
        *,
        skipfirst: bool,
    ) -> None:
        """Handle simulation results.

        Parameters
        ----------
        result
            time course of simulation
        skipfirst
            Whether to skip the first row of results.

        """
        match result.value:
            case TimeCourse(time=time, values=results, parameters=changes):
                if self._time_shift is not None:
                    time += self._time_shift

                # NOTE: IMPORTANT!
                # model._get_rhs sorts the return array by model.get_variable_names()
                # Do NOT change this ordering
                results_df = pd.DataFrame(
                    data=results,
                    index=time,
                    columns=self.model.get_variable_names(),
                )
                first = int(skipfirst and self.variables is not None)
                self.variables = self.variables or []
                self.simulation_parameters = self.simulation_parameters or []

                # Results have one set of parameters each, so events that assign
                # parameters split them
                own = self.model.get_addressable_values()
                if changes:
                    # What was initialised from a parameter an event changes keeps
                    # its value, so it can't be computed from the event's again
                    own = {
                        k: float(v)
                        for k, v in all_parameter_values(self.model).items()
                        if k in self.model.get_raw_parameters(as_copy=False)
                    } | own
                changes = changes or [(0, {})]
                ends = [start for start, _ in changes[1:]] + [len(results_df)]
                kept = [
                    (max(start, first), end, changed)
                    for (start, changed), end in zip(changes, ends, strict=True)
                    if end > first
                ] or [(first, first, changes[-1][1])]
                for start, end, changed in kept:
                    self.variables.append(results_df.iloc[start:end, :])
                    self.simulation_parameters.append(own | changed)
            case _ as e:
                self._errors.append(e)

    def simulate(
        self,
        t_end: float,
        steps: int | None = None,
    ) -> Self:
        """Simulate the model.

        Examples
        --------
            >>> s.simulate(t_end=100)
            >>> s.simulate(t_end=100, steps=100)

        You can either supply only a terminal time point, or additionally also the
        number of steps for which values should be returned.

        Parameters
        ----------
        t_end
            Terminal time point for the simulation.
        steps
            Number of steps for the simulation.

        Returns
        -------
        Self
            The Simulator instance with updated results.

        """
        if len(self._errors) > 0:
            return self
        self._check_events_supported()

        prior_t_end: float = (
            0.0 if (variables := self.variables) is None else variables[-1].index[-1]
        )
        if t_end <= prior_t_end:
            msg = f"t_end={t_end} must be greater than the last simulated time point ({prior_t_end}). Call reset() to restart the simulation from t=0."
            raise ValueError(msg)

        # Results are stored in absolute time, the integrator restarts at 0
        # after update_variable(s)
        if self._time_shift is not None:
            t_end -= self._time_shift

        self._handle_simulation_results(
            self.integrator.integrate(t_end=t_end, steps=steps), skipfirst=True
        )
        return self

    def simulate_time_course(self, time_points: ArrayLike) -> Self:
        """Simulate the model over a given set of time points.

        Examples
        --------
            >>> Simulator(model).simulate_time_course([1, 2, 3])

        You can either supply only a terminal time point, or additionally also the
        number of steps or exact time points for which values should be returned.

        Parameters
        ----------
        t_end
            Terminal time point for the simulation.
        steps
            Number of steps for the simulation.
        time_points
            Exact time points for which values should be returned.

        Returns
        -------
        Self
            The Simulator instance with updated results.

        """
        if len(self._errors) > 0:
            return self
        self._check_events_supported()

        time_points = np.array(time_points, dtype=float)

        # Check if end is actually larger
        prior_t_end: float = (
            0.0 if (variables := self.variables) is None else variables[-1].index[-1]
        )
        if time_points[-1] <= prior_t_end:
            msg = f"Final time point {time_points[-1]} must be greater than the last simulated time point ({prior_t_end}). Call reset() to restart the simulation from t=0."
            raise ValueError(msg)

        # Remove points which are smaller than previous t_end
        if not (larger := time_points >= prior_t_end).all():
            msg = f"Overlapping time points. Removing: {time_points[~larger]}"
            _LOGGER.warning(msg)
            time_points = time_points[larger]

        # Results are stored in absolute time, the integrator restarts at 0
        # after update_variable(s)
        if self._time_shift is not None:
            time_points -= self._time_shift

        self._handle_simulation_results(
            self.integrator.integrate_time_course(time_points=time_points),
            skipfirst=True,
        )
        return self

    def simulate_protocol(
        self,
        protocol: pd.DataFrame,
        *,
        time_points_per_step: int = 10,
    ) -> Self:
        """Simulate the model over a given protocol.

        Examples
        --------
            >>> Simulator(model).simulate_over_protocol(
            ...     protocol,
            ...     time_points_per_step=10
            ... )

        Parameters
        ----------
        protocol
            DataFrame containing the protocol.
        time_points_per_step
            Number of time points per step.

        Returns
        -------
            The Simulator instance with updated results.

        """
        if len(self._errors) > 0:
            return self

        protocol = _normalise_protocol_index(protocol)

        t_start = (
            0.0 if (variables := self.variables) is None else variables[-1].index[-1]
        )

        for t_end, pars in protocol.iterrows():
            t_end = cast(pd.Timedelta, t_end)
            self.update_parameters(cast(dict, pars.to_dict()))
            self.simulate(t_start + t_end.total_seconds(), steps=time_points_per_step)
            if self.variables is None:
                break
        return self

    def simulate_protocol_time_course(
        self,
        protocol: pd.DataFrame,
        time_points: ArrayLike,
        *,
        time_points_as_relative: bool = False,
    ) -> Self:
        """Simulate the model over a given protocol.

        Examples
        --------
            >>> Simulator(model).simulate_over_protocol(
            ...     protocol,
            ...     time_points=np.array([1.0, 2.0, 3.0], dtype=float),
            ... )

        Parameters
        ----------
        protocol
            DataFrame containing the protocol.
        time_points
            Array of time points for which to return the simulation values.
        time_points_as_relative
            Interpret time points as relative time

        Notes
        -----
            This function will return **both** the control points of the protocol as well
            as the time points supplied in case they don't match.

        Returns
        -------
            The Simulator instance with updated results.

        """
        if len(self._errors) > 0:
            return self

        protocol = _normalise_protocol_index(protocol)

        t_start = (
            0.0 if (variables := self.variables) is None else variables[-1].index[-1]
        )

        protocol = protocol.copy()
        protocol.index = (
            cast(pd.TimedeltaIndex, protocol.index) + pd.Timedelta(t_start, unit="s")
        ).total_seconds()

        time_points = np.array(time_points, dtype=float)
        if time_points_as_relative:
            time_points += t_start

        # Error handling
        if time_points[-1] <= t_start:
            msg = f"Final time point {time_points[-1]} must be greater than the protocol start time ({t_start}). Call reset() to restart the simulation from t=0."
            raise ValueError(msg)

        larger = time_points > protocol.index[-1]
        if any(larger):
            msg = f"Ignoring time points outside of protocol range:\n {time_points[larger]}"
            _LOGGER.warning(msg)

        # Continue with logic
        # A time point that is a step's end but for rounding is that end
        ends = protocol.index.to_numpy(dtype=float)
        points = cast(np.ndarray, time_points)
        on_end = np.isclose(points[:, None], ends[None, :], rtol=1e-12, atol=1e-12)
        full_time_points = pd.Index(np.union1d(ends, points[~on_end.any(axis=1)]))

        for t_end, pars in protocol.iterrows():
            if t_end == t_start:
                # a step without duration
                continue
            self.update_parameters(cast(dict, pars.to_dict()))

            self.simulate_time_course(
                time_points=full_time_points[
                    (full_time_points > t_start) & (full_time_points <= t_end)
                ]
            )
            t_start = t_end
            if self.variables is None:
                break
        return self

    def simulate_to_steady_state(
        self,
        tolerance: float = 1e-6,
        *,
        rel_norm: bool = False,
        oscillation_detector: OscillationDetector | None = no_oscillation_detection,
    ) -> Self:
        """Simulate the model to steady state.

        Examples
        --------
            >>> Simulator(model).simulate_to_steady_state()
            >>> Simulator(model).simulate_to_steady_state(tolerance=1e-8)
            >>> Simulator(model).simulate_to_steady_state(rel_norm=True)
            >>> from mxlpy.integrators.utils import detect_oscillations
            >>> Simulator(model).simulate_to_steady_state(
            ...     oscillation_detector=detect_oscillations
            ... )

        You can either supply only a terminal time point, or additionally also the
        number of steps or exact time points for which values should be returned.

        The search restarts from the initial state at t0, not from the end of
        a previous ``simulate()`` call. Events with ``fire_at_initial_time``
        therefore fire again at t0 (``once`` events that already fired stay
        suppressed). Delayed events are not supported.

        Parameters
        ----------
        tolerance
            Tolerance for the steady-state calculation.
        rel_norm
            Whether to use relative norm for the steady-state calculation.
        oscillation_detector
            Callable that analyses trajectory segments for oscillatory
            behaviour and returns :class:`~mxlpy.types.OscillationDetected`
            when oscillations are found, or ``None`` otherwise.  Pass
            :func:`~mxlpy.integrators.utils.detect_oscillations`
            (autocorrelation-based) or
            :func:`~mxlpy.integrators.utils.detect_oscillations_scipy`
            (peak-finding) to enable detection.
            Default: :func:`~mxlpy.integrators.utils.no_oscillation_detection`
            (disabled).

        Returns
        -------
        Self
            The Simulator instance with updated results.

        """
        if len(self._errors) > 0:
            return self
        self._check_events_supported()

        result = self.integrator.integrate_to_steady_state(
            tolerance=tolerance,
            rel_norm=rel_norm,
            oscillation_detector=oscillation_detector,
        )

        # Resolve integer-index placeholders to actual variable names.
        # Integrators do not know variable names, so they store string indices
        # ("0", "1", …) which the simulator maps to model variable names here.
        if isinstance(result.value, OscillationDetected):
            var_names = self.model.get_variable_names()
            osc = result.value
            osc.oscillating_species = [
                var_names[int(idx)] for idx in osc.oscillating_species
            ]

        self._handle_simulation_results(result, skipfirst=False)
        return self

    @overload
    def get_result(self: Simulator[KineticModelBuilder]) -> Result[Simulation]: ...

    @overload
    def get_result(self: Simulator[OdeModelBuilder]) -> Result[OdeSimulation]: ...

    @overload
    def get_result(self) -> Result[Simulation] | Result[OdeSimulation]: ...

    def get_result(self) -> Result[Simulation] | Result[OdeSimulation]:
        """Get result of the simulation.

        Examples
        --------
            >>> variables, fluxes = Simulator(model).simulate().get_result()
            >>> variables
            Time            ATP      NADPH
            0.000000   1.000000   1.000000
            0.000100   0.999900   0.999900
            0.000200   0.999800   0.999800
            >>> fluxes
            Time             v1         v2
            0.000000   1.000000   10.00000
            0.000100   0.999900   9.999000
            0.000200   0.999800   9.998000

        """
        if len(self._errors) > 0:
            # FIXME: think about how to incorporate multiple errors
            # if that ever occurs
            return Result(self._errors[0])
        if (variables := self.variables) is None:
            return Result(IntegrationFailure())
        if (parameters := self.simulation_parameters) is None:
            return Result(IntegrationFailure())
        args_fn = getattr(self.integrator, "args_fn", None)
        if isinstance(model := self.model, OdeModelBuilder):
            return Result(
                OdeSimulation(
                    model=model,
                    raw_variables=variables,
                    raw_parameters=parameters,
                    args_fn=args_fn,
                )
            )
        return Result(
            Simulation(
                model=model,
                raw_variables=variables,
                raw_parameters=parameters,
                args_fn=args_fn,
            )
        )
