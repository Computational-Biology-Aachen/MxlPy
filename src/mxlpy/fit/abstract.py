# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Fitting types."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Generic, Protocol

import numpy as np
import pandas as pd
from typing_extensions import TypeVar
from wadler_lindig import pformat

from mxlpy._computed_names import _check_not_computed
from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.fit.losses import GaussianNll, _is_likelihood
from mxlpy.runners import default_runner
from mxlpy.simulator import _normalise_protocol_index

__all__ = [
    "Condition",
    "Data",
    "EnsembleFit",
    "Fit",
    "FitResidual",
    "FitSettings",
    "GroupFit",
    "InitialGuess",
    "JointFit",
    "LOGGER",
    "M",
    "MixedSettings",
    "Posterior",
    "PostprocessFn",
    "Setting",
    "WEIGHT_BOUNDS",
    "as_conditions",
    "with_weight_bounds",
    "without_weights",
]


if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Mapping

    from mxlpy._kinetic_builder import KineticModelBuilder
    from mxlpy._ode_builder import OdeModelBuilder
    from mxlpy.analysis import Scenario
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.minimizers.abstract import Bounds, LossFn
    from mxlpy.runners import SteadyStateRunner

LOGGER = logging.getLogger(__name__)

type InitialGuess = dict[str, float]

# Maps the combined simulation result into the space of the data, applied before the loss
type PostprocessFn = Callable[[pd.DataFrame], pd.DataFrame]

# Defaults to the KineticModelBuilder, so a bare `Fit` keeps its meaning
M = TypeVar(
    "M",
    bound="KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder",
    default="KineticModelBuilder",
)


class Posterior(Protocol):
    """Weighted parameter samples of a posterior (MCMC, SMC, sigma points).

    `samples()` holds one row per sample and one column per parameter (in
    natural units), `weights()` the weight of each sample, indexed like the
    rows of `samples()` and summing to 1.
    """

    def samples(self) -> pd.DataFrame:
        """Parameter samples, one row per sample."""
        ...

    def weights(self) -> pd.Series:
        """Weight of every sample, summing to 1."""
        ...


class FitResidual(Protocol):
    """Protocol for fitting function.

    This is different to the minimizer.Residual, because we are wrapping
    `_Settings` with all fit functions.
    """

    def __call__(
        self,
        updates: dict[str, float],
        settings: _Settings[Any],
    ) -> float:
        """Do minimization step."""
        ...


@dataclass(frozen=True, eq=False, kw_only=True)
class Setting:
    """The experimental setting of a measurement, without its data.

    Base of `fit.Condition` (a setting with data) and `design.Candidate` (a
    planned experiment). The fields are described in `fit.Condition`.
    """

    y0: Mapping[str, float] | None = None
    protocol: pd.DataFrame | None = None
    parameters: Mapping[str, float] | None = None
    local: Mapping[str, str] | None = None
    noise: NoiseLike | None = None
    scenario: Scenario | None = None

    def __post_init__(self) -> None:
        """Reject `design.Free` values (only a `design.Candidate` takes them)."""
        _reject_free(self, "setting")

    @property
    def overridden(self) -> set[str]:
        """Model names whose values the setting sets or renames."""
        out = set(self.parameters or {}) | set(self.local or {})
        if self.scenario is not None:
            from mxlpy.analysis._conditions import overridden  # noqa: PLC0415

            out |= overridden(self.scenario)
        return out


@dataclass(frozen=True, eq=False)
class Condition(Setting):
    """One data set and the experimental condition it was measured in.

    Functions fitting several data sets at once take a mapping of names to
    conditions (or plain data, a condition without settings).

    Parameters
    ----------
    data
        A Series for steady-state data, a DataFrame indexed by time for a
        time course (with `protocol`: a protocol time course)
    y0
        Initial values of the condition. Fitted initial values still override
        them
    protocol
        Protocol of a protocol time course, see `fit.protocol_time_course`
    parameters
        Parameter values set by the condition (e.g. an inhibitor
        concentration). They override fitted values in this condition, so
        parameters set by every condition can't be estimated
    local
        Condition-specific estimates: in this condition the model parameter
        (key) takes the value of the estimated name (value), e.g.
        `{"k1": "k1_mut"}` estimates `k1` separately for a mutant. The name
        has to be estimated (in `p0` / the fitted values) like a parameter
    noise
        Measurement noise: a `fit.Noise` or a standard deviation (scalar,
        per observable or per data point). If set, the condition's loss is
        `GaussianNll(noise)`, regardless of the function's `loss_fn`
    scenario
        An analysis scenario (`mxlpy.analysis`) the data was measured in,
        instead of `y0` / `protocol`: its edits, values, `pre` runs and
        `from` chain set up the condition, and its recorded run is simulated
        at the data's time points (output times, counting on from its `from`
        chain, within its protocol if it records one), or to its steady state
        for a Series. Conditions continuing from the same scenario share its
        run. It integrates with the fit's runner, not the file's method /
        tolerance hints. The scenario may not set, edit or compute values
        from fitted names. `parameters` are set in the model before the
        scenario's root edits and values, and the scenario may not set, edit
        or read them either

    Examples
    --------
        >>> fit.Condition(df_inhibited, parameters={"I": 10.0}, noise=0.05)
        >>> fit.Condition(df_mutant, local={"k1": "k1_mut"})
        >>> fit.Condition(df_high, scenario=a.scenarios["high"])

    """

    data: pd.Series | pd.DataFrame

    def __post_init__(self) -> None:
        """Check a scenario against the other settings and the data."""
        _reject_free(self, "condition")
        if self.scenario is not None:
            steady = isinstance(self.data, pd.Series)
            _check_scenario(
                self.scenario,
                y0=self.y0,
                protocol=self.protocol,
                steady=steady,
                times=() if steady else self.data.index,
                owner="condition",
            )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickle, also of conditions from before `sigma` became `noise`."""
        if "sigma" in state:
            state = dict(state)
            state["noise"] = state.pop("sigma")
        self.__dict__.update(state)

    def loss(self, loss_fn: LossFn | None) -> LossFn:
        """Loss of the condition: `GaussianNll(noise)` if it has a noise, else `loss_fn`."""
        if self.noise is not None:
            return GaussianNll(self.noise)
        if loss_fn is None:
            msg = "Pass loss_fn, or a noise for every condition"
            raise ValueError(msg)
        return loss_fn


def _reject_free(setting: Setting, owner: str) -> None:
    """Raise if a setting holds a `design.Free` (continuous designs, #270)."""
    from mxlpy.design._free import _free_paths  # noqa: PLC0415

    if paths := _free_paths(setting):
        msg = (
            f"A {owner} takes fixed values, not design.Free ({[p for p, _ in paths]}): "
            "optimise a design.Candidate with design.optimise first"
        )
        raise ValueError(msg)


def _check_scenario(
    scenario: Scenario,
    *,
    y0: Mapping[str, float] | None,
    protocol: pd.DataFrame | None,
    steady: bool | None,
    times: Iterable[float],
    owner: str,
) -> str:
    """Raise for settings a scenario can't be combined with; its run's kind.

    The one place the rules for a scenario of a condition (data) or a
    prediction (a time) live: no y0 or protocol besides it, a single
    recorded run (no `stages`, no pure prefix), a steady state for steady
    data / no time (`steady`, None: either) and a time course or protocol
    otherwise, at `times` within its output clock (`output_window`).

    Parameters
    ----------
    scenario
        The scenario
    y0, protocol
        Settings given besides it
    steady
        Whether its owner is a steady state (Series data, no time), None if
        it can be either (a prediction whose time is set later)
    times
        Output times it is simulated at
    owner
        What has the scenario, for messages (e.g. `condition`)

    Returns
    -------
        `steadyState`, `timeCourse` or `protocol`

    """
    from mxlpy.analysis._conditions import output_window  # noqa: PLC0415
    from mxlpy.analysis._switch_times import moves  # noqa: PLC0415

    s = scenario
    if y0 is not None or protocol is not None:
        msg = f"A {owner} with a scenario takes its y0 and protocol from it"
        raise ValueError(msg)
    if s.stages is not None:
        msg = f"Scenario {s.name!r}: a chain of `stages` can't be the scenario of a {owner}"
        raise ValueError(msg)
    if s.simulate is None:
        msg = f"Scenario {s.name!r} records nothing (a pure prefix)"
        raise ValueError(msg)
    kind = str(s.simulate.get("kind"))
    if steady is not None and steady != (kind == "steadyState"):
        if owner == "condition":
            msg = (
                f"Scenario {s.name!r}: steady-state data (a Series) needs a steadyState "
                "simulation, a time course (DataFrame) one of timeCourse / protocol"
            )
            raise TypeError(msg)
        msg = (
            f"Scenario {s.name!r} simulates a steady state: a {owner} in it takes no time"
            if kind == "steadyState"
            else f"Scenario {s.name!r} records a {kind}: a {owner} in it needs a time"
        )
        raise ValueError(msg)
    # expression durations move the window with the fitted values
    if kind != "steadyState" and not moves(s):
        t = np.asarray(list(times), dtype=float)
        start, end = output_window(s)
        tol = 1e-9 * max(1.0, abs(start), 0.0 if math.isinf(end) else abs(end))
        if (bad := t[(t < start - tol) | (t > end + tol)]).size:
            window = f"from {start:g}" if math.isinf(end) else f"{start:g} to {end:g}"
            msg = (
                f"Scenario {s.name!r} records output times {window}, the times "
                f"{sorted(set(bad.tolist()))} of the {owner} are outside"
            )
            raise ValueError(msg)
    return kind


type Data = (
    pd.Series
    | pd.DataFrame
    | Condition
    | Mapping[str, pd.Series | pd.DataFrame | Condition]
)


def as_conditions(
    data: Data,
    *,
    y0: Mapping[str, float] | None = None,
    protocol: pd.DataFrame | None = None,
) -> dict[str, Condition]:
    """Conditions by name of any form of `data`.

    Single data (or a single condition) is named `data`. `y0` and `protocol`
    apply to conditions without their own.
    """
    items: dict[str, pd.Series | pd.DataFrame | Condition]
    if isinstance(data, (pd.Series, pd.DataFrame, Condition)):
        items = {"data": data}
    else:
        items = dict(data)
        if not items:
            msg = "No data given"
            raise ValueError(msg)
    out = {}
    for name, item in items.items():
        cond = item if isinstance(item, Condition) else Condition(item)
        if cond.scenario is None and (
            (y0 is not None and cond.y0 is None)
            or (protocol is not None and cond.protocol is None)
        ):
            cond = replace(
                cond,
                y0=cond.y0 if cond.y0 is not None else y0,
                protocol=cond.protocol if cond.protocol is not None else protocol,
            )
        if cond.protocol is not None and not isinstance(cond.data, pd.DataFrame):
            msg = f"Condition {name!r}: a protocol needs a time course (DataFrame)"
            raise TypeError(msg)
        out[str(name)] = cond
    return out


@dataclass
class FitSettings(Generic[M]):
    """Settings of one model:data pair of a joint fit."""

    model: M
    data: pd.Series | pd.DataFrame
    y0: dict[str, float] | None = None
    runner: SteadyStateRunner[M, Any] | None = None
    loss_fn: LossFn | None = None
    postprocess_fn: PostprocessFn | None = None
    protocol: pd.DataFrame | None = None


@dataclass
class MixedSettings(Generic[M]):
    """Settings of one model:data:residual triple of a mixed joint fit."""

    model: M
    data: pd.Series | pd.DataFrame
    residual_fn: FitResidual
    y0: dict[str, float] | None = None
    runner: SteadyStateRunner[M, Any] | None = None
    loss_fn: LossFn | None = None
    postprocess_fn: PostprocessFn | None = None
    protocol: pd.DataFrame | None = None


# Weights of hidden-state blocks are signed, unlike the minimizers' default
WEIGHT_BOUNDS = (-1e6, 1e6)


def with_weight_bounds(
    models: Iterable[KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder],
    names: Iterable[str],
    bounds: Bounds | None,
) -> Bounds:
    """`bounds` plus `WEIGHT_BOUNDS` for the weights in `names` without bounds."""
    weights = {w for m in models for w in m.get_weight_names()}
    given = {} if bounds is None else dict(bounds)
    return {k: WEIGHT_BOUNDS for k in names if k in weights and k not in given} | given


def without_weights(
    models: Iterable[KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder],
    names: Iterable[str],
    transform: Transform | None,
) -> Transform | None:
    """A transform for all `names` as one per name, leaving weights linear.

    Weights are signed, so they can't be log-transformed.
    """
    if not isinstance(transform, str):
        return transform
    weights = {w for m in models for w in m.get_weight_names()}
    if not weights:
        return transform
    return {k: transform for k in names if k not in weights}


def check_linear_weights(
    models: Iterable[KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder],
    transform: Transform | None,
) -> set[str]:
    """The models' weight names; raises if a transform mapping log-transforms one.

    The information matrices (`identify.fisher_information`,
    `design.information`) are about the weights in natural units: a string
    transform skips them (`without_weights`).
    """
    weights = {w for m in models for w in m.get_weight_names()}
    if isinstance(transform, dict) and (
        bad := sorted(k for k, v in transform.items() if v == "log" and k in weights)
    ):
        msg = (
            f"The weights {bad} of a hidden-state block can't be log-transformed "
            "(they're sign-random), set them to 'linear'"
        )
        raise ValueError(msg)
    return weights


def _pick_runner(
    runner: SteadyStateRunner[Any, Any] | None,
    fallback: SteadyStateRunner[Any, Any] | None,
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
) -> SteadyStateRunner[Any, Any]:
    """Pick the per-settings runner, else the fallback, else the default runner."""
    if runner is not None:
        return runner
    if fallback is not None:
        return fallback
    return default_runner(model)


def _split_p0(
    model: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder,
    p0: dict[str, float],
) -> tuple[list[str], list[str]]:
    """Split initial guesses into parameter and variable names.

    Raises for derived parameters and those set by initial assignments, as
    fitting them would replace their assignment with a constant.
    """
    _check_not_computed(model, p0)
    p_names = set(model.get_addressable_names())
    v_names = (
        set()
        if isinstance(model, SteadyStateModelBuilder)
        else set(model.get_variable_names())
    )
    return [i for i in p0 if i in p_names], [i for i in p0 if i in v_names]


def _joint_settings(
    settings: FitSettings[Any] | MixedSettings[Any],
    *,
    p0: dict[str, float],
    y0: dict[str, float] | None,
    runner: SteadyStateRunner[Any, Any] | None,
    loss_fn: LossFn,
    postprocess_fn: PostprocessFn | None,
    as_deepcopy: bool,
    standard_scale: bool,
    needs_dynamics: bool,
) -> _Settings[Any]:
    """Resolve the settings of one model of a joint fit.

    Per-model settings take precedence over the function-level ones. The
    function-level `y0` is skipped for `SteadyStateModelBuilder` models, so
    they can be fitted jointly with integrable models.
    """
    model = settings.model
    is_steady_state = isinstance(model, SteadyStateModelBuilder)
    if is_steady_state and needs_dynamics:
        msg = "A SteadyStateModelBuilder can only be fitted to steady-state data"
        raise TypeError(msg)
    if is_steady_state and settings.y0 is not None:
        msg = "A SteadyStateModelBuilder has no variables, so y0 doesn't apply"
        raise TypeError(msg)

    p_names, v_names = _split_p0(model, p0)
    return _Settings(
        model=deepcopy(model) if as_deepcopy else model,
        data=settings.data,
        y0=settings.y0 if settings.y0 is not None else None if is_steady_state else y0,
        runner=_pick_runner(settings.runner, runner, model),
        loss_fn=settings.loss_fn if settings.loss_fn is not None else loss_fn,
        postprocess_fn=(
            settings.postprocess_fn
            if settings.postprocess_fn is not None
            else postprocess_fn
        ),
        protocol=(
            _normalise_protocol_index(protocol)
            if (protocol := settings.protocol) is not None
            else None
        ),
        residual_fn=getattr(settings, "residual_fn", None),
        p_names=p_names,
        v_names=v_names,
        standard_scale=standard_scale,
    )


@dataclass
class _Settings[M: KineticModelBuilder | OdeModelBuilder | SteadyStateModelBuilder]:
    """Non user-facing version of FitSettings."""

    model: M
    data: pd.Series | pd.DataFrame
    y0: dict[str, float] | None
    runner: SteadyStateRunner[Any, Any]
    loss_fn: LossFn
    p_names: list[str]
    v_names: list[str]
    standard_scale: bool
    protocol: pd.DataFrame | None = None
    residual_fn: FitResidual | None = None
    postprocess_fn: PostprocessFn | None = None
    scenario: Scenario | None = None

    @property
    def scaled(self) -> bool:
        """Whether data and prediction are compared after standard scaling."""
        return (
            self.standard_scale
            and len(self.data) > 1
            and not _is_likelihood(self.loss_fn)
        )

    @cached_property
    def mean(self) -> pd.Series | float:
        return self.data.mean()

    @cached_property
    def scale(self) -> pd.Series | float:
        return self.data.std()

    @cached_property
    def data_scaled(self) -> pd.Series | pd.DataFrame:
        return (self.data - self.mean) / self.scale

    def loss(self, prediction: pd.Series | pd.DataFrame) -> float:
        """Calculate loss between prediction and stored data.

        Parameters
        ----------
        prediction
            Model prediction to compare against experimental data.

        Returns
        -------
        float
            Loss value computed by the configured loss function.

        """
        # The standard deviation of fewer than two data points is undefined.
        # Likelihoods compare in data units, as their sigma is in data units
        if self.scaled:
            return self.loss_fn((prediction - self.mean) / self.scale, self.data_scaled)
        return self.loss_fn(prediction, self.data)


@dataclass
class Fit(Generic[M]):
    """Result of a fit operation.

    Attributes
    ----------
    model
        The fitted model (a copy, unless fitted with `as_deepcopy=False`)
    best_pars
        Fitted parameters and initial values
    loss
        Loss of the data at `best_pars`, without the penalties
    penalty
        Sum of the priors' and penalties' terms at `best_pars`, so the
        minimized objective is `loss + penalty`

    """

    model: M
    best_pars: dict[str, float]
    loss: float
    penalty: float = 0.0

    @property
    def objective(self) -> float:
        """The minimized objective, `loss + penalty`."""
        return self.loss + self.penalty

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)


@dataclass
class GroupFit(Generic[M]):
    """Result of a multi-start fit.

    Attributes
    ----------
    fits
        Successful fits by start (the row labels of `p0`)
    failures
        Reason of every failed start by start, e.g. the minimizer's message
        or `timeout`

    """

    fits: dict[Hashable, Fit[M]]
    failures: dict[Hashable, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    @property
    def n_failed(self) -> int:
        """Number of failed starts."""
        return len(self.failures)

    def get_losses(self) -> pd.Series:
        """Get losses of all successful fits by start, without their penalties."""
        return pd.Series({k: f.loss for k, f in self.fits.items()}, dtype=float)

    def get_objectives(self) -> pd.Series:
        """Get the minimized objectives (loss + penalty) of all successful fits by start."""
        return pd.Series({k: f.objective for k, f in self.fits.items()}, dtype=float)

    def get_best_fit(self) -> Fit[M]:
        """Get the fit with the lowest objective (loss + penalty)."""
        if not self.fits:
            reasons = sorted(set(self.failures.values()))
            msg = f"All {self.n_failed} starts failed: {reasons}"
            raise ValueError(msg)
        return min(self.fits.values(), key=lambda x: x.objective)


@dataclass
class EnsembleFit(Generic[M]):
    """Result of a carousel fit operation."""

    fits: list[Fit[M]]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def get_best_fit(self) -> Fit[M]:
        """Get the fit with the lowest objective (loss + penalty)."""
        return min(self.fits, key=lambda x: x.objective)


@dataclass
class JointFit:
    """Result of joint fit operation.

    Attributes
    ----------
    best_pars
        Fitted parameters and initial values
    loss
        Summed loss of all data at `best_pars`, without the penalties
    penalty
        Sum of the priors' and penalties' terms at `best_pars`

    """

    best_pars: dict[str, float]
    loss: float
    penalty: float = 0.0

    @property
    def objective(self) -> float:
        """The minimized objective, `loss + penalty`."""
        return self.loss + self.penalty

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)
