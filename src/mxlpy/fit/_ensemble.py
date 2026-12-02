# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

###############################################################################
# Ensemble / carousel
# This is multi-model, single data fitting, where the models share parameters
###############################################################################


from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import partial
from typing import Any, Literal, cast, overload

import pandas as pd

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._ode_builder import OdeModelBuilder
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.distributions import Prior
from mxlpy.fit import losses
from mxlpy.fit._single import _steady_state, protocol_time_course, time_course
from mxlpy.fit.abstract import (
    Condition,
    EnsembleFit,
    Fit,
    FitResidual,
    PostprocessFn,
    _check_scenario,
    _split_p0,
)
from mxlpy.fit.callbacks import Callback, failed, tagged
from mxlpy.fit.penalties import Penalty
from mxlpy.fit.residuals import (
    protocol_time_course_residual,
    steady_state_residual,
    time_course_residual,
)
from mxlpy.minimizers.abstract import Bounds, LossFn, MinimizerProtocol
from mxlpy.parallel import parallelise
from mxlpy.runners import DynamicRunner, SteadyStateRunner
from mxlpy.simulator import _normalise_protocol_index
from mxlpy.types import AnyModel, Result

__all__ = [
    "ensemble_protocol_time_course",
    "ensemble_steady_state",
    "ensemble_time_course",
]


def _resolve[M: AnyModel, D: pd.Series | pd.DataFrame](
    ensemble: Sequence[M],
    data: D | Condition,
    *,
    p0: Mapping[str, float],
    y0: dict[str, float] | None,
    loss_fn: LossFn,
    protocol: pd.DataFrame | None,
    as_deepcopy: bool,
) -> tuple[list[M], D, dict[str, float] | None, LossFn, pd.DataFrame | None]:
    """Members, data, y0, loss and protocol of the fit of a `fit.Condition`.

    The condition's own y0 and protocol take precedence, its parameters are
    set in every member and its noise makes the loss `GaussianNll(noise)`.
    """
    if not isinstance(data, Condition):
        return list(ensemble), data, y0, loss_fn, protocol
    if data.local:
        msg = "Condition-specific names (local) need several data sets, fit the parameters themselves"
        raise ValueError(msg)
    if fixed := sorted(set(data.parameters or {}) & set(p0)):
        msg = f"Parameters set by the condition can't be fitted: {fixed}"
        raise ValueError(msg)
    members = list(ensemble)
    if data.parameters:
        members = [deepcopy(m) if as_deepcopy else m for m in members]
        for m in members:
            m.update_addressable(dict(data.parameters))
    return (
        members,
        cast(D, data.data),
        y0 if data.y0 is None else dict(data.y0),
        data.loss(loss_fn),
        protocol if data.protocol is None else data.protocol,
    )


_FUNCTIONS = {
    "steadyState": "steady_state",
    "timeCourse": "time_course",
    "protocol": "protocol_time_course",
}
_RESIDUALS: dict[str, FitResidual] = {
    "steadyState": steady_state_residual,
    "timeCourse": time_course_residual,
    "protocol": protocol_time_course_residual,
}

type _Kind = Literal["steadyState", "timeCourse", "protocol"]


def _check_kind(
    data: object, *, prefix: Literal["ensemble", "carousel"], kind: _Kind
) -> None:
    """Raise for a condition another function fits, naming that function.

    A condition with a protocol needs the protocol function, one with a
    scenario the function of its run's kind (`fit.abstract._check_scenario`).
    """
    if not isinstance(data, Condition):
        return
    if data.scenario is not None:
        steady = isinstance(data.data, pd.Series)
        actual = _check_scenario(
            data.scenario,
            y0=data.y0,
            protocol=data.protocol,
            steady=steady,
            times=() if steady else data.data.index,
            owner="condition",
        )
        if actual != kind:
            fn = f"{prefix}_{_FUNCTIONS[actual]}"
            msg = f"The condition's scenario {data.scenario.name!r} records a {actual}, fit it with {fn}"
            raise ValueError(msg)
        return
    if data.protocol is None or kind == "protocol":
        return
    fn = f"{prefix}_protocol_time_course"
    if kind == "steadyState":
        msg = (
            "The condition has a protocol, which steady-state fits don't take: "
            f"fit its time course with {fn}"
        )
    else:
        msg = f"The condition has a protocol, fit it with {fn}"
    raise ValueError(msg)


def _scenario_condition(
    data: object,
    *,
    kind: _Kind,
    p0: Mapping[str, float],
    residual_fn: FitResidual,
    y0: dict[str, float] | None,
    protocol: pd.DataFrame | None,
) -> Condition | None:
    """The condition if it has a scenario (checked against the other arguments), else None."""
    if not isinstance(data, Condition) or data.scenario is None:
        return None
    if residual_fn is not _RESIDUALS[kind]:
        msg = (
            "A condition with a scenario is fitted with the scenario's own residual, "
            "pass no residual_fn"
        )
        raise ValueError(msg)
    if y0 is not None or protocol is not None:
        msg = "A condition with a scenario takes its y0 and protocol from it, pass neither"
        raise ValueError(msg)
    if data.local:
        msg = "Condition-specific names (local) need several data sets, fit the parameters themselves"
        raise ValueError(msg)
    if fixed := sorted(set(data.parameters or {}) & set(p0)):
        msg = f"Parameters set by the condition can't be fitted: {fixed}"
        raise ValueError(msg)
    return data


def _scenario_fit[M: AnyModel](
    model: M,
    *,
    condition: Condition,
    p0: dict[str, float],
    minimizer: MinimizerProtocol,
    runner: Any,
    loss_fn: LossFn,
    postprocess_fn: PostprocessFn | None,
    bounds: Bounds | None,
    prior: Mapping[str, Prior] | None,
    penalty: Penalty | Sequence[Penalty] | None,
    as_deepcopy: bool,
    callback: Callback | None,
) -> Result[Fit[M]]:
    """Fit of one member to a scenario condition, as identify / mcmc / select fit it.

    One problem part simulates the scenario (its edits on a copy). The
    fit's model is the unedited member with the condition's parameters and
    the fitted values.
    """
    from mxlpy.fit._problem import setup_problem  # noqa: PLC0415 (cycle)

    problem = setup_problem(
        model,
        {"data": condition},
        dict(p0),
        loss_fn=loss_fn,
        minimizer=minimizer,
        y0=None,
        protocol=None,
        runner=runner,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        transform=None,
        postprocess_fn=postprocess_fn,
        standard_scale=True,
        callback=callback,
    )
    res = problem.fit_result(deepcopy(problem.model), {}, dict(p0))
    if res is None:
        return Result(ValueError("Fitting the scenario condition failed"))
    out = deepcopy(model) if as_deepcopy else model
    if condition.parameters:
        out.update_addressable(dict(condition.parameters))
    p_names, v_names = _split_p0(out, res.parameters)
    out.update_addressable({k: res.parameters[k] for k in p_names})
    if v_names:
        cast(Any, out).update_variables({k: res.parameters[k] for k in v_names})
    return Result(
        Fit(
            model=out,
            best_pars=dict(res.parameters),
            loss=res.loss,
            penalty=res.penalty,
        )
    )


def _member[M: AnyModel](
    task: tuple[int, M],
    *,
    fn: Callable[..., Result[Any]],
    callback: Callback | None,
    **kwargs: Any,
) -> Result[Any]:
    i, model = task
    return fn(model, callback=tagged(callback, i), **kwargs)


def _fit_ensemble[M: AnyModel](
    fn: Callable[..., Result[Any]],
    ensemble: Sequence[M],
    *,
    callback: Callback | None,
    parallel: bool,
    timeout: float | None,
    **kwargs: Any,
) -> EnsembleFit[M]:
    """Fit every member, keeping the successful fits in order.

    Events of a member carry its index as `start`.
    """
    inputs = [(i, (i, m)) for i, m in enumerate(ensemble)]
    results = dict(
        parallelise(
            partial(_member, fn=fn, callback=callback, **kwargs),
            inputs=inputs,
            parallel=parallel,
            timeout=timeout,
        )
    )
    fits = []
    for i, _ in inputs:
        if i not in results:
            failed(tagged(callback, i), None, start=str(i), message="timeout")
        elif not isinstance(value := results[i].value, Exception):
            fits.append(value)
    return EnsembleFit(fits)


@overload
def ensemble_steady_state[M: (KineticModelBuilder, OdeModelBuilder)](
    ensemble: Sequence[M],
    *,
    p0: dict[str, float],
    data: pd.Series | Condition,
    minimizer: MinimizerProtocol,
    y0: dict[str, float] | None = None,
    residual_fn: FitResidual = steady_state_residual,
    runner: SteadyStateRunner[M, Any] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> EnsembleFit[M]: ...


@overload
def ensemble_steady_state(
    ensemble: Sequence[SteadyStateModelBuilder],
    *,
    p0: dict[str, float],
    data: pd.Series | Condition,
    minimizer: MinimizerProtocol,
    residual_fn: FitResidual = steady_state_residual,
    runner: SteadyStateRunner[SteadyStateModelBuilder, Any] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> EnsembleFit[SteadyStateModelBuilder]: ...


def ensemble_steady_state[M: AnyModel](
    ensemble: Sequence[M],
    *,
    p0: dict[str, float],
    data: pd.Series | Condition,
    minimizer: MinimizerProtocol,
    y0: dict[str, float] | None = None,
    residual_fn: FitResidual = steady_state_residual,
    runner: SteadyStateRunner[M, Any] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> EnsembleFit[M]:
    """Fit model ensemble parameters to steady-state experimental data.

    Examples
    --------
        >>> fit.ensemble_steady_state(
        ...     [
        ...         model_fn(),
        ...         model_fn(),
        ...     ],
        ...     data=res.iloc[-1],
        ...     p0={"k1": 1.038, "k2": 1.87, "k3": 1.093},
        ...     minimizer=fit.LocalScipyMinimizer(tol=1e-6),
        ... )

    Parameters
    ----------
    ensemble
        Ensemble to fit
    p0
        Initial parameter guesses as {parameter_name: value}
    data
        Experimental data, or a `fit.Condition` whose y0, protocol,
        parameters (set in every member) and noise (`GaussianNll(noise)`
        loss) apply. With a scenario, each member is fitted to the
        scenario's run (its root edits on a copy), with the scenario's own
        residual (no `residual_fn`, `y0` or `protocol`); the fit's model is
        the unedited member with the condition's parameters and the
        fitted values
    y0
        Initial conditions as {species_name: value}
    minimizer
        Function to minimize fitting error
    residual_fn
        Function to calculate fitting error
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to the default runner of the model builder.
    loss_fn
        Loss function to use for residual calculation
    postprocess_fn
        Function applied to the combined simulation result before the loss is
        calculated, e.g. to compute quantities derived from the whole time
        series. Its output has to contain the data columns.
    time_points_per_step
        Number of time points per step in the protocol
    bounds
        Mapping of bounds per parameter
    prior
        Prior per fitted parameter (`mxlpy.distributions`), whose negative log
        densities are added to the loss (maximum a posteriori with a
        `GaussianNll` loss, regularisation with others). Parameters without
        one are unpenalised. Same mapping as for `mcmc`
    penalty
        Further penalties added to the loss, see `mxlpy.fit.Penalty`, e.g.
        `PriorPenalty(prior, weight=...)` to weight priors against a
        heuristic loss
    as_deepcopy
        Whether to copy the model to avoid overwriting the state
    parallel
        Whether to run the fits in parallel (default: True).
    timeout
        Timeout in seconds for each parallel worker
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every member's fit, whose `start` is the member's index, see
        `mxlpy.fit.callbacks`. Has to be picklable with `parallel=True`

    Returns
    -------
        Ensemble fit object

    """
    _check_kind(data, prefix="ensemble", kind="steadyState")
    if (
        condition := _scenario_condition(
            data,
            kind="steadyState",
            p0=p0,
            residual_fn=residual_fn,
            y0=y0,
            protocol=None,
        )
    ) is not None:
        return _fit_ensemble(
            _scenario_fit,
            ensemble,
            condition=condition,
            p0=p0,
            minimizer=minimizer,
            runner=runner,
            loss_fn=loss_fn,
            postprocess_fn=postprocess_fn,
            bounds=bounds,
            prior=prior,
            penalty=penalty,
            as_deepcopy=as_deepcopy,
            callback=callback,
            parallel=parallel,
            timeout=timeout,
        )
    ensemble, data, y0, loss_fn, _ = _resolve(
        ensemble,
        data,
        p0=p0,
        y0=y0,
        loss_fn=loss_fn,
        protocol=None,
        as_deepcopy=as_deepcopy,
    )
    return _fit_ensemble(
        _steady_state,
        ensemble,
        p0=p0,
        data=data,
        y0=y0,
        runner=runner,
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
        minimizer=minimizer,
        residual_fn=residual_fn,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        as_deepcopy=as_deepcopy,
        callback=callback,
        parallel=parallel,
        timeout=timeout,
    )


def ensemble_time_course[M: KineticModelBuilder | OdeModelBuilder](
    ensemble: Sequence[M],
    *,
    p0: dict[str, float],
    data: pd.DataFrame | Condition,
    minimizer: MinimizerProtocol,
    y0: dict[str, float] | None = None,
    residual_fn: FitResidual = time_course_residual,
    runner: DynamicRunner[M, Any] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> EnsembleFit[M]:
    """Fit model parameters to time course of experimental data over a carousel.

    Time points are taken from the data.

    Examples
    --------
        >>> fit.ensemble_steady_state(
        ...     [
        ...         model1,
        ...         model2,
        ...     ],
        ...     data=res.iloc[-1],
        ...     p0={"k1": 1.038, "k2": 1.87, "k3": 1.093},
        ...     minimizer=fit.LocalScipyMinimizer(tol=1e-6),
        ... )

    Parameters
    ----------
    ensemble
        Model ensemble to fit
    p0
        Initial parameter guesses as {parameter_name: value}
    data
        Experimental data, or a `fit.Condition` whose y0, protocol,
        parameters (set in every member) and noise (`GaussianNll(noise)`
        loss) apply. With a scenario, each member is fitted to the
        scenario's run (its root edits on a copy), with the scenario's own
        residual (no `residual_fn`, `y0` or `protocol`); the fit's model is
        the unedited member with the condition's parameters and the
        fitted values
    y0
        Initial conditions as {species_name: value}
    minimizer
        Function to minimize fitting error
    residual_fn
        Function to calculate fitting error
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to the default runner of the model builder.
    loss_fn
        Loss function to use for residual calculation
    postprocess_fn
        Function applied to the combined simulation result before the loss is
        calculated, e.g. to compute quantities derived from the whole time
        series. Its output has to contain the data columns.
    time_points_per_step
        Number of time points per step in the protocol
    bounds
        Mapping of bounds per parameter
    prior
        Prior per fitted parameter (`mxlpy.distributions`), whose negative log
        densities are added to the loss (maximum a posteriori with a
        `GaussianNll` loss, regularisation with others). Parameters without
        one are unpenalised. Same mapping as for `mcmc`
    penalty
        Further penalties added to the loss, see `mxlpy.fit.Penalty`, e.g.
        `PriorPenalty(prior, weight=...)` to weight priors against a
        heuristic loss
    as_deepcopy
        Whether to copy the model to avoid overwriting the state
    parallel
        Whether to run the fits in parallel (default: True).
    timeout
        Timeout in seconds for each parallel worker
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every member's fit, whose `start` is the member's index, see
        `mxlpy.fit.callbacks`. Has to be picklable with `parallel=True`

    Returns
    -------
        Ensemble fit object

    """
    _check_kind(data, prefix="ensemble", kind="timeCourse")
    if (
        condition := _scenario_condition(
            data,
            kind="timeCourse",
            p0=p0,
            residual_fn=residual_fn,
            y0=y0,
            protocol=None,
        )
    ) is not None:
        return _fit_ensemble(
            _scenario_fit,
            ensemble,
            condition=condition,
            p0=p0,
            minimizer=minimizer,
            runner=runner,
            loss_fn=loss_fn,
            postprocess_fn=postprocess_fn,
            bounds=bounds,
            prior=prior,
            penalty=penalty,
            as_deepcopy=as_deepcopy,
            callback=callback,
            parallel=parallel,
            timeout=timeout,
        )
    ensemble, data, y0, loss_fn, _ = _resolve(
        ensemble,
        data,
        p0=p0,
        y0=y0,
        loss_fn=loss_fn,
        protocol=None,
        as_deepcopy=as_deepcopy,
    )
    return _fit_ensemble(
        time_course,
        ensemble,
        p0=p0,
        data=data,
        y0=y0,
        runner=runner,
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
        minimizer=minimizer,
        residual_fn=residual_fn,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        as_deepcopy=as_deepcopy,
        callback=callback,
        parallel=parallel,
        timeout=timeout,
    )


def ensemble_protocol_time_course[M: KineticModelBuilder | OdeModelBuilder](
    ensemble: Sequence[M],
    *,
    p0: dict[str, float],
    data: pd.DataFrame | Condition,
    minimizer: MinimizerProtocol,
    protocol: pd.DataFrame | None = None,
    y0: dict[str, float] | None = None,
    residual_fn: FitResidual = protocol_time_course_residual,
    runner: DynamicRunner[M, Any] | None = None,
    loss_fn: LossFn = losses.rmse,
    postprocess_fn: PostprocessFn | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    as_deepcopy: bool = True,
    parallel: bool = True,
    timeout: float | None = None,
    callback: Callback | None = None,
) -> EnsembleFit[M]:
    """Fit model parameters to time course of experimental data over a protocol.

    Time points of protocol time course are taken from the data.

    Examples
    --------
        >>> fit.ensemble_protocol_time_course(
        ...     [
        ...         model_fn(),
        ...         model_fn(),
        ...     ],
        ...     data=res_protocol,
        ...     protocol=protocol,
        ...     p0={"k2": 1.87, "k3": 1.093},  # note that k1 is given by the protocol
        ...     minimizer=fit.LocalScipyMinimizer(tol=1e-6),
        ... )

    Parameters
    ----------
    ensemble
        Model ensemble: value}
    p0
        initial parameter guess
    data
        Experimental time course data, or a `fit.Condition`, see
        `ensemble_steady_state` (a scenario has to record a protocol)
    protocol
        Experimental protocol, unless the condition has one (or a scenario)
    y0
        Initial conditions as {species_name: value}
    minimizer
        Function to minimize fitting error
    residual_fn
        Function to calculate fitting error
    runner
        How the model is simulated, see `mxlpy.runners`.
        Defaults to the default runner of the model builder.
    loss_fn
        Loss function to use for residual calculation
    postprocess_fn
        Function applied to the combined simulation result before the loss is
        calculated, e.g. to compute quantities derived from the whole time
        series. Its output has to contain the data columns.
    time_points_per_step
        Number of time points per step in the protocol
    bounds
        Mapping of bounds per parameter
    prior
        Prior per fitted parameter (`mxlpy.distributions`), whose negative log
        densities are added to the loss (maximum a posteriori with a
        `GaussianNll` loss, regularisation with others). Parameters without
        one are unpenalised. Same mapping as for `mcmc`
    penalty
        Further penalties added to the loss, see `mxlpy.fit.Penalty`, e.g.
        `PriorPenalty(prior, weight=...)` to weight priors against a
        heuristic loss
    as_deepcopy
        Whether to copy the model to avoid overwriting the state
    parallel
        Whether to run the fits in parallel (default: True).
    timeout
        Timeout in seconds for each parallel worker
    callback
        Called with a `FitEvent` after every evaluation and at the end of
        every member's fit, whose `start` is the member's index, see
        `mxlpy.fit.callbacks`. Has to be picklable with `parallel=True`

    Returns
    -------
        Ensemble fit object

    """
    _check_kind(data, prefix="ensemble", kind="protocol")
    if (
        condition := _scenario_condition(
            data,
            kind="protocol",
            p0=p0,
            residual_fn=residual_fn,
            y0=y0,
            protocol=protocol,
        )
    ) is not None:
        return _fit_ensemble(
            _scenario_fit,
            ensemble,
            condition=condition,
            p0=p0,
            minimizer=minimizer,
            runner=runner,
            loss_fn=loss_fn,
            postprocess_fn=postprocess_fn,
            bounds=bounds,
            prior=prior,
            penalty=penalty,
            as_deepcopy=as_deepcopy,
            callback=callback,
            parallel=parallel,
            timeout=timeout,
        )
    ensemble, data, y0, loss_fn, protocol = _resolve(
        ensemble,
        data,
        p0=p0,
        y0=y0,
        loss_fn=loss_fn,
        protocol=protocol,
        as_deepcopy=as_deepcopy,
    )
    if protocol is None:
        msg = "Pass a protocol, or a condition with one"
        raise ValueError(msg)
    protocol = _normalise_protocol_index(protocol)
    return _fit_ensemble(
        protocol_time_course,
        ensemble,
        p0=p0,
        data=data,
        protocol=protocol,
        y0=y0,
        runner=runner,
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
        minimizer=minimizer,
        residual_fn=residual_fn,
        bounds=bounds,
        prior=prior,
        penalty=penalty,
        as_deepcopy=as_deepcopy,
        callback=callback,
        parallel=parallel,
        timeout=timeout,
    )
