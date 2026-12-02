# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Residual functions used for the different fittting approaches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.runners import DynamicRunner
from mxlpy.simulation import Evaluation, _align_time, _simulation_times
from mxlpy.types import cast

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mxlpy.fit.abstract import _Settings
    from mxlpy.types import Result

__all__ = [
    "protocol_time_course_residual",
    "scenario_residual",
    "steady_state_residual",
    "time_course_residual",
]


def _apply_updates(updates: dict[str, float], settings: _Settings[Any]) -> None:
    model = settings.model
    model.update_addressable({p: updates[p] for p in settings.p_names})
    if isinstance(model, SteadyStateModelBuilder):
        return
    if (y0 := settings.y0) is not None:
        model.update_variables(y0)
    for p in settings.v_names:
        model.update_variable(p, updates[p])


def predicted(result: Any, names: Iterable[str]) -> pd.DataFrame:
    """Simulated values to compare with data.

    Variables, fluxes and term contributions, plus the derived values among
    `names` (only computed if the data has some).
    """
    prediction = result.get_combined(include_terms=True)
    if missing := [n for n in names if n not in prediction.columns]:
        if isinstance(result, Evaluation):
            return prediction
        args = result.get_args(include_derived_parameters=True)
        if extra := [n for n in missing if n in args.columns]:
            prediction = pd.concat([prediction, args.loc[:, extra]], axis=1)
    return prediction


def _loss(settings: _Settings[Any], res: Result[Any], names: list[str]) -> float:
    match val := res.value:
        case Exception():
            return cast(float, np.inf)
        case _:
            prediction = predicted(val, names)
            if (postprocess := settings.postprocess_fn) is not None:
                prediction = postprocess(prediction)
            if isinstance(settings.data, pd.DataFrame):
                prediction = _align_time(prediction, settings.data.index)
            return settings.loss(prediction.loc[:, names])


def steady_state_residual(
    updates: dict[str, float],
    settings: _Settings[Any],
) -> float:
    """Calculate residual error between model steady state and experimental data.

    Parameters
    ----------
    updates
        Parameter and variable updates as {name: value}.
    settings
        Internal fit settings containing model, data, and configuration.

    Returns
    -------
    float
        Residual error, or inf if simulation fails.

    """
    _apply_updates(updates, settings)
    return _loss(
        settings,
        settings.runner.steady_state(settings.model),
        cast(list, settings.data.index),
    )


def time_course_residual(
    updates: dict[str, float],
    settings: _Settings[Any],
) -> float:
    """Calculate residual error between model time course and experimental data.

    Parameters
    ----------
    updates
        Parameter and variable updates as {name: value}.
    settings
        Internal fit settings containing model, data, and configuration.

    Returns
    -------
    float
        Residual error, or inf if simulation fails.

    """
    _apply_updates(updates, settings)
    runner = cast(DynamicRunner[Any, Any], settings.runner)
    return _loss(
        settings,
        runner.time_course(settings.model, _simulation_times(settings.data.index)),
        cast(list, settings.data.columns),
    )


def protocol_time_course_residual(
    updates: dict[str, float],
    settings: _Settings[Any],
) -> float:
    """Calculate residual error between model protocol time course and experimental data.

    Parameters
    ----------
    updates
        Parameter and variable updates as {name: value}.
    settings
        Internal fit settings containing model, data, and configuration.

    Returns
    -------
    float
        Residual error, or inf if simulation fails.

    """
    if (protocol := settings.protocol) is None:
        msg = "protocol_time_course_residual requires a protocol but settings.protocol is None - set settings.protocol to a DataFrame before fitting"
        raise ValueError(msg)

    _apply_updates(updates, settings)
    runner = cast(DynamicRunner[Any, Any], settings.runner)
    return _loss(
        settings,
        runner.protocol_time_course(
            settings.model, protocol, _simulation_times(settings.data.index)
        ),
        cast(list, settings.data.columns),
    )


def scenario_residual(
    updates: dict[str, float],
    settings: _Settings[Any],
) -> float:
    """Residual error between a condition's scenario run and its data.

    Parameters
    ----------
    updates
        Parameter and variable updates as {name: value}.
    settings
        Internal fit settings with the condition's scenario.

    Returns
    -------
    float
        Residual error, or inf if simulation fails.

    """
    from mxlpy.analysis import _conditions  # noqa: PLC0415

    if (scenario := settings.scenario) is None:
        msg = "scenario_residual requires settings.scenario"
        raise ValueError(msg)
    _apply_updates(updates, settings)
    data = settings.data
    times = None if isinstance(data, pd.Series) else _simulation_times(data.index)
    return _loss(
        settings,
        _conditions.simulate(settings.model, scenario, times, settings.runner),
        cast(list, data.index if isinstance(data, pd.Series) else data.columns),
    )
