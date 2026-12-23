# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The steps of the fitting lab.

Every step module has `run(state) -> StepResult`, a pure function of the
results and decisions of the steps before, and `apply(current, result,
decision, state) -> Current`, which hands the model, data and estimates on
to the next step according to the gate's decision. A step with gate
options computed on request (`ON_REQUEST`, e.g. 2D profiles; or only drawn,
like the parameters of the corner plot) lists them, and to compute them has
`pending(result, decision, config)` and `extend(result, decision, state,
save)`, which computes them into new results of the step; they don't
change what later steps start from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import diagnose, experiment, fit, identifiability, parameters, setup, uncertainty

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.lab._core import Current, LabConfig, LabState, StepResult

__all__ = ["RUNNERS", "apply", "extend", "on_request", "pending"]

_MODULES = {
    "setup": setup,
    "parameters": parameters,
    "fit": fit,
    "diagnose": diagnose,
    "identifiability": identifiability,
    "uncertainty": uncertainty,
    "experiment": experiment,
}

RUNNERS: dict[str, Callable[[LabState], StepResult]] = {
    k: m.run for k, m in _MODULES.items()
}


def apply(
    step: str,
    current: Current | None,
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
) -> Current:
    """The model, data and estimates after a step's gate."""
    if result.skipped:
        if current is None:
            msg = f"Step {step!r} can't be skipped"
            raise RuntimeError(msg)
        return current
    return _MODULES[step].apply(current, result, decision, state)


def on_request(step: str) -> tuple[str, ...]:
    """Gate options of a step computed on request or only drawn: later steps ignore them."""
    return getattr(_MODULES[step], "ON_REQUEST", ())


def pending(
    step: str, result: StepResult, decision: dict[str, Any], config: LabConfig
) -> bool:
    """Whether the decision requests results the step hasn't computed yet."""
    fn = getattr(_MODULES[step], "pending", None)
    return fn is not None and not result.skipped and bool(fn(result, decision, config))


def extend(
    step: str,
    result: StepResult,
    decision: dict[str, Any],
    state: LabState,
    save: Callable[[StepResult], None],
) -> None:
    """Compute what the decision requests; `save` gets every new result."""
    _MODULES[step].extend(result, decision, state, save)
