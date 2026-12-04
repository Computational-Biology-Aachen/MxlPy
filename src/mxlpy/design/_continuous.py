# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Continuous designs: sampling times, input-function parameters and initial values (#270).

#270 also widens the `Candidate` fields by `design.Free` (`times`, `y0` and
`parameters` values, protocol cells) and makes `information` / `batch` raise
on candidates that still contain one (`_require_fixed`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mxlpy._planned import todo
from mxlpy.design._candidate import Candidate
from mxlpy.design._information import Allocation, information
from mxlpy.fit._problem import start_values
from mxlpy.forward_sensitivities import time_course

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from mxlpy import fit
    from mxlpy.design._criteria import DesignCriterion
    from mxlpy.design._free import Free
    from mxlpy.design._select import Design
    from mxlpy.types import Array, DynamicModel

__all__ = ["optimise"]


def optimise(
    model: DynamicModel,
    parameters: Mapping[str, float] | fit.Fit,
    candidate: Candidate | Sequence[Candidate],
    *,
    criterion: DesignCriterion,
    n_starts: int = 8,
    seed: int | None = None,
    optimiser: str = "lbfgsb",
    n_steps: int | None = None,
) -> Design:
    """Multistart local optimisation of the design variables (`design.Free` fields).

    Exact gradients w.r.t. sampling times come from the sensitivity RHS
    (dS/dt = J S + ∂f/∂θ); inputs / y0 use finite differences over the design
    variables (second-order or adjoint-of-sensitivity gradients are a later
    follow-up). `Design.candidates` are the distinct local optima (ranked),
    `Design.history` the criterion per iteration and start.

    Parameters
    ----------
    model
        The model
    parameters
        Parameter values (local design; wrap the criterion in `Expected` with
        samples via `information` for robust designs)
    candidate
        Candidate(s) with `design.Free` fields
    criterion
        Design criterion (larger is better)
    n_starts
        Random starts within the bounds
    seed
        Seed of the starts
    optimiser
        Local optimiser (scipy name)
    n_steps
        Maximum iterations per start

    """
    candidates = [candidate] if isinstance(candidate, Candidate) else list(candidate)
    variables = [_free_variables(c) for c in candidates]
    rng = np.random.default_rng(seed)
    starts = _multistart(variables, n_starts, rng)
    runs = [
        _local_optimum(
            model,
            parameters,
            candidates,
            x0,
            criterion=criterion,
            optimiser=optimiser,
            n_steps=n_steps,
        )
        for x0 in starts
    ]
    todo(270, runs)


def _free_variables(candidate: Candidate) -> list[tuple[str, Free]]:
    """(field path, free variable) of a candidate, e.g. `("y0.S", Free(...))`."""
    todo(270, candidate)


def _with_values(candidate: Candidate, values: Array) -> Candidate:
    """The candidate with its free variables set to `values` (a fixed candidate)."""
    todo(270, candidate, values)


def _multistart(
    variables: list[list[tuple[str, Free]]], n_starts: int, rng: np.random.Generator
) -> list[Array]:
    """Latin-hypercube starts within the bounds (respecting `min_spacing` of times)."""
    todo(270, variables, n_starts, rng)


def _objective(
    model: DynamicModel,
    parameters: Mapping[str, float] | fit.Fit,
    candidates: list[Candidate],
    x: Array,
    *,
    criterion: DesignCriterion,
) -> tuple[float, Array]:
    """Criterion and its gradient w.r.t. the design variables."""
    fixed = [_with_values(c, x) for c in candidates]
    info = information(model, parameters, fixed)
    value = criterion.score(info, Allocation.whole(fixed))
    todo(
        270,
        value,
        _time_gradient(model, parameters, fixed, criterion),
        _fd_gradient(model, parameters, candidates, x, criterion=criterion),
    )


def _time_gradient(
    model: DynamicModel,
    parameters: Mapping[str, float] | fit.Fit,
    candidates: list[Candidate],
    criterion: DesignCriterion,
) -> Array:
    """Exact criterion gradient w.r.t. sampling times from the sensitivity RHS."""
    sens = time_course(model, list(candidates[0].times), list(start_values(parameters)))
    todo(270, sens, criterion)


def _fd_gradient(
    model: DynamicModel,
    parameters: Mapping[str, float] | fit.Fit,
    candidates: list[Candidate],
    x: Array,
    *,
    criterion: DesignCriterion,
) -> Array:
    """Central finite differences over the input / y0 design variables."""
    todo(270, model, parameters, candidates, x, criterion)


def _local_optimum(
    model: DynamicModel,
    parameters: Mapping[str, float] | fit.Fit,
    candidates: list[Candidate],
    x0: Array,
    *,
    criterion: DesignCriterion,
    optimiser: str,
    n_steps: int | None,
) -> tuple[Array, float, pd.DataFrame]:
    """One local optimisation: optimum, criterion and history."""
    value, grad = _objective(model, parameters, candidates, x0, criterion=criterion)
    todo(270, value, grad, optimiser, n_steps)
