# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Model adequacy / Markov check with a library of augmented-ODE corrections (#267)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from mxlpy import fit
from mxlpy._planned import planned, todo
from mxlpy.fit._problem import start_values

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from mxlpy.fit import AugmentedFit, NoiseLike
    from mxlpy.fit.diagnostics import GoodnessOfFit, ResidualCheck
    from mxlpy.identify import ProfileLikelihood
    from mxlpy.types import DynamicModel

__all__ = ["Adequacy", "CorrectionLibrary", "adequacy"]


@planned(267)
@dataclass(kw_only=True)
class CorrectionLibrary:
    """Correction types to test against the base model.

    Parameters
    ----------
    additive
        Variables that get an additive learned term (`add_term`)
    relative
        Reactions that get a relative (multiplicative) learned correction
    hidden_states
        Numbers of hidden states to try (`add_hidden_states`)
    delay
        Whether to try a chain-trick delay of the inputs

    """

    additive: list[str] = field(default_factory=list)
    relative: list[str] = field(default_factory=list)
    hidden_states: list[int] = field(default_factory=list)
    delay: bool = False

    def names(self) -> list[str]:
        """Names of all corrections (rows of `Adequacy.table`)."""
        todo(267, self)


@planned(267)
@dataclass(kw_only=True)
class Adequacy:
    """Result of the adequacy check.

    Attributes
    ----------
    triggered
        Residual triggers (whiteness, runs, χ²) and whether each fired
    table
        One row per correction: held-out NLL, effective dof, bootstrap LRT
        p-value, re-profiled mechanistic intervals
    best
        Name of the best correction (or `"base"` if none is needed)

    """

    triggered: pd.Series
    table: pd.DataFrame
    best: str
    _fits: dict[str, AugmentedFit] = field(repr=False)
    _models: dict[str, DynamicModel] = field(repr=False)
    _base: tuple[DynamicModel, dict[str, float]] = field(repr=False)
    _data: fit.Data = field(repr=False)

    def correction(self, name: str) -> pd.DataFrame:
        """The learned correction over time / vs states."""
        todo(267, self._fits[name].correction)

    def model(self, name: str) -> tuple[DynamicModel, fit.Fit]:
        """The augmented model with its fitted weights (input of #268 / #269 designs)."""
        f = self._fits[name]
        todo(267, f.model, f.best_pars, f.loss)

    def weights(self, name: str) -> list[str]:
        """Addressable weight names of one correction (`wrt` of correction designs)."""
        todo(267, self._models[name])


def adequacy(
    model: DynamicModel,
    data: fit.Data,
    parameters: Mapping[str, float] | fit.Fit,
    *,
    corrections: CorrectionLibrary,
    noise: NoiseLike | None = None,
    cv: Literal["leave_one_condition_out"] = "leave_one_condition_out",
    n_bootstrap: int = 200,
    seed: int | None = None,
) -> Adequacy:
    """Residual triggers, then corrections ranked by held-out NLL and a bootstrap LRT.

    Is the candidate mechanism adequate for the data at all? Structured
    residuals (whiteness / χ²) trigger fits of the corrections; each is
    scored by leave-one-condition-out cross-validation (augmented fits share
    one h(0) per scenario chain root, a held-out root group keeps its
    block `h0`), its effective degrees of freedom and a parametric
    bootstrap likelihood-ratio test, and the mechanistic parameters are
    re-profiled with the correction present.

    Parameters
    ----------
    model
        The mechanistic model
    data
        Data (or conditions) it was fitted to
    parameters
        Its fitted values
    corrections
        Correction library to test
    noise
        Measurement noise (default: estimated from the residuals)
    cv
        Cross-validation scheme
    n_bootstrap
        Parametric bootstrap replicates of the LRT
    seed
        Seed of the bootstrap

    """
    start = start_values(parameters)
    triggers = _triggers(model, data, start, noise)
    fits = {
        name: _augment(
            model, data, start, name=name, corrections=corrections, noise=noise
        )
        for name in corrections.names()
    }
    cv_scores = {
        name: _loco_cv(
            model,
            data,
            start,
            name=name,
            corrections=corrections,
            noise=noise,
            cv=cv,
        )
        for name in fits
    }
    rng = np.random.default_rng(seed)
    lrt = {
        name: _bootstrap_lrt(model, data, f, n_bootstrap, rng)
        for name, f in fits.items()
    }
    dof = {name: _effective_dof(f) for name, f in fits.items()}
    profiles = {name: _reprofile(f, data, start) for name, f in fits.items()}
    todo(267, triggers, cv_scores, lrt, dof, profiles, model, data)


def _triggers(
    model: DynamicModel,
    data: fit.Data,
    start: dict[str, float],
    noise: NoiseLike | None,
) -> tuple[ResidualCheck, GoodnessOfFit]:
    """Whiteness / runs check and χ² test of the base fit's residuals."""
    residuals = _standardised_residuals(model, data, start, noise)
    todo(
        267,
        fit.check_residuals(residuals),
        fit.chi2_test(residuals, n_parameters=len(start)),
    )


def _standardised_residuals(
    model: DynamicModel,
    data: fit.Data,
    start: dict[str, float],
    noise: NoiseLike | None,
) -> dict[str, pd.DataFrame]:
    """Residuals / sigma per condition (sigma estimated if `noise` is None)."""
    todo(267, model, data, start, noise)


def _augmented_model(
    model: DynamicModel, name: str, corrections: CorrectionLibrary
) -> DynamicModel:
    """The model with one correction of the library added (add_term / add_hidden_states)."""
    todo(267, model, name, corrections)


def _augment(
    model: DynamicModel,
    data: fit.Data,
    start: dict[str, float],
    *,
    name: str,
    corrections: CorrectionLibrary,
    noise: NoiseLike | None,
) -> AugmentedFit:
    """Fit of the base model plus one correction."""
    augmented = _augmented_model(model, name, corrections)
    todo(
        267,
        fit.augmented_time_course(
            augmented,
            data=_time_courses(data),
            p0=start,
            noise=1.0 if noise is None else noise,
        ).unwrap_or_err(),
    )


def _time_courses(data: fit.Data) -> dict[str, fit.Condition]:
    """The data as named time-course conditions (raises for steady-state data)."""
    todo(267, data)


def _loco_cv(
    model: DynamicModel,
    data: fit.Data,
    start: dict[str, float],
    *,
    name: str,
    corrections: CorrectionLibrary,
    noise: NoiseLike | None,
    cv: Literal["leave_one_condition_out"],
) -> float:
    """Held-out negative log-likelihood, leaving out one condition (root group) at a time."""
    todo(267, model, data, start, name, corrections, noise, cv)


def _bootstrap_lrt(
    model: DynamicModel,
    data: fit.Data,
    augmented: AugmentedFit,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> float:
    """Parametric bootstrap p-value of the LRT base vs corrected."""
    todo(267, model, data, augmented, n_bootstrap, rng)


def _effective_dof(augmented: AugmentedFit) -> float:
    """Effective degrees of freedom of the correction (trace of the hat matrix)."""
    todo(267, augmented)


def _reprofile(
    augmented: AugmentedFit, data: fit.Data, start: dict[str, float]
) -> ProfileLikelihood:
    """Profiles of the mechanistic parameters with the correction present."""
    from mxlpy.identify import profile_likelihood  # noqa: PLC0415

    todo(
        267,
        profile_likelihood(
            augmented.model, data, augmented.best_pars, names=list(start)
        ),
    )
