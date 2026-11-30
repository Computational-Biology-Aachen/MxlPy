"""Model adequacy / Markov check with a library of augmented-ODE corrections.

Module: mxlpy.select
Issue: 267
Title: model_adequacy_markov_check
Blocked-by: 229, 257
"""

from collections.abc import Mapping
from typing import Literal

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mxlpy import fit
from mxlpy.fit import NoiseLike
from mxlpy.types import DynamicModel

class CorrectionLibrary:
    """Correction types to test: additive per state, relative per reaction, k hidden states, chain-trick delay."""

    additive: list[str]
    relative: list[str]
    hidden_states: list[int]
    delay: bool

class Adequacy:
    """Result of the adequacy check."""

    triggered: pd.Series
    table: pd.DataFrame
    best: str

    def correction(self, name: str) -> pd.DataFrame:
        """The learned correction over time / vs states."""

    def model(self, name: str) -> tuple[DynamicModel, fit.Fit]:
        """The augmented model with its fitted weights (input of #268 / #269 designs)."""

    def weights(self, name: str) -> list[str]:
        """Addressable weight names of one correction (`wrt` of correction designs)."""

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
    """Residual triggers → corrections ranked by held-out NLL + bootstrap LRT.

    Calls: _terms.TermsMixin.add_term, _hidden_states.HiddenStatesMixin.add_hidden_states, fit.augmented_time_course, fit.check_residuals, fit.chi2_test, fit.estimate_sigma, identify.profile_likelihood
    Requires: augmented_ode, residual_diagnostics, multi_condition_fit, profile_likelihood, noise_model
    Provides: model_adequacy
    """

def plot_adequacy(adequacy: Adequacy) -> tuple[Figure, Axes]:
    """Triggers, correction ranking and the best correction.

    Module: mxlpy.plot
    Name: adequacy
    """
