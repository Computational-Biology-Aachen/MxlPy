"""Frequentist model-discrimination designs.

Module: mxlpy.design
Issue: 261
Title: oed_discrimination_frequentist
Blocked-by: 260
"""

from collections.abc import Mapping, Sequence

from mxlpy import (
    design,
    fit,
    select,
)
from mxlpy.fit import NoiseLike
from mxlpy.types import AnyModel

class DiscriminationCriterion(design.DesignCriterion):
    """Scores how well an allocation separates rival models (weighted by model weights).

    Requires: model_weights
    Provides: discrimination_design
    """

    def score(
        self, info: design.CandidateInformation, allocation: design.Allocation
    ) -> float: ...

class HunterReiner(DiscriminationCriterion):
    """Sum of squared prediction differences between rivals."""

class BoxHill(DiscriminationCriterion):
    """Expected entropy change of the model probabilities."""

class BuzziFerraris(DiscriminationCriterion):
    """Prediction differences relative to their covariances (default)."""

class KullbackLeibler(DiscriminationCriterion):
    """Pairwise Gaussian KL divergence including variance terms."""

class RobustMaxMin(DiscriminationCriterion):
    """Worst case over each model's likelihood confidence region (Stegmaier 2013).

    Holds the data for the constrained refits (like the profile criteria).

    Calls: fit._problem._Problem.fit_constrained
    Requires: constrained_fit
    """

    data: fit.Data
    alpha: float

def discriminate(
    models: Mapping[str, tuple[AnyModel, fit.Fit]] | select.Selection,
    candidates: Sequence[design.Candidate],
    *,
    criterion: design.DesignCriterion | None = None,
    model_weights: Mapping[str, float] | None = None,
    noise: NoiseLike | None = None,
    scheduled: Sequence[design.Candidate] | design.Design | None = None,
    budget: float | None = None,
) -> design.Design:
    """Next experiment that best separates rival models (`batch(k=1)`, `BuzziFerraris` default).

    Calls: design.batch
    Requires: model_weights, data_free_prediction_rows
    Provides: discrimination_design
    """
