"""Bayesian OED: nested-MC EIG, model-index EIG and predictive divergence.

Module: mxlpy.design
Issue: 266
Title: oed_bayesian_eig
Blocked-by: 260, 261, 265
"""

from collections.abc import Sequence
from typing import Literal

from mxlpy import design, identify

class Eig(design.StochasticCriterion):
    """Expected information gain about parameters (or a target prediction), nested MC with sample reuse.

    Requires: posterior_samples, parallel_map
    Provides: eig_estimation
    """

    estimator: Literal["nmc", "laplace_is"]
    n_outer: int
    n_inner: int
    reuse: bool
    target: identify.Prediction | Sequence[identify.Prediction] | None

    def score(
        self, info: design.CandidateInformation, allocation: design.Allocation
    ) -> float: ...

class ModelEig(design.DiscriminationCriterion, design.StochasticCriterion):
    """Mutual information between the next outcome and the model index.

    Model probabilities come from `info.model_weights` (`batch(model_weights=...)`).

    Requires: posterior_model_probabilities, posterior_samples
    Provides: eig_estimation
    """

class PredictiveDivergence(design.DiscriminationCriterion, design.StochasticCriterion):
    """k-NN Jensen-Shannon divergence of posterior predictives (Vanlier 2014).

    Requires: posterior_samples
    """

    k: int
    metric: Literal["js"]
