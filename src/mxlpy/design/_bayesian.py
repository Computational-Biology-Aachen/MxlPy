# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Bayesian OED: nested-MC EIG, model-index EIG and predictive divergence (#266)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from mxlpy._planned import planned, todo
from mxlpy.design._discrimination import DiscriminationCriterion

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.fit._problem import Prediction
    from mxlpy.types import Array

__all__ = ["Eig", "ModelEig", "PredictiveDivergence"]


@planned(266)
@dataclass(kw_only=True)
class Eig:
    """Expected information gain about parameters (or a target prediction), nested MC with sample reuse.

    The parameter samples of the design (`parameters=`, e.g. an `SmcResult`)
    are the prior; outcomes are simulated with the design's noise.

    Parameters
    ----------
    estimator
        `"nmc"`: nested Monte Carlo (Ryan 2003), `"laplace_is"`: inner
        importance sampling from the Laplace approximation of each outer draw
    n_outer, n_inner
        Outer (outcome) and inner (marginal likelihood) sample sizes
    reuse
        Reuse the outer samples as inner samples (Huan & Marzouk)
    target
        Goal-oriented EIG about target predictions instead of parameters
    seed
        Seed of the common random numbers

    """

    estimator: Literal["nmc", "laplace_is"] = "nmc"
    n_outer: int = 500
    n_inner: int = 500
    reuse: bool = True
    target: Prediction | Sequence[Prediction] | None = None
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=True, init=False, repr=False)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """EIG estimate in nats."""
        todo(266, self.score_se(info, allocation)[0])

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """EIG estimate and its Monte Carlo standard error."""
        rng = np.random.default_rng(self.seed)
        if self.estimator == "laplace_is":
            todo(266, _laplace_is_eig(self, info, allocation, rng))
        todo(266, _nmc_eig(self, info, allocation, rng))


@planned(266)
@dataclass(kw_only=True)
class ModelEig(DiscriminationCriterion):
    """Mutual information between the next outcome and the model index.

    Model probabilities come from `info.model_weights`
    (`batch(model_weights=...)`, e.g. `select.posterior_probabilities`); each
    model's parameter samples give its predictive distribution.
    """

    n_outer: int = 500
    seed: int | None = None
    uses_samples: bool = field(default=True, init=False, repr=False)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Mutual information estimate in nats."""
        todo(266, self.score_se(info, allocation)[0])

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Estimate and Monte Carlo standard error."""
        rng = np.random.default_rng(self.seed)
        todo(266, _model_mutual_information(self, info, allocation, rng))


@planned(266)
@dataclass(kw_only=True)
class PredictiveDivergence(DiscriminationCriterion):
    """k-NN Jensen-Shannon divergence of posterior predictives (Vanlier 2014)."""

    k: int = 5
    metric: Literal["js"] = "js"
    seed: int | None = None
    uses_samples: bool = field(default=True, init=False, repr=False)

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """JS divergence of the predictive samples of models `a` and `b`."""
        rng = np.random.default_rng(self.seed)
        todo(
            266,
            _knn_js_divergence(
                _predictive_samples(info, allocation, a, rng),
                _predictive_samples(info, allocation, b, rng),
                k=self.k,
            ),
        )

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Weighted divergence and its bootstrap standard error."""
        todo(266, self.score(info, allocation))


def _nmc_eig(
    criterion: Eig,
    info: CandidateInformation,
    allocation: Allocation,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Nested Monte Carlo EIG (optionally reusing outer samples as inner ones)."""
    preds = info.predictions()
    todo(266, criterion, preds, allocation, rng)


def _laplace_is_eig(
    criterion: Eig,
    info: CandidateInformation,
    allocation: Allocation,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """EIG with Laplace importance sampling of the inner expectation."""
    fim = info.fisher(allocation)
    todo(266, criterion, fim, rng)


def _model_mutual_information(
    criterion: ModelEig,
    info: CandidateInformation,
    allocation: Allocation,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """I(y; m) by Monte Carlo over the model mixture of predictives."""
    samples = {m: _predictive_samples(info, allocation, m, rng) for m in info.models}
    todo(266, criterion, samples, info.model_weights)


def _predictive_samples(
    info: CandidateInformation,
    allocation: Allocation,
    model_name: str,
    rng: np.random.Generator,
) -> Array:
    """Noisy outcomes of the allocation over the weighted samples of one model."""
    todo(266, info.predictions(model_name), allocation, rng)


def _knn_js_divergence(a: Array, b: Array, *, k: int) -> float:
    """k-nearest-neighbour estimate of the Jensen-Shannon divergence of two sample sets."""
    todo(266, a, b, k)
