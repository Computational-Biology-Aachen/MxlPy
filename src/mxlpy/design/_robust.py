# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Robust / pseudo-Bayesian criteria over parameter uncertainty (#262)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from mxlpy._planned import planned, todo
from mxlpy.identify import FisherInformation

if TYPE_CHECKING:
    import pandas as pd

    from mxlpy.design._criteria import DesignCriterion, Requirement
    from mxlpy.design._information import Allocation, CandidateInformation

__all__ = ["Expected", "SigmaPoints"]


@planned(262)
@dataclass(kw_only=True)
class Expected:
    """Average or bound any criterion over parameter samples (MCMC, SMC, ensembles, sigma points).

    Also wraps discrimination criteria (expectation over every model's
    samples). The Laplace EIG is `DOptimal` with prior information.

    Parameters
    ----------
    criterion
        The criterion evaluated at every parameter sample
    aggregate
        `"mean_log"` (default): weighted mean of log values (log-mean for
        D-optimality, robust to scale), `"mean"`: weighted mean, a float: that
        quantile over the samples (0.0: the worst case)

    """

    criterion: DesignCriterion
    aggregate: Literal["mean", "mean_log"] | float = "mean_log"

    @property
    def requires(self) -> frozenset[Requirement]:
        """The wrapped criterion's requirements."""
        return self.criterion.requires

    @property
    def uses_samples(self) -> bool:
        """Always True: the criterion runs over the parameter samples."""
        return True

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Aggregate of the wrapped criterion over the weighted samples.

        With several models (discrimination criteria) the samples are drawn
        jointly: sample i of every model, weighted by the product of their
        sample weights.
        """
        n = min(len(info.parameters(m)) for m in info.models)
        values = [
            self.criterion.score(_at_sample(info, i), allocation) for i in range(n)
        ]
        weights = np.prod(
            [info.sample_weights[m].to_numpy()[:n] for m in info.models], axis=0
        )
        todo(262, _aggregate(np.asarray(values), weights, self.aggregate))


@planned(262)
class SigmaPoints:
    """2p+1 weighted parameter samples from a FIM or covariance (log scale).

    Implements `fit.Posterior`, so it can be passed as `parameters=` of every
    design function (unscented transform, Schenkendorf 2009).

    Parameters
    ----------
    fim
        Fisher information (its covariance, centred at its parameters) or a
        covariance matrix
    parameters
        Centre of the points; required with a covariance matrix, defaults
        to `fim.parameters` for a `FisherInformation`
    kappa
        Spread parameter of the unscented transform

    """

    def __init__(
        self,
        fim: FisherInformation | pd.DataFrame,
        *,
        parameters: pd.Series | None = None,
        kappa: float = 0.0,
    ) -> None:
        """Sigma points around the estimate of `fim`."""
        if isinstance(fim, FisherInformation):
            cov, centre = fim.covariance, fim.parameters
        else:
            cov, centre = fim, parameters
        self.kappa = kappa
        self._covariance = cov
        self._centre = centre
        todo(262, cov, centre, kappa)

    def samples(self) -> pd.DataFrame:
        """The 2p+1 points (rows) in natural units."""
        todo(262, self._centre, self._covariance)

    def weights(self) -> pd.Series:
        """Unscented-transform weights, summing to 1."""
        todo(262, self.kappa)


def _at_sample(info: CandidateInformation, sample: int) -> CandidateInformation:
    """A view of `info` restricted to one parameter sample per model (shares the cache)."""
    todo(262, info, sample)


def _aggregate(
    values: np.ndarray,
    weights: np.ndarray,
    aggregate: Literal["mean", "mean_log"] | float,
) -> float:
    """Weighted mean, mean of logs or weighted quantile of criterion values."""
    todo(262, values, weights, aggregate)
