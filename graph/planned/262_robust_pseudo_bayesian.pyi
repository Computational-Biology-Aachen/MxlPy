"""Robust / pseudo-Bayesian criteria over parameter uncertainty.

Module: mxlpy.design
Issue: 262
Title: oed_robust_pseudo_bayesian
Blocked-by: 260
"""

from typing import Literal

import pandas as pd

from mxlpy import design, fit, identify

class Expected(design.DesignCriterion):
    """Average or bound any criterion over parameter samples (MCMC, SMC, ensembles, sigma points).

    Requires: posterior_samples
    Provides: expected_criterion
    """

    criterion: design.DesignCriterion
    aggregate: Literal["mean", "mean_log"] | float
    """Default "mean_log"; a float is a quantile over samples (0.0 = worst case)."""

    def score(
        self, info: design.CandidateInformation, allocation: design.Allocation
    ) -> float: ...

class SigmaPoints(fit.Posterior):
    """2p+1 weighted parameter samples from a FIM or covariance (log scale).

    Requires: fisher_information
    """

    def __init__(
        self, fim: identify.FisherInformation | pd.DataFrame, *, kappa: float = 0.0
    ) -> None: ...
    def samples(self) -> pd.DataFrame: ...
    def weights(self) -> pd.Series: ...
