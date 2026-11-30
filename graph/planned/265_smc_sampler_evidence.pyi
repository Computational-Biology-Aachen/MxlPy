"""Likelihood-tempered SMC with evidence, data-tempered updates and model probabilities.

Module: mxlpy.fit
Issue: 265
Title: smc_sampler_evidence
Blocked-by: 259, 260
"""

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from mxlpy import fit
from mxlpy.distributions import Prior
from mxlpy.fit import McmcSampler, NoiseLike
from mxlpy.fit.abstract import PostprocessFn
from mxlpy.types import AnyModel, Result

class SmcResult(fit.Posterior):
    """Particles of a tempered SMC run with the log evidence.

    Provides: model_evidence, sequential_update
    """

    log_evidence: float
    log_evidence_se: float
    ess: pd.Series
    temperatures: pd.Series

    def update(
        self, condition: fit.Condition | Sequence[fit.Condition]
    ) -> Result[SmcResult]:
        """Add experiments by data tempering; evidence increment = their joint predictive likelihood.

        Calls: fit._mcmc.AdaptiveMetropolis
        """

    def samples(self) -> pd.DataFrame: ...
    def weights(self) -> pd.Series: ...
    def credible_intervals(self, level: float = 0.95) -> pd.DataFrame: ...

def smc(
    model: AnyModel,
    data: fit.Data,
    *,
    prior: Mapping[str, Prior],
    noise: NoiseLike | None = None,
    n_particles: int = 2000,
    sampler: McmcSampler | None = None,
    y0: dict[str, float] | None = None,
    protocol: pd.DataFrame | None = None,
    runner: Any | None = None,
    postprocess_fn: PostprocessFn | None = None,
    seed: int | None = None,
    parallel: bool = True,
    max_workers: int | None = None,
    timeout: float | None = None,
) -> Result[SmcResult]:
    """Likelihood-tempered SMC; mirrors `fit.mcmc` (default sampler: AdaptiveMetropolis scaled by the particle covariance).

    Calls: fit._mcmc.AdaptiveMetropolis, parallel.parallelise
    Requires: noise_model, multi_condition_fit, parallel_map
    Provides: posterior_samples, model_evidence
    """

def posterior_probabilities(
    posteriors: Mapping[str, SmcResult],
    *,
    model_prior: Mapping[str, float] | None = None,
) -> pd.Series:
    """Posterior model probabilities from SMC evidences.

    Module: mxlpy.select
    Requires: model_evidence
    Provides: posterior_model_probabilities
    """

def log_bayes_factor(a: SmcResult, b: SmcResult) -> float:
    """Log Bayes factor log(Z_a / Z_b) of two models.

    Module: mxlpy.select
    Requires: model_evidence
    """
