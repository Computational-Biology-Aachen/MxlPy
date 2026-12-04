# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Bayesian model comparison from SMC evidences (#265)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from mxlpy._planned import todo

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mxlpy.fit._smc import SmcResult

__all__ = ["log_bayes_factor", "posterior_probabilities"]


def posterior_probabilities(
    posteriors: Mapping[str, SmcResult],
    *,
    model_prior: Mapping[str, float] | None = None,
) -> pd.Series:
    """Posterior model probabilities from SMC evidences.

    Parameters
    ----------
    posteriors
        SMC result per model (same data)
    model_prior
        Prior model probabilities (default uniform)

    Returns
    -------
        Probability per model, summing to 1 (`model_weights=` of designs)

    """
    log_z = pd.Series({k: p.log_evidence for k, p in posteriors.items()})
    todo(265, log_z, model_prior)


def log_bayes_factor(a: SmcResult, b: SmcResult) -> float:
    """Log Bayes factor log(Z_a / Z_b) of two models fitted to the same data."""
    todo(265, a.log_evidence - b.log_evidence)
