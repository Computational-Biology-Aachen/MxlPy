# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Bayesian model comparison from SMC evidences (#265).

References
----------
- Bayes factors: Kass & Raftery (1995). Bayes factors. J. Am. Stat. Assoc. 90(430).
  https://doi.org/10.1080/01621459.1995.10476572
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from scipy.special import logsumexp

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mxlpy.fit._smc import SmcResult

__all__ = ["log_bayes_factor", "posterior_probabilities"]


def _check_same_data(posteriors: Mapping[str, SmcResult]) -> None:
    """Raise unless all results were fitted to the same data (names and observed values).

    Evidences of different data aren't comparable.
    """
    items = list(posteriors.items())
    ref_name, ref = items[0]
    ref_data = ref._setup.conditions  # noqa: SLF001
    for name, p in items[1:]:
        data = p._setup.conditions  # noqa: SLF001
        if list(data) != list(ref_data) or not all(
            data[k].data.equals(ref_data[k].data) for k in data
        ):
            msg = (
                f"{name!r} and {ref_name!r} were fitted to different data (data set "
                "names or observed values), so their evidences aren't comparable"
            )
            raise ValueError(msg)


def posterior_probabilities(
    posteriors: Mapping[str, SmcResult],
    *,
    model_prior: Mapping[str, float] | None = None,
) -> pd.Series:
    """Posterior model probabilities from SMC evidences.

    `p(m | data) ∝ p(data | m) p(m)`, computed in log space. A model with
    evidence 0 (log evidence -inf) gets probability 0.

    Parameters
    ----------
    posteriors
        SMC result per model (same data: the same data set names and observed
        values, else ValueError)
    model_prior
        Prior model probabilities (default uniform), one positive entry per
        model, normalised here

    Returns
    -------
        Probability per model, summing to 1 (`model_weights=` of designs)

    Raises
    ------
    ValueError
        No results, results of different data, an invalid `model_prior`, a
        NaN evidence, or no model with a finite evidence

    """
    if not posteriors:
        msg = "posterior_probabilities needs at least one SMC result"
        raise ValueError(msg)
    _check_same_data(posteriors)
    names = list(posteriors)
    log_z = np.array([posteriors[k].log_evidence for k in names], dtype=float)
    if bad := [
        k for k, v in zip(names, log_z, strict=True) if np.isnan(v) or v == np.inf
    ]:
        msg = f"The log evidence of {bad} is NaN or +inf"
        raise ValueError(msg)
    log_prior = np.zeros(len(names))
    if model_prior is not None:
        if set(model_prior) != set(names):
            msg = (
                f"model_prior has the models {sorted(model_prior)}, the results "
                f"{sorted(names)}"
            )
            raise ValueError(msg)
        prior = np.array([model_prior[k] for k in names], dtype=float)
        if not (np.isfinite(prior) & (prior > 0)).all():
            msg = f"model_prior needs positive finite entries, got {dict(model_prior)}"
            raise ValueError(msg)
        log_prior = np.log(prior / prior.sum())
    log_post = log_z + log_prior
    finite = np.isfinite(log_post)
    if not finite.any():
        msg = "No model has a finite evidence"
        raise ValueError(msg)
    probabilities = np.zeros(len(names))
    probabilities[finite] = np.exp(
        log_post[finite] - float(cast("float", logsumexp(log_post[finite])))
    )
    return pd.Series(probabilities, index=names, name="probability")


def log_bayes_factor(a: SmcResult, b: SmcResult) -> float:
    """Log Bayes factor log(Z_a / Z_b) of two models fitted to the same data.

    Raises
    ------
    ValueError
        The results were fitted to different data

    """
    _check_same_data({"a": a, "b": b})
    return a.log_evidence - b.log_evidence
