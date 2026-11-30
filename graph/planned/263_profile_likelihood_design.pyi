"""Profile-likelihood based designs (frequentist, valid for non-identifiable models).

Module: mxlpy.design
Issue: 263
Title: oed_profile_likelihood_design
Blocked-by: 260
"""

from collections.abc import Sequence

from mxlpy import design, fit, identify
from mxlpy.fit import LossFn

class PredictionWidth(design.DesignCriterion):
    """Negative prediction-profile width of the targets at the candidates (D2D).

    Holds the data for refits; profiles are cached. Use `batch(prefilter=...)`
    for the two-stage variant.

    Calls: identify.prediction_band, identify.prediction_profile, parallel.Cache
    Requires: prediction_profile, parallel_map
    """

    data: fit.Data
    targets: Sequence[str | identify.Prediction] | None
    loss_fn: LossFn | None

class ExpectedShrinkage(design.StochasticCriterion):
    """Expected profile shrinkage over `n_draws` simulated outcomes (Steiert 2012).

    Calls: identify.profile_likelihood_2d, identify.prediction_profile, parallel.Cache
    Requires: prediction_profile, profile_2d, parallel_map
    """

    data: fit.Data
    targets: Sequence[str | identify.Prediction] | None
    loss_fn: LossFn | None
    n_draws: int
