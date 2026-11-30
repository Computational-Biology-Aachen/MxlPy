"""Profile-wise prediction sets (Simpson & Maclaren 2023) + confidence-set plots.

Module: mxlpy.identify
Issue: 264
Title: profile_wise_prediction_sets
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mxlpy import fit, identify
from mxlpy.fit import LossFn, NoiseLike
from mxlpy.types import AnyModel, ArrayLike

class ProfileWisePrediction:
    """Union of bivariate profile-wise prediction sets and their parameter boundary points."""

    band: pd.DataFrame
    parameter_set: pd.DataFrame
    per_pair: dict[tuple[str, str], pd.DataFrame]

def profile_wise_prediction(
    model: AnyModel,
    data: fit.Data,
    parameters: Mapping[str, float] | fit.Fit,
    *,
    targets: Sequence[str | identify.Prediction],
    time_points: ArrayLike | None = None,
    pairs: Literal["all"] | Sequence[tuple[str, str]] = "all",
    alpha: float = 0.95,
    method: Literal["boundary", "slices"] = "boundary",
    loss_fn: LossFn | None = None,
    noise: NoiseLike | None = None,
    runner: Any | None = None,
) -> ProfileWisePrediction:
    """Prediction set as the union over parameter pairs of their χ²₂ confidence-set boundaries.

    Calls: identify.profile_likelihood_2d, parallel.parallelise
    Requires: profile_2d, constrained_fit, parallel_map
    """

def confidence_sets(
    sets: Sequence[ProfileWisePrediction], *, labels: Sequence[str] | None = None
) -> tuple[Figure, Axes]:
    """Pairwise confidence-set contours, overlaid per design round.

    Module: mxlpy.plot
    """
