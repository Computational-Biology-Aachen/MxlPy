# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Profile-wise prediction sets (Simpson & Maclaren 2023) (#264)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal

from mxlpy._planned import planned, todo
from mxlpy.fit._problem import start_values
from mxlpy.identify._profile2d import profile_likelihood_2d
from mxlpy.parallel import parallelise

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from mxlpy import fit
    from mxlpy.fit import LossFn
    from mxlpy.fit._problem import Prediction
    from mxlpy.identify._profile2d import ProfileLikelihood2D
    from mxlpy.types import AnyModel, ArrayLike

__all__ = ["ProfileWisePrediction", "profile_wise_prediction"]


@planned(264)
@dataclass(kw_only=True)
class ProfileWisePrediction:
    """Union of bivariate profile-wise prediction sets and their parameter boundary points.

    Attributes
    ----------
    band
        Lower / upper value of every target (rows) over time (or one row per
        target for steady states)
    parameter_set
        Parameter points on the boundaries of the pairwise confidence sets
        (one row per point, `pair` column)
    per_pair
        Prediction band of each parameter pair

    """

    band: pd.DataFrame
    parameter_set: pd.DataFrame
    per_pair: dict[tuple[str, str], pd.DataFrame]


def profile_wise_prediction(
    model: AnyModel,
    data: fit.Data,
    parameters: Mapping[str, float] | fit.Fit,
    *,
    targets: Sequence[str | Prediction],
    time_points: ArrayLike | None = None,
    pairs: Literal["all"] | Sequence[tuple[str, str]] = "all",
    alpha: float = 0.95,
    method: Literal["boundary", "slices"] = "boundary",
    loss_fn: LossFn | None = None,
    runner: Any | None = None,
) -> ProfileWisePrediction:
    """Prediction set as the union over parameter pairs of their χ²₂ confidence-set boundaries.

    Parameters
    ----------
    model
        The model, which isn't modified
    data
        Data (or conditions) the model was fitted to
    parameters
        Fitted values (or a fit)
    targets
        Predicted outputs (names: at `time_points`)
    time_points
        Times of named targets
    pairs
        Parameter pairs (default all pairs of fitted parameters)
    alpha
        Confidence level of each bivariate set
    method
        `"boundary"`: trace each set's boundary; `"slices"`: the slices of
        `identify.profile_likelihood_2d`
    loss_fn, runner
        As in `identify.profile_likelihood_2d` (noise: per `fit.Condition`)

    """
    start = start_values(parameters)
    pair_list = list(combinations(sorted(start), 2)) if pairs == "all" else list(pairs)
    sets = parallelise(
        lambda pair: _pair_boundary(
            model,
            data,
            start,
            pair,
            alpha=alpha,
            method=method,
            loss_fn=loss_fn,
            runner=runner,
        ),
        [(pair, pair) for pair in pair_list],
    )
    todo(264, sets, targets, time_points)


def _pair_boundary(
    model: AnyModel,
    data: fit.Data,
    start: dict[str, float],
    pair: tuple[str, str],
    *,
    alpha: float,
    method: Literal["boundary", "slices"],
    loss_fn: LossFn | None,
    runner: Any | None,
) -> ProfileLikelihood2D:
    """Bivariate profile of one pair (its confidence-set boundary)."""
    todo(
        264,
        profile_likelihood_2d(
            model,
            data,
            start,
            x=pair[0],
            y=pair[1],
            loss_fn=loss_fn,
            method="slices",
            alpha=alpha,
            runner=runner,
        ),
        method,
    )


def _boundary_predictions(
    model: AnyModel,
    profile: ProfileLikelihood2D,
    targets: Sequence[str | Prediction],
    time_points: ArrayLike | None,
) -> pd.DataFrame:
    """Target predictions at the parameters on one pair's boundary (min / max per target)."""
    todo(264, model, profile, targets, time_points)
