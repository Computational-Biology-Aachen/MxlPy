# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Profile-wise prediction sets (Simpson & Maclaren 2023) (#264).

Design notes: `docs/design/profile-design.md`.

References
----------
- Profile-wise prediction sets: Simpson & Maclaren (2023). Profile-Wise Analysis: a
  profile likelihood-based workflow for identifiability analysis, estimation, and
  prediction with mechanistic mathematical models. PLoS Comput. Biol. 19(9), e1011515.
  https://doi.org/10.1371/journal.pcbi.1011515
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from mxlpy.fit._problem import Prediction, setup_problem, start_values
from mxlpy.identify._prediction import predicted_values
from mxlpy.identify._profile2d import profile_likelihood_2d
from mxlpy.parallel import parallelise

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy import fit
    from mxlpy.distributions import Prior
    from mxlpy.fit import LossFn
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit._problem import _Problem
    from mxlpy.fit.penalties import Penalty
    from mxlpy.identify._profile2d import ProfileLikelihood2D
    from mxlpy.minimizers.abstract import Bounds
    from mxlpy.types import AnyModel, ArrayLike

__all__ = ["ProfileWisePrediction", "profile_wise_prediction"]

# Warnings point at the caller of the package
_PACKAGE = str(Path(__file__).parents[1])

# Slice sides whose end isn't the boundary of the confidence set: without fit
# bounds, `bound` is the end of the profiled range (an unbounded side)
_OPEN = ("bound", "max_steps", "failed")


@dataclass(kw_only=True)
class ProfileWisePrediction:
    """Union of bivariate profile-wise prediction sets and their parameter boundary points.

    Attributes
    ----------
    band
        Prediction of the optimum (`value`) and the `lower` / `upper` bound
        of every target, rows (target, time); the time of a steady state is
        `inf`
    parameter_set
        Parameter points on the boundaries of the pairwise confidence sets:
        the ends of the slices of each pair's two-dimensional profile, one
        row per point with all fitted parameters, the `pair` and whether
        the point is `open` (its slice stopped at the end of the profiled
        range, after `max_steps` or failed, before reaching the boundary)
    per_pair
        `lower` / `upper` of the targets per parameter pair (rows as `band`)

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
    method: Literal["boundary", "slices"] = "slices",
    loss_fn: LossFn | None = None,
    runner: Any | None = None,
    bounds: Bounds | None = None,
    prior: Mapping[str, Prior] | None = None,
    penalty: Penalty | Sequence[Penalty] | None = None,
    transform: Transform | None = None,
) -> ProfileWisePrediction:
    """Prediction set as the union over parameter pairs of their χ²₂ confidence sets.

    For each pair of fitted parameters, the two-dimensional profile
    (`identify.profile_likelihood_2d`, slices; the other parameters
    refitted) gives the pair's joint confidence set at level `alpha`. The
    targets are predicted at its points; per target the band is the range
    of these predictions (and the optimum's), and the union over pairs is
    `band` (Simpson & Maclaren 2023). Unlike a pointwise band, it reflects
    the joint uncertainty of each pair, so it stays meaningful for
    non-identifiable models.

    Both methods are inner approximations of the profile-wise set: the
    image of finitely many points of each confidence set, so the band can
    only be too narrow. `"slices"` uses every computed point within the
    threshold, `"boundary"` only the ends of the slices (the points closest
    to the boundary), so `"slices"` is never narrower and costs no extra
    fits. A slice that stopped at the end of the profiled range without a
    fit bound there (an unbounded side), after `max_steps` or failed before
    reaching the boundary leaves its side open; one that stopped at a fit
    bound (`bounds`) is closed there, as in `ProfileLikelihood.ci` (`open` in `parameter_set`, with a
    warning): there the band is a strict inner approximation. The union of
    pairwise sets has no simultaneous coverage guarantee for the full
    parameter vector; it's an approximation of the full profile-wise set.

    Costs one two-dimensional profile per pair (pairs in parallel).

    Parameters
    ----------
    model
        The model, which isn't modified
    data
        Data (or conditions) the model was fitted to
    parameters
        Fitted values (or a fit), refitted first
    targets
        Predicted outputs: names at `time_points` (in the data's condition,
        as for `identify.prediction_band`), or `Prediction`s with their own
        settings and time
    time_points
        Times of named targets, None for the steady state
    pairs
        Parameter pairs (default all pairs of fitted parameters)
    alpha
        Confidence level of each bivariate set (threshold χ²₂(alpha)/2)
    method
        `"slices"` (default): all points of the sets; `"boundary"`: the
        ends of the slices only
    loss_fn, runner
        As in `identify.profile_likelihood_2d` (noise: per `fit.Condition`)
    bounds, prior, penalty, transform
        As in the fit, passed to the profiles (bounds and a prior can close
        sets that are otherwise open)

    Examples
    --------
        >>> pw = identify.profile_wise_prediction(model, data, res,
        ...                                       targets=["x"],
        ...                                       time_points=np.linspace(0, 10, 21))
        >>> pw.band.loc["x"]

    """
    if method not in ("boundary", "slices"):
        msg = f"method has to be 'boundary' or 'slices', not {method!r}"
        raise ValueError(msg)
    if not targets:
        msg = "No targets given"
        raise ValueError(msg)
    start = start_values(parameters)
    pair_list = (
        list(combinations(sorted(start), 2))
        if pairs == "all"
        else [(str(a), str(b)) for a, b in pairs]
    )
    if not pair_list:
        msg = "Profile-wise predictions need at least two fitted parameters"
        raise ValueError(msg)
    if bad := sorted({k for p in pair_list for k in p} - set(start)):
        msg = f"Pairs name parameters that aren't fitted: {bad}"
        raise ValueError(msg)
    if same := [p for p in pair_list if p[0] == p[1]]:
        msg = f"A pair needs two different parameters, got {same}"
        raise ValueError(msg)
    times = (
        None
        if time_points is None
        else sorted({float(t) for t in np.atleast_1d(np.asarray(time_points, float))})
    )
    labels = _labels(targets)
    results = dict(
        parallelise(
            partial(
                _pair_task,
                model=model,
                data=data,
                start=start,
                targets=list(targets),
                labels=labels,
                times=times,
                alpha=alpha,
                method=method,
                loss_fn=loss_fn,
                runner=runner,
                settings=_FitSettings(
                    bounds=bounds, prior=prior, penalty=penalty, transform=transform
                ),
                inner_parallel=len(pair_list) == 1,
            ),
            [(pair, pair) for pair in pair_list],
            parallel=len(pair_list) > 1,
            disable_tqdm=True,
        )
    )
    if lost := [p for p in pair_list if p not in results]:
        msg = f"The profiles of the pairs {lost} didn't finish"
        raise RuntimeError(msg)
    per_pair = {p: results[p][1] for p in pair_list}
    boundary = pd.concat([results[p][0] for p in pair_list], ignore_index=True)
    value = results[pair_list[0]][2]
    lower = pd.concat([b["lower"] for b in per_pair.values()], axis=1).min(axis=1)
    upper = pd.concat([b["upper"] for b in per_pair.values()], axis=1).max(axis=1)
    band = pd.DataFrame(
        {
            "value": value,
            "lower": np.minimum(lower, value),
            "upper": np.maximum(upper, value),
        }
    )
    if n_open := int(boundary["open"].to_numpy(dtype=bool).sum()):
        open_pairs = sorted(set(boundary.loc[boundary["open"], "pair"]))
        warnings.warn(
            f"{n_open} slice ends of the pairs {open_pairs} stopped before the "
            "boundary (end of the profiled range, max_steps or failed): the band "
            "is a strict inner approximation there",
            skip_file_prefixes=(_PACKAGE,),
        )
    return ProfileWisePrediction(band=band, parameter_set=boundary, per_pair=per_pair)


@dataclass(frozen=True)
class _FitSettings:
    """Bounds, prior, penalty and transform of the fits, passed to the profiles."""

    bounds: Bounds | None = None
    prior: Mapping[str, Prior] | None = None
    penalty: Penalty | Sequence[Penalty] | None = None
    transform: Transform | None = None


def _labels(targets: Sequence[str | Prediction]) -> list[str]:
    """Row label per target: its name (with its position if names repeat)."""
    names = [t if isinstance(t, str) else t.target for t in targets]
    return [f"{n}[{i}]" if names.count(n) > 1 else n for i, n in enumerate(names)]


def _pair_task(
    pair: tuple[str, str],
    *,
    model: AnyModel,
    data: fit.Data,
    start: dict[str, float],
    targets: list[str | Prediction],
    labels: list[str],
    times: list[float] | None,
    alpha: float,
    method: Literal["boundary", "slices"],
    loss_fn: LossFn | None,
    runner: Any | None,
    settings: _FitSettings,
    inner_parallel: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Boundary points, band and the optimum's predictions of one pair."""
    profile = _pair_boundary(
        model,
        data,
        start,
        pair,
        alpha=alpha,
        loss_fn=loss_fn,
        runner=runner,
        settings=settings,
        parallel=inner_parallel,
    )
    problem = setup_problem(
        model,
        data,
        start,
        loss_fn=loss_fn,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=runner,
        bounds=settings.bounds,
        prior=settings.prior,
        penalty=settings.penalty,
        transform=settings.transform,
        postprocess_fn=None,
        standard_scale=True,
    )
    ends = _slice_ends(profile, settings.bounds)
    used = ends if method == "boundary" else _region_points(profile)
    optimum = pd.Series(profile.optimum, dtype=float)
    value = _boundary_predictions(
        problem, optimum.to_frame().T, targets, labels, times, strict=True
    )
    preds = _boundary_predictions(
        problem, profile.parameters.loc[used.index], targets, labels, times
    )
    band = pd.DataFrame(
        {
            "lower": np.fmin(preds.min(axis=1), value.iloc[:, 0]),
            "upper": np.fmax(preds.max(axis=1), value.iloc[:, 0]),
        }
    )
    points = profile.parameters.loc[ends.index].reset_index(drop=True)
    points["pair"] = [pair] * len(points)
    points["open"] = ends["open"].to_numpy(dtype=bool)
    return points, band, value.iloc[:, 0].rename(None)


def _pair_boundary(
    model: AnyModel,
    data: fit.Data,
    start: dict[str, float],
    pair: tuple[str, str],
    *,
    alpha: float,
    loss_fn: LossFn | None,
    runner: Any | None,
    settings: _FitSettings,
    parallel: bool,
) -> ProfileLikelihood2D:
    """Bivariate profile of one pair (slices, its joint confidence set)."""
    return profile_likelihood_2d(
        model,
        data,
        start,
        x=pair[0],
        y=pair[1],
        loss_fn=loss_fn,
        method="slices",
        alpha=alpha,
        runner=runner,
        bounds=settings.bounds,
        prior=settings.prior,
        penalty=settings.penalty,
        transform=settings.transform,
        parallel=parallel,
    )


def _region_points(profile: ProfileLikelihood2D) -> pd.DataFrame:
    """Points of the profile within the threshold of the joint set."""
    pts = profile.points
    return pts.loc[pts["delta"].to_numpy(dtype=float) <= profile.threshold]


def _slice_ends(
    profile: ProfileLikelihood2D, bounds: Bounds | None = None
) -> pd.DataFrame:
    """Per slice and side, the most extreme point within the threshold.

    Columns of `points` plus `open`: the side stopped before the threshold
    (`bound`: the end of the profiled range where y has no fit bound;
    `max_steps`; `failed`). A side stopped at a fit bound of y is closed
    there. The ends of slices whose side crossed the threshold lie next to
    the boundary.
    """
    lower, upper = (bounds or {}).get(profile.y_name, (None, None))
    # the profiled range ends at a fit bound, except a non-positive lower
    # bound of a log-profiled parameter (see `_profile._range`)
    fit_bound = {
        "lower_status": lower is not None and not (profile.log_y and lower <= 0),
        "upper_status": upper is not None,
    }

    def is_open(status: str, side: str) -> bool:
        return status in _OPEN and not (status == "bound" and fit_bound[side])

    inside = _region_points(profile)
    rows: list[Any] = []
    flags: list[bool] = []
    for i, group in inside.groupby("slice", sort=True):
        status = profile.slices.loc[i]
        lo, hi = group["y"].idxmin(), group["y"].idxmax()
        for idx, side in ((lo, "lower_status"), (hi, "upper_status")):
            if idx in rows:  # a slice with a single point
                k = rows.index(idx)
                flags[k] = flags[k] or is_open(status[side], side)
                continue
            rows.append(idx)
            flags.append(is_open(status[side], side))
    out = inside.loc[rows].copy()
    out["open"] = flags
    return out


def _boundary_predictions(
    problem: _Problem,
    points: pd.DataFrame,
    targets: Sequence[str | Prediction],
    labels: Sequence[str],
    times: Sequence[float] | None,
    *,
    strict: bool = False,
) -> pd.DataFrame:
    """Target predictions (rows (target, time)) at each parameter point (columns).

    NaN where a simulation fails, unless `strict` (then it raises).
    """
    index: list[tuple[str, float]] = []
    for label, t in zip(labels, targets, strict=True):
        if isinstance(t, str):
            index += [(label, s) for s in (times or [math.inf])]
        else:
            index.append((label, math.inf if t.time is None else float(t.time)))
    columns = {}
    for k, (_, row) in enumerate(points.iterrows()):
        pars = {str(n): float(v) for n, v in row.items()}
        values: list[float] = []
        for t in targets:
            if isinstance(t, str):
                n = len(times) if times else 1
                at = Prediction(t, None if times is None else times[0])
                values += _predict(problem, at, pars, times, n, strict=strict)
            else:
                values += _predict(problem, t, pars, None, 1, strict=strict)
        columns[k] = values
    return pd.DataFrame(
        columns,
        index=pd.MultiIndex.from_tuples(index, names=["target", "time"]),
        dtype=float,
    )


def _predict(
    problem: _Problem,
    prediction: Prediction,
    pars: dict[str, float],
    times: Sequence[float] | None,
    n: int,
    *,
    strict: bool,
) -> list[float]:
    """Values of one prediction (n of them), NaN if the simulation fails."""
    try:
        values = predicted_values(problem, prediction, pars, times)
    except (ValueError, ArithmeticError):
        if strict:
            raise
        return [math.nan] * n
    out = np.asarray(values, dtype=float).ravel()[:n]
    return out.tolist() if out.size == n else [math.nan] * n
