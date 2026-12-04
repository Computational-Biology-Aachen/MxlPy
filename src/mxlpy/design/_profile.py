# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Profile-likelihood based designs (frequentist, valid for non-identifiable models) (#263).

Design notes: `docs/design/profile-design.md`.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from mxlpy.design._candidate import _times
from mxlpy.design._criteria import _check_local
from mxlpy.design._discrimination import _signature
from mxlpy.design._free import Free
from mxlpy.design._information import (
    STEADY,
    _aligned,
    _axes,
    _evaluation_values,
    _local_names,
    _predict,
    _settings_prediction,
    _SimulationFailedError,
    _with_sample,
)
from mxlpy.design._select import _PACKAGE
from mxlpy.fit._problem import Prediction, condition_losses, is_likelihood
from mxlpy.fit.abstract import as_conditions
from mxlpy.fit.losses import Noise, _broadcast, as_noise
from mxlpy.identify import prediction_band, prediction_profile, profile_likelihood
from mxlpy.identify._profile import Profile
from mxlpy.parallel import parallelise

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy import fit
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.distributions import Prior
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.penalties import Penalty
    from mxlpy.identify import PredictionProfile
    from mxlpy.minimizers.abstract import Bounds, LossFn
    from mxlpy.types import AnyModel, Array

__all__ = ["ExpectedShrinkage", "PredictionWidth"]

# Cap of the relative half width s/sigma of a cell; open sides (max_steps,
# an infinite bound) get it, so they rank first and tie with each other
_OPEN = 1e3

# Prefix of the condition names of simulated outcomes in the refits
_OUTCOME = "__design_outcome__"

# What a failed profile / band raises (simulation, solver, linear algebra)
_FAILURES = (ValueError, ArithmeticError, np.linalg.LinAlgError)


@dataclass(kw_only=True)
class PredictionWidth:
    """Ranking by the prediction-profile width of the measured cells (D2D, Steiert).

    A ranking heuristic, not an information gain: the score of an allocation
    is the sum over its cells (candidate, time, observable) with n > 0
    replicates of ½·log(1 + n·s²/sigma²), with s = (upper - lower) /
    (2·√χ²₁(alpha)) the half width of the cell's likelihood-based confidence
    interval in standard deviations (exact for a linear model) and sigma
    the cell's noise at the nominal prediction (the candidate's noise, else
    the design's). So the widest cells relative to their noise rank first,
    and replicates have diminishing returns. It adds up over cells and
    can't see redundancy (adjacent times on one wide band are all chosen);
    goal-oriented, correlation-aware design is `ExpectedShrinkage`.

    The intervals come from one `identify.prediction_band` (integrated
    method, about 2-4 fits per time) per (candidate, observable), a
    `prediction_profile` for a steady-state candidate, computed on first use
    for one model and its single parameter sample (refitted to the optimum
    first) and cached in the `CandidateInformation`. A side that stopped
    after `max_steps` without crossing the threshold gets s/sigma = 1e3 (an
    unbounded prediction ranks first); a side at the end of the reachable
    predictions (`bound`, e.g. a product that can't exceed its substrate)
    is closed there, as in `PredictionProfile.ci`. A cell whose profile
    failed (or is inconsistent: an infinite bound that claims to have
    crossed the threshold) adds nothing (ranks last), and neither does a
    candidate whose simulation failed.

    Cheap enough as the prefilter of `ExpectedShrinkage`:
    `batch(..., prefilter=(PredictionWidth(data=data), n))`.

    Parameters
    ----------
    data
        The data the model was fitted to; with `loss_fn` it has to be a
        likelihood (a noise for every condition, or a `fit.GaussianNll`)
    loss_fn
        Loss of the conditions without a noise (as in
        `identify.prediction_profile`)
    alpha
        Confidence level of the intervals
    bounds, prior, penalty, transform
        As in the fit, passed to the profiles (bounds and a prior can close
        intervals that are otherwise open)

    """

    data: fit.Data
    loss_fn: LossFn | None = None
    alpha: float = 0.95
    bounds: Bounds | None = None
    prior: Mapping[str, Prior] | None = None
    penalty: Penalty | Sequence[Penalty] | None = None
    transform: Transform | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the confidence level and that the data has a likelihood."""
        _check_likelihood(self, self.data, self.loss_fn, self.alpha)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Sum of ½·log(1 + n·s²/sigma²) over the allocated cells."""
        name = _check_single(self, info)
        allocated = _allocated(info, allocation)
        bands = _bands(self, info, name, [c for c, _ in allocated])
        z = math.sqrt(float(stats.chi2.ppf(self.alpha, 1)))
        total = 0.0
        for c, n in allocated:
            noise = info.noise if c.noise is None else as_noise(c.noise)
            pred = info._get((name, 0, c.name), jacobian=False)[0]  # noqa: SLF001
            sigma = noise.sigma(pred).to_numpy(dtype=float).ravel()
            band = bands[c.name]
            lower = band["lower"].to_numpy(dtype=float)
            upper = band["upper"].to_numpy(dtype=float)
            failed = band["failed"].to_numpy(dtype=bool)
            # Failed cells add nothing, so they rank last without changing
            # the score of an allocation that already holds them
            failed = failed | np.isnan(lower) | np.isnan(upper)
            used = (n > 0) & ~failed
            s = (upper[used] - lower[used]) / (2 * z)
            ratio = _capped_ratio(s, sigma[used])
            total += float(np.sum(0.5 * np.log1p(n[used] * ratio**2)))
        return total


@dataclass(kw_only=True)
class ExpectedShrinkage:
    """Expected log shrinkage of the targets' confidence intervals (Monte Carlo refits).

    Goal-oriented and frequentist: how much measuring the allocation would
    shrink the profile-likelihood confidence intervals of the `targets`
    (parameters or predictions), averaged over plausible true parameters.
    Per target t and draw:

    1. θ is drawn from t's profile at the fit (`identify.profile_likelihood`
       for a parameter, `identify.prediction_profile` for a prediction),
       with weights ∝ exp(-δ)·Δx: the profile-likelihood confidence density
       of t (δ the increase of the negative log-likelihood, Δx the
       trapezoid spacing of the profile points in t's coordinate, log10 for
       a log-transformed parameter), the other parameters at their
       conditional optima
    2. every allocated cell is simulated at θ, with noise sigma(ŷ)/√n·z
       for n replicates (their mean)
    3. the model is refitted to the data plus these outcomes (one condition
       per candidate, in its settings) and t profiled again

    The score is the mean over targets and draws of log(w_before /
    w_after), w the width of t's interval (in its profile coordinate), so
    0 for no shrinkage and log 2 for halving; `score_se` gives its Monte
    Carlo standard error. Widths are always finite: a side that didn't
    cross the threshold is closed at the most extreme profile point within
    it (the bound reached, or a lower bound of the width after
    `max_steps`). A draw whose refit or profile failed counts as no
    shrinkage (0), with a warning.

    Common random numbers: the θ draws depend only on (seed, target, draw)
    and the noise of a cell only on (seed, draw, cell), so a cell has the
    same realisation in every allocation and gains between allocations are
    paired. With n_draws = 10 only large differences are resolved.

    It costs n_draws * targets * (refit + profile) fits for every distinct
    allocation (cached), on one model and its single parameter sample. Use
    small pools, `batch(..., prefilter=(PredictionWidth(data=data), n))` and
    `next_experiment(..., select_samples=False)`; backward elimination over
    many cells is prohibitive. With single-cell candidates it approximates
    D2D's `vplfrom2d` (Monte Carlo over the target's profile instead of a
    quadrature over the cell's validation profile, and a log width ratio
    instead of an absolute width).

    Parameters
    ----------
    data
        The data the model was fitted to; with `loss_fn` it has to be a
        likelihood. A single data set may not have settings (they would
        stop applying to the predictions once outcomes are added)
    targets
        Parameter names (profiled with `profile_likelihood`) or
        predictions (`prediction_profile`) whose intervals should shrink
    loss_fn
        Loss of the conditions without a noise
    alpha
        Confidence level of the intervals
    n_draws
        Simulated outcomes per target and allocation
    seed
        Seed of the common random numbers, drawn once if None
    bounds, prior, penalty, transform
        As in the fit, passed to the refits and profiles

    """

    data: fit.Data
    targets: str | Prediction | Sequence[str | Prediction]
    loss_fn: LossFn | None = None
    alpha: float = 0.95
    n_draws: int = 10
    seed: int | None = None
    bounds: Bounds | None = None
    prior: Mapping[str, Prior] | None = None
    penalty: Penalty | Sequence[Penalty] | None = None
    transform: Transform | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the inputs and fix the seed."""
        _check_likelihood(self, self.data, self.loss_fn, self.alpha)
        self.targets = _target_list(self)
        if not self.targets:
            msg = "ExpectedShrinkage needs at least one target"
            raise ValueError(msg)
        if self.n_draws < 1:
            msg = f"n_draws has to be at least 1, got {self.n_draws}"
            raise ValueError(msg)
        if self.seed is None:
            self.seed = int(np.random.default_rng().integers(2**63))

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Mean log shrinkage of the targets' intervals."""
        return self.score_se(info, allocation)[0]

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Mean log shrinkage and its Monte Carlo standard error."""
        name = _check_single(self, info)
        allocated = _allocated(info, allocation)
        if not allocated:
            return 0.0, 0.0
        key = ("expected-shrinkage", id(self), name, _signature(allocation))
        if (cached := info._cache.get(key)) is not None and cached[0] is self:  # noqa: SLF001
            return cached[1]
        before = _before_profiles(self, info, name)
        start = info.parameters(name).iloc[0]
        seed = cast("int", self.seed)  # fixed in __post_init__
        tasks: list[tuple[tuple[int, int], tuple[fit.Data, dict[str, float], int]]] = []
        failed = 0
        for ti, p in enumerate(before):
            for d, theta in enumerate(_draws(p, start, self.n_draws, seed, ti)):
                try:
                    outcomes = _simulate_outcomes(
                        info, name, allocated, theta, seed=seed, draw=d
                    )
                except _SimulationFailedError:
                    failed += 1
                    continue
                data = {**as_conditions(self.data), **outcomes}
                tasks.append(((ti, d), (data, start.to_dict(), ti)))
        results = parallelise(
            partial(_profile_task, criterion=self, model=info._models[name]),  # noqa: SLF001
            tasks,
            parallel=len(tasks) > 1,
            disable_tqdm=True,
        )
        values = np.zeros(len(before) * self.n_draws)
        for (ti, d), after in results:
            w_before = _width(before[ti])
            w_after = None if after is None or _failed(after) else _width(after)
            if w_after is None or not (w_before > 0 and w_after > 0):
                failed += 1
                continue
            values[ti * self.n_draws + d] = math.log(w_before / w_after)
        # Timed out / lost tasks count as failed draws as well
        failed += len(tasks) - len(results)
        if failed:
            warnings.warn(
                f"{failed} of {values.size} refits or profiles failed (or gave an "
                "empty interval) and count as no shrinkage",
                skip_file_prefixes=(_PACKAGE,),
            )
        mean = float(values.mean())
        se = (
            float(values.std(ddof=1) / math.sqrt(values.size))
            if values.size > 1
            else math.nan
        )
        info._cache[key] = (self, (mean, se))  # noqa: SLF001
        return mean, se


###############################################################################
# Shared checks
###############################################################################


def _target_list(criterion: ExpectedShrinkage) -> list[str | Prediction]:
    """The targets as a list (one target is given as such)."""
    t = criterion.targets
    return [t] if isinstance(t, (str, Prediction)) else list(t)


def _check_likelihood(
    criterion: object, data: fit.Data, loss_fn: LossFn | None, alpha: float
) -> None:
    """Check alpha, that the data has a likelihood and no single set with settings.

    Predictions inherit the settings of the only data set in the profiles,
    unlike in the (data-free) design and, for `ExpectedShrinkage`, unlike
    after the outcomes are added as further data sets.
    """
    name = type(criterion).__name__
    if not 0 < alpha < 1:
        msg = f"alpha has to be between 0 and 1, got {alpha}"
        raise ValueError(msg)
    if not is_likelihood(condition_losses(data, loss_fn)):
        msg = (
            f"{name} needs a likelihood: give every condition of the data a noise "
            "(fit.Condition(..., noise=fit.Noise(...))) or pass loss_fn=fit.GaussianNll(...)"
        )
        raise ValueError(msg)
    conditions = as_conditions(data)
    if len(conditions) == 1:
        (c,) = conditions.values()
        if c.y0 or c.protocol is not None or c.parameters or c.local or c.scenario:
            msg = (
                f"{name} can't take a single data set with settings (y0, protocol, "
                "parameters, local, scenario): its profiles would apply them to "
                "every prediction, the design doesn't. Set them in the model instead"
            )
            raise ValueError(msg)


def _check_single(
    criterion: PredictionWidth | ExpectedShrinkage, info: CandidateInformation
) -> str:
    """The only model's name; raises for several models or parameter samples."""
    if len(info.models) > 1:
        msg = (
            f"{type(criterion).__name__} profiles a single model, the design has "
            f"{info.models}"
        )
        raise ValueError(msg)
    _check_local(criterion, info)
    if info._sample_rows:  # noqa: SLF001
        msg = (
            f"{type(criterion).__name__} profiles at the optimum, which is the same "
            "for every parameter sample: don't average it over samples (Expected, "
            "or a prefilter with several samples); pass the fit instead"
        )
        raise ValueError(msg)
    return info.models[0]


def _allocated(
    info: CandidateInformation, allocation: Allocation
) -> list[tuple[Candidate, Array]]:
    """Allocated candidates with their replicates per (time, observable) cell, flat.

    Candidates whose simulation failed are left out.
    """
    out = []
    for c in info.candidates:
        # Failed candidates (no nominal simulation) add nothing
        if c.name in info.failed or (samples := allocation.samples.get(c.name)) is None:
            continue
        n = _aligned(samples, c)
        if (n > 0).any():
            out.append((c, n))
    return out


def _capped_ratio(s: Array, sigma: Array) -> Array:
    """Ratio s / sigma capped at `_OPEN` (infinite s or zero sigma: the cap)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sigma > 0, s / sigma, np.where(s > 0, np.inf, 0.0))
    return np.minimum(np.where(np.isfinite(s), ratio, np.inf), _OPEN)


###############################################################################
# PredictionWidth: bands per (candidate, observable)
###############################################################################


def _target_predictions(candidate: Candidate) -> list[Prediction]:
    """One prediction per observable in the candidate's setting, without a time.

    The band of each covers the candidate's times (the steady state for a
    steady-state candidate).
    """
    if _has_free(candidate):
        msg = (
            f"Candidate {candidate.name!r} has Free design variables: optimise "
            "them first (design.optimise), PredictionWidth needs fixed settings"
        )
        raise ValueError(msg)
    return [_settings_prediction(candidate, o).at(None) for o in candidate.observables]


def _has_free(candidate: Candidate) -> bool:
    """Whether a candidate has a `Free` design variable (#270)."""
    values = [
        candidate.times,
        *(candidate.y0 or {}).values(),
        *(candidate.parameters or {}).values(),
    ]
    if candidate.protocol is not None:
        values += list(candidate.protocol.to_numpy(dtype=object).ravel())
    return any(isinstance(v, Free) for v in values)


def _bands(
    criterion: PredictionWidth,
    info: CandidateInformation,
    name: str,
    candidates: Sequence[Candidate],
) -> dict[str, pd.DataFrame]:
    """Confidence bounds per candidate, rows (time, observable) like its samples.

    Columns `lower`, `upper`, `failed`. Computed for the candidates that
    aren't cached yet, all their observables in one parallel batch, and
    cached in `info._cache` per (model, candidate, observable).
    """

    def key(c: Candidate, o: str) -> tuple[Any, ...]:
        return ("prediction-width", id(criterion), name, c.name, o)

    def cached(c: Candidate, o: str) -> pd.DataFrame | None:
        hit = info._cache.get(key(c, o))  # noqa: SLF001
        return hit[1] if hit is not None and hit[0] is criterion else None

    tasks = [
        ((c.name, o), (p, tuple(float(t) for t in _times(c))))
        for c in candidates
        for o, p in zip(c.observables, _target_predictions(c), strict=True)
        if cached(c, o) is None
    ]
    if tasks:
        results = dict(
            parallelise(
                partial(
                    _band_task,
                    criterion=criterion,
                    model=info._models[name],  # noqa: SLF001
                    parameters=info.parameters(name).iloc[0].to_dict(),
                    inner_parallel=len(tasks) == 1,
                ),
                tasks,
                parallel=len(tasks) > 1,
                disable_tqdm=True,
            )
        )
        by_name = {c.name: c for c in candidates}
        for (cname, o), _ in tasks:
            band = results.get((cname, o))
            if band is None:  # lost (timeout): failed at every time
                index = _axes(by_name[cname])[0]
                band = pd.DataFrame(
                    {"lower": np.nan, "upper": np.nan, "failed": True}, index=index
                )
            info._cache[key(by_name[cname], o)] = (criterion, band)  # noqa: SLF001
    out = {}
    for c in candidates:
        index = _axes(c)[0]
        per_obs = []
        for o in c.observables:
            band = _filled(cached(c, o)).reindex(index)
            band["failed"] = band["failed"].fillna(value=True).astype(bool)
            per_obs.append(band.assign(observable=o))
        # Rows in the order of the samples grid: time-major, then observable
        stacked = pd.concat(per_obs).set_index("observable", append=True)
        grid = pd.MultiIndex.from_product([index, list(c.observables)])
        out[c.name] = stacked.reindex(grid)
    return out


def _filled(band: pd.DataFrame | None) -> pd.DataFrame:
    """A cached band (filled by `_bands` just before)."""
    if band is None:  # pragma: no cover - filled above
        msg = "band missing from the cache"
        raise RuntimeError(msg)
    return band


def _band_task(
    task: tuple[Prediction, tuple[float, ...]],
    *,
    criterion: PredictionWidth,
    model: AnyModel,
    parameters: dict[str, float],
    inner_parallel: bool,
) -> pd.DataFrame:
    """Bounds of one (candidate, observable) at its times; `failed` where they failed."""
    prediction, times = task
    kwargs = {
        "loss_fn": criterion.loss_fn,
        "alpha": criterion.alpha,
        "bounds": criterion.bounds,
        "prior": criterion.prior,
        "penalty": criterion.penalty,
        "transform": criterion.transform,
        "parallel": inner_parallel,
    }
    index = pd.Index(list(times) or [STEADY], name="time", dtype=float)
    try:
        if not times:
            p = prediction_profile(
                model, criterion.data, parameters, prediction=prediction, **kwargs
            )
            lower, upper = [p.ci_lower], [p.ci_upper]
            status = [(p.lower_status, p.upper_status)]
        else:
            b = prediction_band(
                model,
                criterion.data,
                parameters,
                prediction=prediction,
                times=list(times),
                method="integrated",
                **kwargs,
            )
            lower = b.lower.reindex(index).to_list()
            upper = b.upper.reindex(index).to_list()
            status = list(
                zip(
                    b.lower_status.reindex(index).to_list(),
                    b.upper_status.reindex(index).to_list(),
                    strict=True,
                )
            )
    except _FAILURES:
        return pd.DataFrame(
            {"lower": np.nan, "upper": np.nan, "failed": True}, index=index
        )
    return pd.DataFrame(
        {
            "lower": lower,
            "upper": upper,
            "failed": [
                _band_failed(lo, hi, st)
                for lo, hi, st in zip(lower, upper, status, strict=True)
            ],
        },
        index=index,
    )


def _band_failed(lower: float, upper: float, status: tuple[str, str]) -> bool:
    """Whether a cell's interval failed.

    A failed side, or an infinite side that claims to have crossed the
    threshold (an inconsistent profile); only infinite sides that stopped
    open (`max_steps`, `bound`) are capped.
    """
    if "failed" in status:
        return True
    return any(
        not math.isfinite(v) and st not in ("max_steps", "bound")
        for v, st in ((lower, status[0]), (upper, status[1]))
    )


###############################################################################
# ExpectedShrinkage: profiles, draws, outcomes
###############################################################################


type _TargetProfile = Profile | PredictionProfile


def _before_profiles(
    criterion: ExpectedShrinkage, info: CandidateInformation, name: str
) -> list[_TargetProfile]:
    """Profile of every target at the fit (cached in `info._cache`)."""
    key = ("expected-shrinkage-before", id(criterion), name)
    if (hit := info._cache.get(key)) is not None and hit[0] is criterion:  # noqa: SLF001
        return hit[1]
    start = info.parameters(name).iloc[0]
    if unknown := sorted(
        t
        for t in _target_list(criterion)
        if isinstance(t, str) and t not in start.index
    ):
        msg = f"Parameter targets {unknown} aren't fitted (the design's parameters are {list(start.index)})"
        raise ValueError(msg)
    tasks = [
        (ti, (criterion.data, start.to_dict(), ti))
        for ti in range(len(_target_list(criterion)))
    ]
    results = dict(
        parallelise(
            partial(_profile_task, criterion=criterion, model=info._models[name]),  # noqa: SLF001
            tasks,
            parallel=len(tasks) > 1,
            disable_tqdm=True,
        )
    )
    profiles: list[_TargetProfile] = []
    for ti, t in enumerate(_target_list(criterion)):
        if (p := results.get(ti)) is None:
            label = t if isinstance(t, str) else t.target
            msg = f"Profiling the target {label!r} at the fit failed"
            raise ValueError(msg)
        if _failed(p):
            label = t if isinstance(t, str) else t.target
            warnings.warn(
                f"The profile of the target {label!r} at the fit failed on a side: "
                "its width there is a lower bound",
                skip_file_prefixes=(_PACKAGE,),
            )
        profiles.append(p)
    info._cache[key] = (criterion, profiles)  # noqa: SLF001
    return profiles


def _profile_task(
    task: tuple[fit.Data, dict[str, float], int],
    *,
    criterion: ExpectedShrinkage,
    model: AnyModel,
) -> _TargetProfile | None:
    """Profile of one target (by index) after refitting to `data`; None if it fails."""
    data, start, ti = task
    target = _target_list(criterion)[ti]
    kwargs = {
        "loss_fn": criterion.loss_fn,
        "alpha": criterion.alpha,
        "bounds": criterion.bounds,
        "prior": criterion.prior,
        "penalty": criterion.penalty,
        "transform": criterion.transform,
        "parallel": False,
    }
    try:
        if isinstance(target, str):
            return profile_likelihood(model, data, start, names=[target], **kwargs)[
                target
            ]
        return prediction_profile(model, data, start, prediction=target, **kwargs)
    except _FAILURES:
        return None


def _coordinate(p: _TargetProfile) -> tuple[Array, Array, float]:
    """Profile points (target coordinate, delta) with finite delta, and the optimum's coordinate."""
    x = p.delta.index.to_numpy(dtype=float)
    d = p.delta.to_numpy(dtype=float)
    keep = np.isfinite(d) & np.isfinite(x)
    x, d = x[keep], d[keep]
    value = p.value
    if isinstance(p, Profile) and p.log:
        x, value = np.log10(x), math.log10(value)
    order = np.argsort(x, kind="stable")
    return x[order], d[order], value


def _failed(p: _TargetProfile) -> bool:
    return "failed" in (p.lower_status, p.upper_status)


def _width(p: _TargetProfile) -> float:
    """Width of the target's interval in its coordinate, always finite.

    A side that didn't cross the threshold is closed at the most extreme
    profile point within the threshold.
    """
    x, d, value = _coordinate(p)
    inside = x[d <= p.threshold]
    lower, upper = p.ci_lower, p.ci_upper
    log = isinstance(p, Profile) and p.log
    if math.isfinite(lower):
        lo = math.log10(lower) if log else lower
    else:
        lo = float(inside.min()) if inside.size else value
    if math.isfinite(upper):
        hi = math.log10(upper) if log else upper
    else:
        hi = float(inside.max()) if inside.size else value
    return hi - lo


def _draws(
    p: _TargetProfile, start: pd.Series, n_draws: int, seed: int, target: int
) -> list[pd.Series]:
    """`n_draws` parameter vectors from the target's profile confidence density.

    Weights ∝ exp(-δ)·Δx (δ on the scale of the negative log-likelihood,
    Δx the trapezoid spacing in the target coordinate); depend only on
    (seed, target) and the profile.
    """
    x, d, _ = _coordinate(p)
    if x.size > 1:
        dx = np.empty_like(x)
        dx[0] = (x[1] - x[0]) / 2
        dx[-1] = (x[-1] - x[-2]) / 2
        dx[1:-1] = (x[2:] - x[:-2]) / 2
    else:
        dx = np.ones_like(x)
    w = np.exp(-(d - d.min())) * dx
    if not (np.isfinite(w).all() and w.sum() > 0):
        w = (d == d.min()).astype(float)
    rng = np.random.default_rng([seed, 0, target])
    idx = rng.choice(x.size, size=n_draws, p=w / w.sum())
    rows = _profile_rows(p)
    out = []
    for i in idx:
        theta = start.copy()
        row = rows.iloc[int(i)]
        common = row.index.intersection(theta.index)
        theta[common] = row[common].to_numpy(dtype=float)
        out.append(theta)
    return out


def _profile_rows(p: _TargetProfile) -> pd.DataFrame:
    """Parameters of the profile points, in the order of `_coordinate`."""
    x = p.delta.index.to_numpy(dtype=float)
    d = p.delta.to_numpy(dtype=float)
    keep = np.isfinite(d) & np.isfinite(x)
    rows = p.parameters.iloc[np.flatnonzero(keep)]
    xs = x[keep]
    if isinstance(p, Profile) and p.log:
        xs = np.log10(xs)
    return rows.iloc[np.argsort(xs, kind="stable")]


def _cell_hash(candidate: str, time: float, observable: str) -> int:
    """Stable 64-bit hash of a cell (independent of the process and its hash seed)."""
    raw = f"{candidate}\0{float(time)!r}\0{observable}".encode()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def _simulate_outcomes(
    info: CandidateInformation,
    name: str,
    allocated: Sequence[tuple[Candidate, Array]],
    theta: pd.Series,
    *,
    seed: int,
    draw: int,
) -> dict[str, fit.Condition]:
    """Noisy outcomes of the allocated cells at `theta`, one condition per candidate.

    The mean of n replicates: ŷ + sigma(ŷ)/√n·z, z from
    `default_rng([seed, 1, draw, cell hash])`. The condition's noise is the
    candidate's with its absolute and relative parts divided by √n (the
    noise of the mean, for both forms). Cells without replicates are NaN.
    Raises `_SimulationFailedError` if a simulation fails.
    """
    out: dict[str, fit.Condition] = {}
    model = info._models[name]  # noqa: SLF001
    problem = info._problems[name]  # noqa: SLF001
    for c, n in allocated:
        at_sample = _with_sample(model, theta)
        values = _evaluation_values(
            at_sample,
            theta,
            info._wrt(name),  # noqa: SLF001
            extra=_local_names(c),
        )
        pred = _predict(problem, at_sample, pd.Series(values), c)
        noise = info.noise if c.noise is None else as_noise(c.noise)
        y = pred.to_numpy(dtype=float).ravel()
        sigma = noise.sigma(pred).to_numpy(dtype=float).ravel()
        cells = [(t, o) for t in pred.index for o in pred.columns]
        z = np.array(
            [
                np.random.default_rng(
                    [seed, 1, draw, _cell_hash(c.name, t, o)]
                ).standard_normal()
                for t, o in cells
            ]
        )
        used = n > 0
        root = np.sqrt(np.where(used, n, 1.0))
        outcome = np.where(used, y + sigma / root * z, np.nan)
        a = _broadcast(cast("float", noise.absolute), pred, 0.0).ravel() / root
        b = _broadcast(cast("float", noise.relative), pred, 0.0).ravel() / root
        mean_noise = Noise(
            absolute=_shaped(a, pred, steady=not len(_times(c))),
            relative=_shaped(b, pred, steady=not len(_times(c))),
            form=noise.form,
            lower_limit=noise.lower_limit,
            upper_limit=noise.upper_limit,
        )
        data = _shaped(outcome, pred, steady=not len(_times(c)))
        out[f"{_OUTCOME}{c.name}"] = replace(c.to_condition(data), noise=mean_noise)
    return out


def _shaped(
    values: Array, pred: pd.DataFrame, *, steady: bool
) -> pd.Series | pd.DataFrame:
    """Flat cell values as data of the candidate (a Series per observable at steady state)."""
    frame = pd.DataFrame(
        values.reshape(pred.shape), index=pred.index, columns=pred.columns
    )
    if steady:
        return frame.iloc[0].rename(None)
    frame.columns.name = None
    return frame
