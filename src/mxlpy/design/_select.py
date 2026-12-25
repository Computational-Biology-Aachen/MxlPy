# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Selection of experiments: greedy + Fedorov exchange under a budget (#260).

References
----------
- Fedorov exchange: Cook & Nachtsheim (1980). A comparison of algorithms for
  constructing exact D-optimal designs. Technometrics 22(3).
  https://doi.org/10.1080/00401706.1980.10486162
"""

from __future__ import annotations

import itertools as it
import math
import warnings
from dataclasses import dataclass, field
from functools import reduce
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy.design._candidate import _require_fixed
from mxlpy.design._criteria import _RTOL, _prior_matrix
from mxlpy.design._information import (
    Allocation,
    CandidateInformation,
    _grid,
    _nominal,
    _run_cost,
    _sample_count,
    _unique,
    information,
)
from mxlpy.design._robust import Expected, _at_sample

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy import fit, identify
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import DesignCriterion
    from mxlpy.design._discrimination import DiscriminationCriterion
    from mxlpy.design._misspecification import CorrectionDetection
    from mxlpy.distributions import Prior
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.select import Selection
    from mxlpy.types import AnyModel, Array

__all__ = ["Design", "batch", "next_experiment"]

type PriorInformation = identify.FisherInformation | pd.DataFrame | Mapping[str, Prior]
"""Information already available about a model's parameters."""

# Brute force over all k-multisets of the pool up to this many
_TINY = 200
# Fedorov exchange: relative improvement that counts, maximum passes
_IMPROVEMENT = 1e-9
_MAX_PASSES = 20
# Vague ridge added to singular base information, relative to the largest
# eigenvalue of all information together
_VAGUE = 1e-6

# Warnings of the design package point at the first frame outside it
_PACKAGE = str(Path(__file__).parent)

type _Key = tuple[int, float]
"""Ranking key of an option, larger is better: (class, value).

Class 1: zero cost and positive gain (ranked by gain), class 0: positive
gain per cost, class -1: no positive gain (never added).
"""


@dataclass(kw_only=True)
class Design:
    """Result of `next_experiment` / `batch` / `discriminate` / `optimise`.

    Attributes
    ----------
    criterion
        The criterion the design maximises
    best
        The best (first chosen) candidate
    candidates
        The chosen candidates in order, one entry per run (a candidate chosen
        twice is done twice; `optimise`: the distinct local optima)
    allocation
        The chosen samples per candidate (replicates of repeated runs added up)
    table
        One row per candidate: score (base information plus that candidate
        alone), gain over the base, cost, gain per cost, times chosen,
        scheduled, number of samples, failed, prefiltered (left out by
        `prefilter`; and for stochastic criteria `se`, the Monte Carlo
        standard error, and `tied`, whether the score is within 2 standard
        errors of the difference of the best candidate's, paired under common
        random numbers; `Eig` adds `saturated`). Scheduled, failed and
        prefiltered rows have no score. It ranks the candidates for the first pick, so a
        candidate redundant with an earlier pick can rank high and stay
        unchosen
    history
        Criterion per iteration and start (continuous `optimise`), else None
    ridge
        Ridge τ added to the prior information (given or, for singular
        prior information, the automatic vague one)
    allocations
        The samples behind the rows of `table`: what each candidate would
        measure if it were done on its own (empty for `optimise`)
    information
        The predictions and Jacobian rows the design was computed from
        (None for `optimise`)

    """

    criterion: DesignCriterion
    best: Candidate
    candidates: list[Candidate]
    allocation: Allocation
    table: pd.DataFrame
    history: pd.DataFrame | None = None
    ridge: float = 0.0
    allocations: dict[str, Allocation] = field(default_factory=dict, repr=False)
    information: CandidateInformation | None = field(default=None, repr=False)


def batch(
    model: AnyModel
    | Mapping[str, tuple[AnyModel, fit.Fit | fit.Posterior]]
    | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    k: int,
    criterion: DesignCriterion,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    prior_information: PriorInformation | Mapping[str, PriorInformation] | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
    prefilter: tuple[DesignCriterion, int] | None = None,
    select_samples: bool = True,
    exchange: bool = True,
    runner: Any | None = None,
    transform: Transform | None = "log",
) -> Design:
    """Batch of k experiments: greedy by gain per cost + Fedorov exchange.

    The k runs are chosen one by one, each the candidate with the best gain
    of the criterion per cost given the runs before (a candidate may be
    chosen more than once: a repeated experiment). Fedorov exchange then
    swaps runs for other candidates while the criterion improves, within
    the cost of the greedy design.

    With a `budget` the design maximises the criterion within it: up to k
    runs, by enumeration if the pool has at most 200 multisets of k
    candidates, else the better of the greedy by gain per cost and a greedy
    by gain alone, improved by exchange within the budget.

    If the prior information plus the scheduled experiments is singular and
    `ridge` is 0, a vague ridge (1e-6 times the largest eigenvalue of all
    information together) is added with a warning, so the criteria rank the
    first experiment too. Candidates whose simulation fails are left out
    with a warning (`failed` in the table).

    Parameters
    ----------
    model, parameters, model_weights, wrt, noise, variance_term, runner, transform
        As in `design.information`
    candidates
        Candidate experiments to choose from
    k
        Number of experiments
    criterion
        Design criterion (larger is better)
    prior_information
        Information already available: a `FisherInformation`, a labelled
        matrix (in the design's units) or priors (converted to their
        information). Names outside `wrt` are marginalised out. Several
        models: one entry per model name (each about that model's own
        parameters, e.g. `identify.fisher_information` at its fit); the
        discrimination criteria `BuzziFerraris` / `BoxHill` use it as the
        information of the data the rivals were fitted to
    ridge
        τ added to the diagonal of the prior information (of every model)
    scheduled
        Committed, not yet measured experiments: they add their information at
        zero cost and are never exchanged; `Design.table` marks them
    budget
        Maximum total cost (setup + samples) of the chosen experiments
    prefilter
        `(cheap, n)`: keep the n best candidates by `cheap` before scoring with
        an expensive `criterion` (profile criteria, `Eig`)
    select_samples
        Choose the time points / observables within a candidate: from every
        sample once, drop samples while that raises gain per cost (or the
        candidate exceeds the budget), keeping `min_spacing` and at least
        `Candidate.min_samples` distinct samples per run, then add
        replicates while that raises gain per cost. False measures every
        sample of a candidate once
    exchange
        Improve the greedy batch by Fedorov exchange

    Examples
    --------
        >>> d = design.batch(model, fitted, candidates, k=2,
        ...                  criterion=design.DOptimal(), budget=10.0,
        ...                  prior_information=identify.fisher_information(...))
        >>> d.candidates, d.table

    """
    if k < 1:
        msg = f"k must be at least 1, not {k}"
        raise ValueError(msg)
    if budget is not None and not (math.isfinite(budget) and budget >= 0):
        msg = f"budget must be finite and non-negative, not {budget}"
        raise ValueError(msg)
    pool = _unique(candidates)
    for c in pool:
        _require_fixed(c)
    fixed = _scheduled(scheduled)
    info = information(
        model,
        parameters,
        [*pool, *fixed],
        model_weights=model_weights,
        wrt=wrt,
        noise=noise,
        variance_term=variance_term,
        runner=runner,
        transform=transform,
    )
    if len(info.models) > 1:
        info.model_prior = _model_priors(info, prior_information, ridge=ridge)
        _warn_missing_priors(info, criterion)
    else:
        info.prior = _prior_matrix(
            cast(Any, prior_information),
            info.wrt,
            _nominal_values(info),
            ridge=ridge,
            log=info.log_parameters,
        )
    base = _scheduled_allocation(scheduled, fixed)
    requires = criterion.requires | (
        frozenset() if prefilter is None else prefilter[0].requires
    )
    info.prefetch(requires)
    pool = _without_failed(info, pool, fixed)
    unfiltered = pool
    used_ridge = ridge
    # Rival models have different parameters: no shared ridge for them
    if "jacobian" in requires and ridge == 0 and len(info.models) == 1:
        criteria = [criterion] if prefilter is None else [criterion, prefilter[0]]
        used_ridge = _automatic_ridge(info, base, pool, criteria)
    if prefilter is not None:
        # Same information, prior and scheduled experiments as the main pass
        pool = _apply_prefilter(info, pool, prefilter, base=base)
    info.prefetch(criterion.requires)
    # With a budget the design maximises the criterion within it (exact for
    # small pools); without one, greedy ranks by gain per cost
    if budget is not None and _is_tiny(pool, k):
        chosen = _brute_force(
            info,
            criterion,
            pool,
            k,
            base=base,
            budget=budget,
            select_samples=select_samples,
        )
    else:
        chosen = _greedy(
            info,
            criterion,
            pool,
            k,
            base=base,
            budget=budget,
            select_samples=select_samples,
        )
        if budget is not None:
            by_gain = _greedy(
                info,
                criterion,
                pool,
                k,
                base=base,
                budget=budget,
                select_samples=select_samples,
                ratio=False,
            )
            if _score(info, criterion, base, by_gain) > _score(
                info, criterion, base, chosen
            ):
                chosen = by_gain
        if exchange and chosen:
            chosen = _exchange(
                info,
                criterion,
                pool,
                chosen,
                base=base,
                budget=_merged(Allocation(samples={}, cost=0.0), chosen).cost
                if budget is None
                else budget,
                select_samples=select_samples,
            )
    if not chosen:
        msg = "No candidate adds information" + (
            "" if budget is None else " within the budget"
        )
        raise ValueError(msg)
    inner, inner_info = _unwrapped(criterion, info)
    if isinstance(inner, _discrimination()):
        inner._check_design(inner_info, _merged(base, chosen))  # noqa: SLF001
    if len(chosen) < k:
        warnings.warn(
            f"Only {len(chosen)} of {k} experiments add information"
            + ("" if budget is None else " within the budget"),
            stacklevel=2,
        )
    return _design(
        info,
        criterion,
        chosen,
        base,
        fixed,
        pool=pool,
        prefiltered=[c for c in unfiltered if c not in pool],
        budget=budget,
        select_samples=select_samples,
        ridge=used_ridge,
    )


def next_experiment(
    model: AnyModel
    | Mapping[str, tuple[AnyModel, fit.Fit | fit.Posterior]]
    | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    criterion: DesignCriterion,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    prior_information: PriorInformation | Mapping[str, PriorInformation] | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
    prefilter: tuple[DesignCriterion, int] | None = None,
    select_samples: bool = True,
    runner: Any | None = None,
    transform: Transform | None = "log",
) -> Design:
    """The single best next experiment (`batch(k=1)` without exchange).

    Examples
    --------
        >>> d = design.next_experiment(model, fitted, candidates,
        ...                            criterion=design.DOptimal())
        >>> d.best, d.allocation.samples[d.best.name]

    """
    out = batch(
        model,
        parameters,
        candidates,
        model_weights=model_weights,
        k=1,
        criterion=criterion,
        wrt=wrt,
        noise=noise,
        variance_term=variance_term,
        prior_information=prior_information,
        ridge=ridge,
        scheduled=scheduled,
        budget=budget,
        prefilter=prefilter,
        select_samples=select_samples,
        exchange=False,
        runner=runner,
        transform=transform,
    )
    if tied := _flagged(out.table, "tied"):
        warnings.warn(
            f"The chosen candidate {out.best.name!r} is tied with {tied} (score "
            "difference within 2 Monte Carlo standard errors); increase the "
            "criterion's draws (n_outer / n_draws) to separate them",
            stacklevel=2,
            skip_file_prefixes=(_PACKAGE,),
        )
    return out


def _scheduled(scheduled: Sequence[Candidate] | Design | None) -> list[Candidate]:
    """Committed candidates (of a previous design or given)."""
    if scheduled is None:
        return []
    if isinstance(scheduled, Design):
        return _unique(scheduled.candidates)
    return _unique(scheduled)


def _scheduled_allocation(
    scheduled: Sequence[Candidate] | Design | None, fixed: Sequence[Candidate]
) -> Allocation:
    """Samples of the scheduled experiments, at zero cost.

    A previous design's chosen samples, else every sample of the candidates.
    """
    if isinstance(scheduled, Design):
        return Allocation(samples=dict(scheduled.allocation.samples), cost=0.0)
    return Allocation(samples=Allocation.whole(fixed).samples, cost=0.0)


def _model_priors(
    info: CandidateInformation,
    prior_information: PriorInformation | Mapping[str, PriorInformation] | None,
    *,
    ridge: float,
) -> dict[str, pd.DataFrame]:
    """Prior information of every rival model about its own `wrt` names (+ ridge).

    Models without an entry get only the ridge (none if it is 0).
    """
    from mxlpy.identify import FisherInformation  # noqa: PLC0415

    if prior_information is None:
        per_model: Mapping[str, PriorInformation] = {}
    elif isinstance(prior_information, FisherInformation | pd.DataFrame) or any(
        hasattr(v, "log_pdf") for v in prior_information.values()
    ):
        msg = (
            "Several models need prior_information per model: "
            f"{{model name: information}} with names from {info.models}"
        )
        raise TypeError(msg)
    else:
        per_model = cast("Mapping[str, PriorInformation]", prior_information)
    if unknown := sorted(set(per_model) - set(info.models)):
        msg = f"prior_information for unknown models {unknown}, the models are {info.models}"
        raise ValueError(msg)
    out: dict[str, pd.DataFrame] = {}
    for m in info.models:
        own = info._wrt(m)  # noqa: SLF001
        nominal = pd.Series(
            _nominal({m: (info._models[m], info._samples[m])}, own)  # noqa: SLF001
        )
        matrix = _prior_matrix(
            per_model.get(m), own, nominal, ridge=ridge, log=info.log_parameters
        )
        if matrix is not None:
            out[m] = matrix
    return out


def _warn_missing_priors(
    info: CandidateInformation, criterion: DesignCriterion
) -> None:
    """Warn if a criterion uses the rivals' prior information and some have none."""
    inner, _ = _unwrapped(criterion, info)
    if not (isinstance(inner, _discrimination()) and inner._uses_prior()):  # noqa: SLF001
        return
    weights = info.model_weights
    if missing := [
        m
        for m in info.models
        if m not in info.model_prior and float(weights.loc[m]) > 0
    ]:
        warnings.warn(
            f"No prior information for the models {missing}: their parameters are "
            "treated as unknown, so a design must beat what refitting them to the "
            "new data alone explains (small designs score 0). Pass "
            "prior_information={model: identify.fisher_information(...)} for the "
            "data they were fitted to",
            skip_file_prefixes=(_PACKAGE,),
        )


def _unwrapped(
    criterion: DesignCriterion, info: CandidateInformation
) -> tuple[DesignCriterion, CandidateInformation]:
    """The criterion an `Expected` wraps, with the view of the first joint sample.

    Discrimination warnings and table columns of `Expected(...)` are those at
    the first sample (with one sample per model: the only one).
    """
    if isinstance(criterion, Expected):
        return criterion.criterion, _at_sample(info, 0)
    return criterion, info


def _needs_ridge(criterion: DesignCriterion) -> bool:
    """Whether a criterion needs non-singular prior (+ scheduled) information.

    `CorrectionDetection` doesn't: detect profiles flat nuisance names,
    learn adds its weight prior (a vague ridge would change both);
    learn_output needs it for its nuisance names only (`_nuisance_ridge`).
    """
    from mxlpy.design._misspecification import CorrectionDetection  # noqa: PLC0415

    inner = criterion.criterion if isinstance(criterion, Expected) else criterion
    return not isinstance(inner, CorrectionDetection)


def _automatic_ridge(
    info: CandidateInformation,
    base: Allocation,
    pool: Sequence[Candidate],
    criteria: Sequence[DesignCriterion],
) -> float:
    """Add the vague ridges the criteria need to the prior information, return τ (0: none)."""
    from mxlpy.design._misspecification import CorrectionDetection  # noqa: PLC0415

    used = 0.0
    if any(_needs_ridge(c) for c in criteria):
        used = _vague_ridge(info, base, pool)
    for c in criteria:
        inner = c.criterion if isinstance(c, Expected) else c
        if isinstance(inner, CorrectionDetection) and inner.mode == "learn_output":
            used = max(used, _nuisance_ridge(info, base, pool, inner))
    return used


def _nuisance_ridge(
    info: CandidateInformation,
    base: Allocation,
    pool: Sequence[Candidate],
    criterion: CorrectionDetection,
) -> float:
    """Vague ridge on the nuisance names of a `learn_output` criterion, return τ (0: none).

    Needed if the prior information with the criterion's weight prior doesn't
    bound them (without the scheduled experiments: the criterion reports the
    gain over the prior). The weights have their own prior and get none.
    """
    if criterion._bounded(info):  # noqa: SLF001
        return 0.0
    nuisance = [k for k in info.wrt if k not in set(criterion.weights)]
    rows = [info.wrt.index(k) for k in nuisance]
    model = info.models[0]
    weights = info.sample_weights[model].to_numpy(dtype=float)
    samples = [int(i) for i in np.flatnonzero(weights > 0)]
    total = base.add(Allocation.whole(pool))
    prior = 0.0 if info.prior is None else info.prior.to_numpy()
    largest = np.array(
        [
            np.linalg.eigvalsh(
                (info._fisher(total, i, model) + prior)[np.ix_(rows, rows)]  # noqa: SLF001
            )[-1]
            for i in samples
        ]
    )
    typical = _weighted_median(largest, weights[samples])
    if not typical > 0:
        msg = f"No candidate carries information about {nuisance}; pass ridge="
        raise ValueError(msg)
    tau = _VAGUE * typical
    ridge = pd.DataFrame(
        np.diag([tau if k in nuisance else 0.0 for k in info.wrt]),
        index=info.wrt,
        columns=info.wrt,
    )
    info.prior = ridge if info.prior is None else info.prior + ridge
    warnings.warn(
        f"The prior information doesn't bound {nuisance}: added a vague ridge "
        f"{tau:.3g} on them so the output of the correction has a finite prior "
        "variance; pass prior_information= or ridge= to set it",
        skip_file_prefixes=(_PACKAGE,),
    )
    return tau


def _discrimination() -> type[DiscriminationCriterion]:
    """`DiscriminationCriterion` (its module imports this one)."""
    from mxlpy.design._discrimination import (  # noqa: PLC0415
        DiscriminationCriterion,
    )

    return DiscriminationCriterion


def _nominal_values(info: CandidateInformation) -> pd.Series:
    """Nominal value of every `wrt` name (first sample, else the model's)."""
    models = {m: (info._models[m], info._samples[m]) for m in info.models}  # noqa: SLF001
    return pd.Series(_nominal(models, info.wrt))


def _without_failed(
    info: CandidateInformation, pool: list[Candidate], fixed: Sequence[Candidate]
) -> list[Candidate]:
    """The pool without failed candidates; raises if a scheduled one or all failed."""
    if not info.failed:
        return pool
    if failed := sorted({c.name for c in fixed} & set(info.failed)):
        msg = f"The simulation of the scheduled experiments {failed} failed"
        raise ValueError(msg)
    out = [c for c in pool if c.name not in info.failed]
    if not out:
        msg = f"The simulation of every candidate failed: {info.failed}"
        raise ValueError(msg)
    warnings.warn(
        f"Left out candidates whose simulation failed: {info.failed}", stacklevel=3
    )
    return out


def _vague_ridge(
    info: CandidateInformation, base: Allocation, pool: Sequence[Candidate]
) -> float:
    """Add a vague ridge to singular prior (+ scheduled) information, return τ (0: none).

    Needed if prior + scheduled information is singular at some parameter
    sample with positive weight (the criteria can't rank the first
    experiment there), or if given prior information is singular on its own
    (`DOptimal` reports the information gain over the prior). τ = 1e-6 times
    the weighted median over those samples of the largest eigenvalue of the
    information of prior, scheduled and every candidate together; one τ for
    every sample (the prior is a fixed belief), so an extreme sample doesn't
    make the ridge non-vague at the typical ones.
    """
    model = info.models[0]
    prior = (
        np.zeros((len(info.wrt), len(info.wrt)))
        if info.prior is None
        else info.prior.to_numpy()
    )
    weights = info.sample_weights[model].to_numpy(dtype=float)
    samples = [int(i) for i in np.flatnonzero(weights > 0)]
    base_fim = {i: info._fisher(base, i, model) for i in samples}  # noqa: SLF001
    base_ok = all(_positive_definite(f + prior) for f in base_fim.values())
    if base_ok and (info.prior is None or _positive_definite(prior)):
        return 0.0
    total = base.add(Allocation.whole(pool))
    largest = np.array(
        [
            np.linalg.eigvalsh(info._fisher(total, i, model) + prior)[-1]  # noqa: SLF001
            for i in samples
        ]
    )
    typical = _weighted_median(largest, weights[samples])
    if not typical > 0:
        msg = f"No candidate carries information about {info.wrt}"
        if len(samples) > 1:
            msg += " at most of the (weighted) parameter samples"
        raise ValueError(msg)
    tau = _VAGUE * typical
    ridged = prior + tau * np.eye(len(info.wrt))
    for i, f in base_fim.items():
        sign, logdet = np.linalg.slogdet(f + ridged)
        if not (sign > 0 and math.isfinite(logdet)):
            msg = (
                f"The vague ridge {tau:.3g} doesn't make the prior (+ scheduled) "
                f"information positive definite at parameter sample {i}; pass ridge="
            )
            raise ValueError(msg)
    eye = pd.DataFrame(np.eye(len(info.wrt)), index=info.wrt, columns=info.wrt)
    info.prior = tau * eye if info.prior is None else info.prior + tau * eye
    warnings.warn(
        "The prior information (with the scheduled experiments) is singular: added a "
        f"vague ridge {tau:.3g} so the criteria can rank the candidates; "
        "pass ridge= to set it",
        skip_file_prefixes=(_PACKAGE,),
    )
    return tau


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Lower weighted median: the smallest value with at least half the weight at or below it."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def _positive_definite(matrix: np.ndarray) -> bool:
    ev = np.linalg.eigvalsh(matrix)
    return bool(ev[-1] > 0 and ev[0] > _RTOL * ev[-1])


def _apply_prefilter(
    info: CandidateInformation,
    pool: list[Candidate],
    prefilter: tuple[DesignCriterion, int],
    *,
    base: Allocation,
) -> list[Candidate]:
    """The n best candidates by their gain per cost under the cheap criterion.

    A local criterion over several parameter samples is wrapped in
    `Expected(criterion, aggregate="mean")`. Gains are relative to the scheduled experiments (and the prior), so a
    single candidate's singular information doesn't tie the ranking.
    """
    cheap, n = prefilter
    if n < 1:
        msg = f"The prefilter must keep at least one candidate, not {n}"
        raise ValueError(msg)
    # A local criterion is averaged over several parameter samples
    if not cheap.uses_samples and any(len(w) > 1 for w in info.sample_weights.values()):
        cheap = Expected(criterion=cheap, aggregate="mean")
    info.prefetch(cheap.requires)
    current = cheap.score(info, base)
    keys = [
        _key(cheap.score(info, base.add(a)) - current, a.cost)
        for a in (Allocation.whole([c]) for c in pool)
    ]
    order = sorted(range(len(pool)), key=lambda i: keys[i], reverse=True)
    return [pool[i] for i in sorted(order[:n])]


def _is_tiny(pool: Sequence[Candidate], k: int) -> bool:
    """Whether brute force over all k-multisets of the pool is cheap enough."""
    return math.comb(len(pool) + k - 1, k) <= _TINY


def _key(gain: float, cost: float, *, ratio: bool = True) -> _Key:
    """Ranking key of an option (see `_Key`); `ratio=False` ranks by gain alone."""
    if not (math.isfinite(gain) and gain > 0):
        return (-1, gain if not math.isnan(gain) else -math.inf)
    if not ratio:
        return (0, gain)
    if cost <= 0:
        return (1, gain)
    return (0, gain / cost)


def _gain(
    info: CandidateInformation,
    criterion: DesignCriterion,
    current: Allocation,
    added: Allocation,
) -> float:
    """Criterion gain of adding `added` to `current`."""
    return criterion.score(info, current.add(added)) - criterion.score(info, current)


def _merged(base: Allocation, runs: Sequence[Allocation]) -> Allocation:
    """`base` plus every run."""
    return reduce(Allocation.add, runs, base)


def _score(
    info: CandidateInformation,
    criterion: DesignCriterion,
    base: Allocation,
    runs: Sequence[Allocation],
) -> float:
    return criterion.score(info, _merged(base, runs))


def _fits(cost: float, remaining: float) -> bool:
    return cost <= remaining + 1e-12 * max(1.0, abs(remaining))


def _select_samples(
    info: CandidateInformation,
    criterion: DesignCriterion,
    candidate: Candidate,
    current: Allocation,
    *,
    budget: float | None,
    ratio: bool = True,
) -> Allocation | None:
    """Samples (times x observables) within one candidate: backward elimination + replicates.

    From every sample once: drop the less informative time of the closest
    pair closer than `min_spacing` until none is; then drop single samples
    while that raises gain per cost (`ratio=False`: never, unless over the
    budget) or the run exceeds the remaining budget; then add replicates (up
    to `replicates` per sample) while that raises gain per cost (gain) and the
    budget allows. Never drops below `min_samples` distinct samples (or all
    that `min_spacing` leaves, with a warning). None if no sample fits into
    the budget. `current` holds
    the scheduled experiments (zero cost) and the runs chosen so far.
    """
    remaining = math.inf if budget is None else budget - current.cost
    if not _fits(candidate.setup_cost, remaining):
        return None
    grid = _grid(candidate, 1.0)
    w = grid.to_numpy(dtype=float).copy()
    s_cur = criterion.score(info, current)

    def evaluate(weights: np.ndarray) -> tuple[Allocation, float, _Key]:
        """Run with these weights, its gain and ranking key."""
        samples = pd.DataFrame(weights, index=grid.index, columns=grid.columns)
        a = Allocation(
            samples={candidate.name: samples}, cost=_run_cost(candidate, samples)
        )
        g = criterion.score(info, current.add(a)) - s_cur
        return a, g, _key(g, a.cost, ratio=ratio)

    if candidate.min_spacing and len(grid.index) > 1:
        times = grid.index.to_numpy(dtype=float)
        while True:
            active = np.flatnonzero(w.sum(axis=1) > 0)
            gaps = np.diff(times[active])
            if not len(gaps) or gaps.min() >= candidate.min_spacing:
                break
            i = int(np.argmin(gaps))
            options = []
            for row in active[i : i + 2]:
                trial = w.copy()
                trial[row] = 0.0
                options.append((evaluate(trial)[1], row))
            # Drop the time whose removal keeps more information
            _, drop = max(options, key=lambda o: (_nan_low(o[0]), -o[1]))
            w[drop] = 0.0

    floor = candidate.min_samples
    if (left := int(np.count_nonzero(w))) < floor:
        warnings.warn(
            f"min_spacing leaves {left} samples of candidate {candidate.name!r}, "
            f"fewer than its min_samples {floor}: keeping all {left}",
            stacklevel=2,
        )
    a, _, key = evaluate(w)
    while True:
        over = not _fits(a.cost, remaining)
        best: tuple[_Key, Allocation, np.ndarray] | None = None
        at_floor = np.count_nonzero(w) <= floor
        for r, c in zip(*np.nonzero(w), strict=True):
            trial = w.copy()
            trial[r, c] -= 1.0
            # Never below min_samples distinct samples (nor none at all)
            if at_floor and trial[r, c] == 0:
                continue
            ta, _, tk = evaluate(trial)
            if best is None or tk > best[0]:
                best = (tk, ta, trial)
        if best is None:
            break
        if over or best[0] > key:
            key, a, w = best
            continue
        break
    if not _fits(a.cost, remaining):
        return None
    if candidate.replicates > 1:
        while True:
            best = None
            for r, c in zip(
                *np.nonzero((w > 0) & (w < candidate.replicates)), strict=True
            ):
                trial = w.copy()
                trial[r, c] += 1.0
                ta, _, tk = evaluate(trial)
                if _fits(ta.cost, remaining) and (best is None or tk > best[0]):
                    best = (tk, ta, trial)
            if best is None or not best[0] > key:
                break
            key, a, w = best
    return a


def _nan_low(x: float) -> float:
    return -math.inf if math.isnan(x) else x


def _option(
    info: CandidateInformation,
    criterion: DesignCriterion,
    candidate: Candidate,
    current: Allocation,
    *,
    budget: float | None,
    select_samples: bool,
    ratio: bool = True,
) -> Allocation | None:
    """One run of a candidate given `current`, None if it doesn't fit the budget."""
    if select_samples:
        return _select_samples(
            info, criterion, candidate, current, budget=budget, ratio=ratio
        )
    a = Allocation.whole([candidate])
    remaining = math.inf if budget is None else budget - current.cost
    return a if _fits(a.cost, remaining) else None


def _greedy(
    info: CandidateInformation,
    criterion: DesignCriterion,
    pool: Sequence[Candidate],
    k: int,
    *,
    base: Allocation,
    budget: float | None,
    select_samples: bool,
    ratio: bool = True,
) -> list[Allocation]:
    """Add the candidate with the best gain per cost (gain) up to k times.

    The first run is the best option even without a positive gain (ranked by
    gain then); later runs stop early when no candidate fits the remaining
    budget or adds to the criterion. Raises if no candidate fits the budget
    at all.
    """
    runs: list[Allocation] = []
    for step in range(k):
        current = _merged(base, runs)
        s_cur = criterion.score(info, current)
        best: tuple[_Key, Allocation] | None = None
        affordable = False
        for c in pool:
            a = _option(
                info,
                criterion,
                c,
                current,
                budget=budget,
                select_samples=select_samples,
                ratio=ratio,
            )
            if a is None:
                continue
            affordable = True
            key = _key(
                criterion.score(info, current.add(a)) - s_cur, a.cost, ratio=ratio
            )
            # The first run is always chosen (non-monotone criteria such
            # as ModifiedE can lose with every experiment), later ones only
            # with a positive gain
            if (key[0] >= 0 or step == 0) and (best is None or key > best[0]):
                best = (key, a)
        if step == 0 and not affordable:
            msg = f"No candidate fits into the budget {budget}"
            raise ValueError(msg)
        if best is None:
            break
        runs.append(best[1])
    return runs


def _exchange(
    info: CandidateInformation,
    criterion: DesignCriterion,
    pool: Sequence[Candidate],
    chosen: list[Allocation],
    *,
    base: Allocation,
    budget: float | None,
    select_samples: bool,
) -> list[Allocation]:
    """Fedorov exchange: swap chosen runs for pool candidates while the criterion improves.

    The new run's samples are chosen given the other runs, within the budget.
    """
    runs = list(chosen)
    best = _score(info, criterion, base, runs)
    for _ in range(_MAX_PASSES):
        improved = False
        for i in range(len(runs)):
            others = _merged(base, runs[:i] + runs[i + 1 :])
            for c in pool:
                a = _option(
                    info,
                    criterion,
                    c,
                    others,
                    budget=budget,
                    select_samples=select_samples,
                )
                if a is None:
                    continue
                value = criterion.score(info, others.add(a))
                if _improves(value, best):
                    runs[i], best, improved = a, value, True
                    others = _merged(base, runs[:i] + runs[i + 1 :])
        if not improved:
            break
    return runs


def _improves(value: float, best: float) -> bool:
    """Whether `value` beats `best` by more than the relative tolerance."""
    if not math.isfinite(best):
        return value > best
    return value > best + _IMPROVEMENT * max(1.0, abs(best))


def _brute_force(
    info: CandidateInformation,
    criterion: DesignCriterion,
    pool: Sequence[Candidate],
    k: int,
    *,
    base: Allocation,
    budget: float | None,
    select_samples: bool,
) -> list[Allocation]:
    """Best multiset of at most k runs within the budget, by enumeration.

    Every candidate's samples are chosen once, against `base`. Fewer than k
    runs can win under a budget (one expensive, informative experiment over
    several cheap ones). Runs are ordered by their gain alone.
    """
    options = [
        _option(info, criterion, c, base, budget=budget, select_samples=select_samples)
        for c in pool
    ]
    feasible = [a for a in options if a is not None]
    if not feasible:
        msg = f"No candidate fits into the budget {budget}"
        raise ValueError(msg)
    single = [_nan_low(_score(info, criterion, base, [a])) for a in feasible]
    s_base = criterion.score(info, base)
    best: tuple[float, tuple[int, ...]] | None = None
    for size in range(1, k + 1):
        for subset in it.combinations_with_replacement(range(len(feasible)), size):
            if budget is not None and not _fits(
                sum(feasible[i].cost for i in subset), budget
            ):
                continue
            value = _score(info, criterion, base, [feasible[i] for i in subset])
            # Strictly better: of equal designs, the one with fewer runs
            if value > s_base and (best is None or value > best[0]):
                best = (value, subset)
    if best is None:
        # Nothing adds to the criterion (non-monotone criteria): the best single run
        return [feasible[int(np.argmax(single))]]
    order = sorted(best[1], key=lambda i: single[i], reverse=True)
    return [feasible[i] for i in order]


def _design(
    info: CandidateInformation,
    criterion: DesignCriterion,
    chosen: list[Allocation],
    base: Allocation,
    scheduled: Sequence[Candidate],
    *,
    pool: Sequence[Candidate],
    prefiltered: Sequence[Candidate],
    budget: float | None,
    select_samples: bool,
    ridge: float,
) -> Design:
    """The result with its per-candidate table (score, gain, cost, chosen, scheduled, se).

    Candidates the prefilter left out, failed and scheduled ones get rows
    without a score.
    """
    names = [next(iter(run.samples)) for run in chosen]
    s_base = criterion.score(info, base)
    stochastic = callable(getattr(criterion, "score_se", None))
    outer_terms = getattr(criterion, "_outer_terms", None)
    saturated = getattr(criterion, "_saturated", None)
    terms: dict[str, Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    allocations: dict[str, Allocation] = {}
    for c in pool:
        a = _option(
            info, criterion, c, base, budget=budget, select_samples=select_samples
        )
        row: dict[str, Any] = {
            "score": math.nan,
            "gain": math.nan,
            "cost": math.nan,
            "gain_per_cost": math.nan,
            "chosen": names.count(c.name),
            "scheduled": False,
            "samples": 0.0,
            "failed": False,
            "prefiltered": False,
        }
        if a is not None:
            allocations[c.name] = a
            if stochastic:
                value, se = cast(Any, criterion).score_se(info, base.add(a))
                row["se"] = se
                if callable(outer_terms):
                    terms[c.name] = outer_terms(info, base.add(a))
                if callable(saturated):
                    row["saturated"] = bool(saturated(info, base.add(a)))
            else:
                value = criterion.score(info, base.add(a))
            inner, inner_info = _unwrapped(criterion, info)
            if isinstance(inner, _discrimination()):
                row |= inner._table_columns(inner_info, base.add(a))  # noqa: SLF001
            gain = value - s_base
            row |= {
                "score": value,
                "gain": gain,
                "cost": a.cost,
                "gain_per_cost": _per_cost(gain, a.cost),
                "samples": _sample_count(a),
            }
        rows[c.name] = row
    empty = {"chosen": 0, "scheduled": False, "samples": 0.0, "failed": False}
    for c in prefiltered:
        rows[c.name] = empty | {"prefiltered": True}
    for name in info.failed:
        rows.setdefault(name, empty | {"failed": True})
    for c in scheduled:
        if c.name not in rows:
            own = Allocation(samples={c.name: base.samples[c.name]}, cost=0.0)
            rows[c.name] = empty | {"samples": _sample_count(own)}
        rows[c.name] |= {"scheduled": True}
    if stochastic:
        _mark_ties(rows, terms, names[0])
    table = pd.DataFrame.from_dict(rows, orient="index")
    _warn_saturated(table, criterion)
    _as_flags(table, ("prefiltered", "saturated", "tied"))
    table.index.name = "candidate"
    table = table.sort_values("gain_per_cost", ascending=False, na_position="last")
    candidates = [info._candidate(n) for n in names]  # noqa: SLF001
    return Design(
        criterion=criterion,
        best=candidates[0],
        candidates=candidates,
        allocation=_merged(Allocation(samples={}, cost=0.0), chosen),
        table=table,
        ridge=ridge,
        allocations=allocations,
        information=info,
    )


def _warn_saturated(table: pd.DataFrame, criterion: DesignCriterion) -> None:
    """Warn once about the candidates whose `saturated` flag is set."""
    if saturated_rows := _flagged(table, "saturated"):
        warnings.warn(
            f"{type(criterion).__name__} is saturated for candidates "
            f"{saturated_rows}: their information gain "
            "reaches log(ESS) of the parameter samples, which are too few to "
            "resolve the design; increase the number of samples (e.g. the SMC N)",
            stacklevel=3,
            skip_file_prefixes=(_PACKAGE,),
        )


def _as_flags(table: pd.DataFrame, columns: Sequence[str]) -> None:
    """Make the given boolean columns of `table` bool (missing values False), in place."""
    for column in columns:
        if column in table.columns:
            table[column] = table[column].fillna(value=False).astype(bool)


def _flagged(table: pd.DataFrame, column: str) -> list[str]:
    """Candidates whose boolean `column` is True (none if the table has no such column)."""
    if column not in table.columns:
        return []
    mask = table[column].to_numpy(dtype=object) == True  # noqa: E712, NaN rows are False
    return [str(n) for n, m in zip(table.index, mask, strict=True) if m]


def _mark_ties(
    rows: dict[str, dict[str, Any]], terms: dict[str, Any], best: str
) -> None:
    """Set `tied` of every scored row: |score - best score| <= 2 SE of their difference.

    With per-outer-draw terms of both (common random numbers) the SE is
    that of the paired differences; otherwise sqrt(se² + se_best²)
    (conservative under common random numbers). The best row isn't tied.
    Ties are about the score, not the gain per cost the table is sorted by.
    """
    ref = rows.get(best)
    for name, row in rows.items():
        if "se" not in row:
            continue
        if ref is None or "se" not in ref or name == best:
            row["tied"] = False
            continue
        if name in terms and best in terms:
            delta, se = _paired_difference(terms[name], terms[best])
        else:
            delta = row["score"] - ref["score"]
            se = math.hypot(row["se"], ref["se"])
        row["tied"] = bool(abs(delta) <= 2 * se)


def _paired_difference(
    a: list[tuple[float, Array]], b: list[tuple[float, Array]]
) -> tuple[float, float]:
    """Difference of two stratified estimates Σ p_g mean(t_g) with paired terms, and its SE."""
    delta = 0.0
    var = 0.0
    for (p, ta), (_, tb) in zip(a, b, strict=True):
        d = ta - tb
        delta += p * float(np.mean(d))
        var += p * p * float(np.var(d, ddof=1)) / d.size
    return delta, math.sqrt(var)


def _per_cost(gain: float, cost: float) -> float:
    if math.isnan(gain):
        return math.nan
    if cost <= 0:
        return math.inf if gain > 0 else (0.0 if gain == 0 else -math.inf)
    return gain / cost
