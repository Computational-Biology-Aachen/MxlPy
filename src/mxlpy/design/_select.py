# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Selection of experiments: greedy + Fedorov exchange under a budget (#260)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mxlpy._planned import planned, todo
from mxlpy.design._criteria import _prior_matrix
from mxlpy.design._information import Allocation, CandidateInformation, information

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from mxlpy import fit, identify
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import DesignCriterion
    from mxlpy.distributions import Prior
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.select import Selection
    from mxlpy.types import AnyModel

__all__ = ["Design", "batch", "next_experiment"]


@planned(260)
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
        The chosen candidates in order (`optimise`: the distinct local optima)
    allocation
        The chosen samples per candidate
    table
        One row per candidate: score, gain, cost, gain per cost, chosen,
        scheduled (and `se` for stochastic criteria)
    history
        Criterion per iteration and start (continuous `optimise`), else None

    """

    criterion: DesignCriterion
    best: Candidate
    candidates: list[Candidate]
    allocation: Allocation
    table: pd.DataFrame
    history: pd.DataFrame | None = None


def batch(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    k: int,
    criterion: DesignCriterion,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    prior_information: identify.FisherInformation
    | pd.DataFrame
    | Mapping[str, Prior]
    | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
    prefilter: tuple[DesignCriterion, int] | None = None,
    select_samples: bool = True,
    exchange: bool = True,
    runner: Any | None = None,
) -> Design:
    """Batch of k experiments: greedy by gain per cost + Fedorov exchange (brute force if tiny).

    Parameters
    ----------
    model, parameters, model_weights, wrt, noise, runner
        As in `design.information`
    candidates
        Candidate experiments to choose from
    k
        Number of experiments
    criterion
        Design criterion (larger is better)
    prior_information
        Information already available: a `FisherInformation`, a labelled
        matrix or priors (converted to their information)
    ridge
        τ added to the diagonal of the prior information
    scheduled
        Committed, not yet measured experiments: they add their information at
        zero cost and are never exchanged; `Design.table` marks them
    budget
        Maximum total cost (setup + samples) of the chosen experiments
    prefilter
        `(cheap, n)`: keep the n best candidates by `cheap` before scoring with
        an expensive `criterion` (profile criteria, `Eig`)
    select_samples
        Choose the time points / observables within a candidate (relaxed
        weights + rounding); False measures every sample of a candidate
    exchange
        Improve the greedy batch by Fedorov exchange

    """
    pool = list(candidates)
    fixed = _scheduled(scheduled)
    info = information(
        model,
        parameters,
        [*pool, *fixed],
        model_weights=model_weights,
        wrt=wrt,
        noise=noise,
        runner=runner,
    )
    info.prior = _prior_matrix(
        prior_information,
        info.wrt,
        info.parameters(info.models[0]).iloc[0],
        ridge=ridge,
    )
    base = Allocation.whole(fixed)
    if prefilter is not None:
        # Same information, prior and scheduled experiments as the main pass
        pool = _apply_prefilter(info, pool, prefilter, base=base)
    info.prefetch(criterion.requires)
    if _is_tiny(pool, k):
        chosen = _brute_force(info, criterion, pool, k, base=base, budget=budget)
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
        if exchange:
            chosen = _exchange(info, criterion, pool, chosen, base=base, budget=budget)
    todo(260, _design(info, criterion, chosen, base, fixed))


def next_experiment(
    model: AnyModel | Mapping[str, tuple[AnyModel, fit.Fit]] | Selection,
    parameters: Mapping[str, float] | fit.Fit | pd.DataFrame | fit.Posterior | None,
    candidates: Sequence[Candidate],
    *,
    model_weights: Mapping[str, float] | None = None,
    criterion: DesignCriterion,
    wrt: list[str] | None = None,
    noise: NoiseLike | None = None,
    prior_information: identify.FisherInformation
    | pd.DataFrame
    | Mapping[str, Prior]
    | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
    prefilter: tuple[DesignCriterion, int] | None = None,
    select_samples: bool = True,
    runner: Any | None = None,
) -> Design:
    """The single best next experiment (`batch(k=1)` without exchange)."""
    todo(
        260,
        batch(
            model,
            parameters,
            candidates,
            model_weights=model_weights,
            k=1,
            criterion=criterion,
            wrt=wrt,
            noise=noise,
            prior_information=prior_information,
            ridge=ridge,
            scheduled=scheduled,
            budget=budget,
            prefilter=prefilter,
            select_samples=select_samples,
            exchange=False,
            runner=runner,
        ),
    )


def _scheduled(scheduled: Sequence[Candidate] | Design | None) -> list[Candidate]:
    """Committed candidates (of a previous design or given)."""
    if isinstance(scheduled, Design):
        todo(260, scheduled.candidates)
    todo(260, scheduled)


def _apply_prefilter(
    info: CandidateInformation,
    pool: list[Candidate],
    prefilter: tuple[DesignCriterion, int],
    *,
    base: Allocation,
) -> list[Candidate]:
    """The n best candidates by their gain per cost under the cheap criterion.

    Gains are relative to the scheduled experiments (and the prior), so a
    single candidate's singular information doesn't tie the ranking.
    """
    cheap, n = prefilter
    info.prefetch(cheap.requires)
    options = [Allocation.whole([c]) for c in pool]
    scores = [_gain(info, cheap, base, a) / max(a.cost, 1e-300) for a in options]
    todo(260, scores, n)


def _is_tiny(pool: Sequence[Candidate], k: int) -> bool:
    """Whether brute force over all k-subsets is cheap enough."""
    todo(260, pool, k)


def _gain(
    info: CandidateInformation,
    criterion: DesignCriterion,
    current: Allocation,
    added: Allocation,
) -> float:
    """Criterion gain of adding `added` to `current`."""
    todo(
        260,
        criterion.score(info, current.add(added)) - criterion.score(info, current),
    )


def _select_samples(
    info: CandidateInformation,
    criterion: DesignCriterion,
    candidate: Candidate,
    current: Allocation,
    *,
    budget: float | None,
) -> Allocation:
    """Samples (times x observables) within one candidate: relaxed weights + rounding.

    Respects `replicates`, `min_spacing` and the remaining budget.
    """
    todo(260, info, criterion, candidate, current, budget)


def _greedy(
    info: CandidateInformation,
    criterion: DesignCriterion,
    pool: Sequence[Candidate],
    k: int,
    *,
    base: Allocation,
    budget: float | None,
    select_samples: bool,
) -> Allocation:
    """Add the candidate with the best gain per cost k times."""
    current = base
    options = [
        _select_samples(info, criterion, c, current, budget=budget)
        if select_samples
        else Allocation.whole([c])
        for c in pool
    ]
    gains = [_gain(info, criterion, current, a) / max(a.cost, 1e-300) for a in options]
    todo(260, gains, k)


def _exchange(
    info: CandidateInformation,
    criterion: DesignCriterion,
    pool: Sequence[Candidate],
    chosen: Allocation,
    *,
    base: Allocation,
    budget: float | None,
) -> Allocation:
    """Fedorov exchange: swap chosen for unchosen candidates while the criterion improves."""
    todo(260, info, criterion, pool, chosen, base, budget)


def _brute_force(
    info: CandidateInformation,
    criterion: DesignCriterion,
    pool: Sequence[Candidate],
    k: int,
    *,
    base: Allocation,
    budget: float | None,
) -> Allocation:
    """Best k-subset within the budget by enumeration."""
    todo(260, info, criterion, pool, k, base, budget)


def _design(
    info: CandidateInformation,
    criterion: DesignCriterion,
    chosen: Allocation,
    base: Allocation,
    scheduled: Sequence[Candidate],
) -> Design:
    """The result with its per-candidate table (score, gain, cost, chosen, scheduled, se)."""
    todo(260, info, criterion, chosen, base, scheduled)
