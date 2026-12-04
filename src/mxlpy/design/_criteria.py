# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Design criteria: the general protocol and the local FIM criteria (#260)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

import pandas as pd

from mxlpy._planned import planned, todo
from mxlpy.identify import FisherInformation

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.distributions import Prior
    from mxlpy.fit._problem import Prediction
    from mxlpy.types import Array

__all__ = [
    "AOptimal",
    "DOptimal",
    "DesignCriterion",
    "EOptimal",
    "FimCriterion",
    "ModifiedE",
    "Requirement",
    "StochasticCriterion",
]

type Requirement = Literal["predictions", "jacobian"]


@planned(260)
class DesignCriterion(Protocol):
    """Scores an allocation; used by every selection routine (local, robust, Bayesian).

    Larger is better. `requires` is a prefetch hint for `batch` (missing parts
    are computed lazily). Local criteria (`uses_samples` False) raise with more
    than one parameter sample per model: wrap them in `design.Expected`.
    """

    @property
    def requires(self) -> frozenset[Requirement]:
        """What `batch` prefetches for the criterion."""
        ...

    @property
    def uses_samples(self) -> bool:
        """Whether the criterion uses several parameter samples per model."""
        ...

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Value of the criterion for an allocation (larger is better)."""
        ...


@planned(260)
class StochasticCriterion(DesignCriterion, Protocol):
    """Monte Carlo criterion with common random numbers and a standard error.

    The same draws (`seed`) are used for every candidate; the standard error is
    the `se` column of `Design.table`.
    """

    @property
    def seed(self) -> int | None:
        """Seed of the common random numbers."""
        ...

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Value and Monte Carlo standard error."""
        ...


@planned(260)
@dataclass(kw_only=True)
class FimCriterion:
    """Criterion that is a function of the (prior + candidate) Fisher information.

    With `target`, it acts on the prediction covariance C F⁻¹ Cᵀ of the target
    predictions instead of F⁻¹ (goal-oriented design).
    """

    target: Prediction | Sequence[Prediction] | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Criterion value of the information `fim` of the data plus `prior`."""
        todo(260, fim, prior)

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Criterion of prior + allocation information at the only parameter sample."""
        _check_local(self, info)
        fim = info.fisher(allocation).to_numpy()
        prior = None if info.prior is None else info.prior.to_numpy()
        if self.target is not None:
            posterior = fim if prior is None else fim + prior
            todo(260, _target_covariance(info, self.target, posterior))
        todo(260, self(fim, prior))


@planned(260)
@dataclass(kw_only=True)
class DOptimal(FimCriterion):
    """log det F via Cholesky (Ds-optimal with `target`).

    With prior information P (`batch(prior_information=, ridge=)`, the ridge
    τI is part of P) it reports ½[log det(F + P) - log det P] in nats: the
    Laplace EIG, comparable with `Eig` (Bayesian D-optimality).
    """

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Log det F, or ½[log det(F + P) - log det P] with a prior."""
        todo(260, fim, prior)


@planned(260)
@dataclass(kw_only=True)
class AOptimal(FimCriterion):
    """-tr F⁻¹; with one `target` c-optimal, with several V-optimal."""

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """-tr (F + P)⁻¹."""
        todo(260, fim, prior)


@planned(260)
@dataclass(kw_only=True)
class EOptimal(FimCriterion):
    """Smallest eigenvalue of F."""

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Smallest eigenvalue of F + P."""
        todo(260, fim, prior)


@planned(260)
@dataclass(kw_only=True)
class ModifiedE(FimCriterion):
    """-cond F."""

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Negative condition number of F + P."""
        todo(260, fim, prior)


def _check_local(criterion: DesignCriterion, info: CandidateInformation) -> None:
    """Raise if a local criterion gets several parameter samples per model."""
    todo(260, criterion.uses_samples, info.sample_weights)


def _target_covariance(
    info: CandidateInformation, target: Prediction | Sequence[Prediction], fim: Array
) -> Array:
    """C F⁻¹ Cᵀ of the target predictions (C from `info.target_jacobian`)."""
    c = info.target_jacobian(target).to_numpy()
    todo(260, c, fim)


def _prior_matrix(
    prior_information: FisherInformation | pd.DataFrame | Mapping[str, Prior] | None,
    wrt: Sequence[str],
    parameters: pd.Series,
    *,
    ridge: float,
) -> pd.DataFrame | None:
    """Prior information (wrt x wrt) + ridge τI; priors via their curvature (#258)."""
    if isinstance(prior_information, FisherInformation):
        todo(260, prior_information.matrix, ridge)
    if isinstance(prior_information, pd.DataFrame):
        todo(260, prior_information.loc[list(wrt), list(wrt)], ridge)
    todo(260, prior_information, parameters, ridge)


def _log_scale(fim: pd.DataFrame, parameters: pd.Series) -> pd.DataFrame:
    """Information about log parameters: D F D with D = diag(θ)."""
    todo(260, fim, parameters)
