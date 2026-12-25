# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Design criteria: the general protocol and the local FIM criteria (#260).

References
----------
- D-, A-, E- and modified E-optimality: Franceschini & Macchietto (2008). Model-based
  design of experiments for parameter precision: state of the art. Chem. Eng. Sci.
  63(19). https://doi.org/10.1016/j.ces.2007.11.034
- Bayesian D-optimality: Chaloner & Verdinelli (1995). Bayesian experimental design: a
  review. Stat. Sci. 10(3). https://doi.org/10.1214/ss/1177009939
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast

import numpy as np
import pandas as pd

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

# Eigenvalues below this fraction of the largest count as zero
_RTOL = 1e-12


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


@dataclass(kw_only=True)
class FimCriterion:
    """Criterion that is a function of the (prior + candidate) Fisher information.

    With `target`, it acts on the prediction covariance C F⁻¹ Cᵀ of the target
    predictions instead of F⁻¹ (goal-oriented design). A target whose
    variance the information doesn't bound (outside the range of F) scores
    -inf.
    """

    target: Prediction | Sequence[Prediction] | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Criterion value of the information `fim` of the data plus `prior`."""
        raise NotImplementedError

    def _of_covariance(self, cov: Array) -> float:
        """Criterion value of the target covariance C (F + P)⁻¹ Cᵀ."""
        raise NotImplementedError

    # Whether the criterion needs a non-singular target covariance
    _full_rank: ClassVar[bool] = False

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Criterion of prior + allocation information at the only parameter sample."""
        _check_local(self, info)
        fim = info._fisher(allocation)  # noqa: SLF001
        prior = None if info.prior is None else info.prior.to_numpy()
        if self.target is not None:
            if self._full_rank:
                _check_targets(self, info)
            posterior = fim if prior is None else fim + prior
            cov = _target_covariance(info, self.target, posterior)
            return -math.inf if cov is None else self._of_covariance(cov)
        return self(fim, prior)


def _cholesky(matrix: Array) -> Array | None:
    """Lower Cholesky factor, None if `matrix` isn't (numerically) positive definite."""
    try:
        chol = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None
    d = np.diag(chol)
    if not (
        np.isfinite(chol).all() and (d > math.sqrt(_RTOL) * d.max(initial=0.0)).all()
    ):
        return None
    return chol


def _logdet(matrix: Array) -> float:
    """Log det via Cholesky, -inf if not positive definite."""
    chol = _cholesky(matrix)
    if chol is None:
        return -math.inf
    return float(2 * np.log(np.diag(chol)).sum())


def _total(fim: Array, prior: Array | None) -> Array:
    total = np.asarray(fim, dtype=float) if prior is None else fim + prior
    return 0.5 * (total + total.T)


@dataclass(kw_only=True)
class DOptimal(FimCriterion):
    """log det F via Cholesky (Ds-optimal with `target`).

    With prior information P (`batch(prior_information=, ridge=)`, the ridge
    τI is part of P) it reports ½[log det(F + P) - log det P] in nats: the
    Laplace EIG, comparable with `Eig` (Bayesian D-optimality).
    With `target`: -log det C (F + P)⁻¹ Cᵀ.
    """

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Log det F, or ½[log det(F + P) - log det P] with a prior."""
        if prior is None:
            return _logdet(_total(fim, None))
        base = _logdet(_total(prior, None))
        if not math.isfinite(base):
            msg = "The prior information isn't positive definite, add a ridge"
            raise ValueError(msg)
        return 0.5 * (_logdet(_total(fim, prior)) - base)

    _full_rank: ClassVar[bool] = True

    def _of_covariance(self, cov: Array) -> float:
        value = _logdet(cov)
        return -value if math.isfinite(value) else -math.inf

    def _gradient(self, fim: Array, prior: Array | None = None) -> Array:
        """dΦ/dF (symmetric): F⁻¹, with a prior ½ (F + P)⁻¹ (needs a finite value)."""
        inv = np.linalg.inv(_total(fim, prior))
        return inv if prior is None else 0.5 * inv


@dataclass(kw_only=True)
class AOptimal(FimCriterion):
    """-tr F⁻¹; with one `target` c-optimal, with several V-optimal."""

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """-tr (F + P)⁻¹."""
        chol = _cholesky(_total(fim, prior))
        if chol is None:
            return -math.inf
        inv = np.linalg.inv(chol)
        return -float(np.square(inv).sum())

    def _of_covariance(self, cov: Array) -> float:
        return -float(np.trace(cov))

    def _gradient(self, fim: Array, prior: Array | None = None) -> Array:
        """dΦ/dF (symmetric): (F + P)⁻² (needs a finite value)."""
        inv = np.linalg.inv(_total(fim, prior))
        return inv @ inv


@dataclass(kw_only=True)
class EOptimal(FimCriterion):
    """Smallest eigenvalue of F (with `target`: minus the largest of the covariance)."""

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Smallest eigenvalue of F + P."""
        return float(np.linalg.eigvalsh(_total(fim, prior))[0])

    def _of_covariance(self, cov: Array) -> float:
        return -float(np.linalg.eigvalsh(cov)[-1])


@dataclass(kw_only=True)
class ModifiedE(FimCriterion):
    """-cond F (with `target`: of the target covariance)."""

    def __call__(self, fim: Array, prior: Array | None = None) -> float:
        """Negative condition number of F + P."""
        return _neg_cond(_total(fim, prior))

    _full_rank: ClassVar[bool] = True

    def _of_covariance(self, cov: Array) -> float:
        return _neg_cond(cov)


def _neg_cond(matrix: Array) -> float:
    ev = np.linalg.eigvalsh(matrix)
    if ev[-1] <= 0 or ev[0] <= _RTOL * ev[-1]:
        return -math.inf
    return -float(ev[-1] / ev[0])


def _check_targets(criterion: FimCriterion, info: CandidateInformation) -> None:
    """Raise if the targets' covariance is singular whatever the design.

    More targets than `wrt` names, or targets whose Jacobians are linearly
    dependent (or zero), have a singular covariance for every design, so
    log det / cond can't rank designs.
    """
    c = info.target_jacobian(cast(Any, criterion.target)).to_numpy()
    name = type(criterion).__name__
    if c.shape[0] > len(info.wrt):
        msg = (
            f"{name} needs at most as many targets as wrt names "
            f"({c.shape[0]} > {len(info.wrt)}); use AOptimal for many targets"
        )
        raise ValueError(msg)
    if np.linalg.matrix_rank(c) < c.shape[0]:
        msg = (
            f"The targets of {name} are linearly dependent or don't depend on "
            "wrt, so their covariance is singular for every design"
        )
        raise ValueError(msg)


def _check_local(criterion: DesignCriterion, info: CandidateInformation) -> None:
    """Raise if a local criterion gets several parameter samples per model."""
    if criterion.uses_samples:
        return
    if several := sorted(k for k, w in info.sample_weights.items() if len(w) > 1):
        name = type(criterion).__name__
        models = "" if several == [""] else f" (models {several})"
        msg = (
            f"{name} is a local criterion and got several parameter samples{models}; "
            f"wrap it in design.Expected({name}(...)) to average over them"
        )
        raise ValueError(msg)


def _target_covariance(
    info: CandidateInformation, target: Prediction | Sequence[Prediction], fim: Array
) -> Array | None:
    """C F⁻¹ Cᵀ of the target predictions (C from `info.target_jacobian`).

    None if a target isn't bounded by `fim` (C has a part in the null space
    of F). Pseudo-inverse otherwise.
    """
    c = info.target_jacobian(target).to_numpy()
    ev, vecs = np.linalg.eigh(_total(fim, None))
    keep = ev > _RTOL * ev.max(initial=0.0)
    null = vecs[:, ~keep]
    scale = max(float(np.abs(c).max(initial=0.0)), 1e-300)
    if null.size and np.abs(c @ null).max() > 1e-8 * scale:
        return None
    v = vecs[:, keep]
    cov = (c @ v) / ev[keep] @ (c @ v).T
    return 0.5 * (cov + cov.T)


def _prior_matrix(
    prior_information: FisherInformation | pd.DataFrame | Mapping[str, Prior] | None,
    wrt: Sequence[str],
    parameters: pd.Series,
    *,
    ridge: float,
    log: set[str],
) -> pd.DataFrame | None:
    """Prior information (wrt x wrt) + ridge τI in the design's units.

    Names of an information matrix outside `wrt` are marginalised out (Schur
    complement); missing `wrt` names get zero information. Priors contribute
    their curvature at `parameters` (#258); priors on other names are
    independent of `wrt` and ignored. `parameters` holds the nominal values
    of `wrt`, `log` the names whose information is about their log10.
    """
    if not (math.isfinite(ridge) and ridge >= 0):
        msg = f"ridge must be finite and non-negative, not {ridge}"
        raise ValueError(msg)
    names = list(wrt)
    if prior_information is None:
        matrix = None
    elif isinstance(prior_information, FisherInformation):
        fi = prior_information
        # To natural units, then to the design's
        values = _as_dict(fi.parameters)
        own = fi.matrix
        factors = pd.Series(
            [
                1 / (values[k] * math.log(10)) if k in fi.log_parameters else 1.0
                for k in own.index
            ],
            index=own.index,
        )
        natural = own * np.outer(factors, factors)
        matrix = _to_units(_marginal(natural, names), parameters, log)
    elif isinstance(prior_information, pd.DataFrame):
        m = prior_information
        if not (m.index.equals(m.columns) or set(m.index) == set(m.columns)):
            msg = "Prior information must be a square matrix labelled by name"
            raise ValueError(msg)
        m = m.loc[list(m.columns), list(m.columns)].astype(float)
        if not np.isfinite(m.to_numpy()).all():
            msg = "Prior information must be finite"
            raise ValueError(msg)
        # A labelled matrix is in the design's units already
        matrix = _marginal(m, names)
    else:
        matrix = _to_units(
            _prior_curvature(prior_information, names, parameters), parameters, log
        )
    if matrix is None and ridge == 0:
        return None
    out = pd.DataFrame(0.0, index=names, columns=names) if matrix is None else matrix
    return out + ridge * pd.DataFrame(np.eye(len(names)), index=names, columns=names)


def _marginal(matrix: pd.DataFrame, wrt: Sequence[str]) -> pd.DataFrame:
    """Information about `wrt` with the other names of `matrix` marginalised out."""
    inside = [k for k in matrix.index if k in wrt]
    outside = [k for k in matrix.index if k not in wrt]
    a = matrix.loc[inside, inside].to_numpy()
    if outside:
        b = matrix.loc[inside, outside].to_numpy()
        c = matrix.loc[outside, outside].to_numpy()
        a = a - b @ np.linalg.pinv(c, hermitian=True) @ b.T
    full = pd.DataFrame(0.0, index=list(wrt), columns=list(wrt))
    full.loc[inside, inside] = 0.5 * (a + a.T)
    return full


def _prior_curvature(
    prior: Mapping[str, Prior], wrt: Sequence[str], parameters: pd.Series
) -> pd.DataFrame:
    """Curvature JᵀJ (natural units) of the priors of `wrt` names at `parameters`."""
    from mxlpy.fit.penalties import PriorPenalty  # noqa: PLC0415
    from mxlpy.identify._fisher import _prior_rows  # noqa: PLC0415

    names = list(wrt)
    used = {k: v for k, v in prior.items() if k in names}
    if not used:
        return pd.DataFrame(0.0, index=names, columns=names)
    nominal = _as_dict(parameters)
    values = {k: nominal[k] for k in names}
    rows, _ = _prior_rows([PriorPenalty(used)], values, pd.Index([], name="observable"))
    return pd.DataFrame(rows.T @ rows, index=names, columns=names)


def _to_units(
    matrix: pd.DataFrame, parameters: pd.Series, log: set[str]
) -> pd.DataFrame:
    """Natural-unit information about `matrix`'s names in the design's units."""
    values = _as_dict(parameters)
    return _log_scale(
        matrix, pd.Series({k: values[k] for k in matrix.index if k in log}, dtype=float)
    )


def _log_scale(fim: pd.DataFrame, parameters: pd.Series) -> pd.DataFrame:
    """Information about log10 parameters: D F D with D = diag(θ ln10).

    Only the names in `parameters` are scaled (the log parameters).
    """
    values = _as_dict(parameters)
    d = np.array([values[k] * math.log(10) if k in values else 1.0 for k in fim.index])
    return fim * np.outer(d, d)


def _as_dict(values: pd.Series) -> dict[str, float]:
    return {str(k): float(v) for k, v in values.items()}
