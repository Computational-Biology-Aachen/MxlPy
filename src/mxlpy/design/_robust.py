# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Robust / pseudo-Bayesian criteria over parameter uncertainty (#262).

References
----------
- Unscented transform: Julier & Uhlmann (2004). Unscented filtering and nonlinear
  estimation. Proc. IEEE 92(3). https://doi.org/10.1109/JPROC.2003.823141
- Sigma points in experimental design: Schenkendorf, Kremling & Mangold (2009). Optimal
  experimental design with the sigma point method. IET Syst. Biol. 3(1).
  https://doi.org/10.1049/iet-syb:20080094
- CVaR: Rockafellar & Uryasev (2000). Optimization of conditional value-at-risk. J. Risk
  2(3). https://doi.org/10.21314/JOR.2000.038
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from mxlpy.identify import FisherInformation

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mxlpy.design._criteria import DesignCriterion, Requirement
    from mxlpy.design._information import Allocation, CandidateInformation

__all__ = ["Expected", "SigmaPoints"]

# Relative tolerance of the symmetry / positive semi-definiteness checks of a
# covariance matrix
_COV_RTOL = 1e-8


@dataclass(kw_only=True)
class Expected:
    """Average or bound any criterion over parameter samples (MCMC, SMC, ensembles, sigma points).

    Also wraps discrimination criteria (expectation over every model's
    samples). The Laplace EIG is `DOptimal` with prior information.

    Parameters
    ----------
    criterion
        The criterion evaluated at every parameter sample: a local criterion
        (`uses_samples` False)
    aggregate
        `"mean"` (default): weighted mean of the criterion values. As
        `DOptimal` scores are log det F, this is E[log det F] (PopED's API
        criterion), not log E[det F]. A float q in [0, 1]: the lower-tail
        CVaR, the weighted mean of the worst q of the probability mass
        (0.0: the worst case over the samples with positive weight, 1.0:
        the mean)

    Notes
    -----
    Samples with weight 0 are skipped, a NaN value counts as -inf, and -inf
    at any sample with positive weight makes the aggregate -inf (a design
    uninformative at a plausible parameter set is bad).

    With several models, sample i of every model is paired, weighted by the
    product of their weights: an estimate of the expectation under the
    product of the models' distributions, valid if every model's samples
    were drawn independently of the others'. A model with one sample is
    paired with every sample; all models with several samples need the same
    number of them (resample to a common size).

    """

    criterion: DesignCriterion
    aggregate: Literal["mean"] | float = "mean"

    def __post_init__(self) -> None:
        """Check the criterion and the aggregate."""
        if self.criterion.uses_samples:
            msg = (
                f"Expected wraps local criteria; {type(self.criterion).__name__} "
                "already uses the parameter samples"
            )
            raise TypeError(msg)
        aggregate = self.aggregate
        if isinstance(aggregate, str):
            if aggregate != "mean":
                msg = (
                    f"aggregate must be 'mean' or a float in [0, 1], not {aggregate!r}"
                )
                raise ValueError(msg)
        elif isinstance(aggregate, bool) or not isinstance(aggregate, int | float):
            msg = f"aggregate must be 'mean' or a float in [0, 1], not {aggregate!r}"
            raise TypeError(msg)
        elif not 0.0 <= aggregate <= 1.0:
            msg = f"aggregate must be 'mean' or a float in [0, 1], not {aggregate!r}"
            raise ValueError(msg)

    @property
    def requires(self) -> frozenset[Requirement]:
        """The wrapped criterion's requirements."""
        return self.criterion.requires

    @property
    def uses_samples(self) -> bool:
        """Always True: the criterion runs over the parameter samples."""
        return True

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Aggregate of the wrapped criterion over the weighted samples.

        With several models (discrimination criteria) the samples are paired:
        sample i of every model, weighted by the product of their sample
        weights (see the class notes).
        """
        weights = _joint_weights(info)
        used = np.flatnonzero(weights > 0)
        values = np.array(
            [self.criterion.score(_at_sample(info, int(i)), allocation) for i in used]
        )
        return _aggregate(values, weights[used], self.aggregate)


class SigmaPoints:
    """2p+1 weighted parameter samples from a FIM or covariance (unscented transform).

    Implements `fit.Posterior`, so it can be passed as `parameters=` of every
    design function (unscented transform, Schenkendorf 2009). The points are
    the centre, then centre ± sqrt(p + kappa) times the columns of the
    symmetric square root of the covariance, in the covariance's units
    (log10 for log names); `samples()` returns them in natural units.

    Parameters
    ----------
    fim
        Fisher information (its covariance, the pseudo-inverse, in the units
        of its `log_parameters`) or a covariance matrix (index and columns:
        the names of `parameters`)
    parameters
        Centre of the points (natural units); required with a covariance
        matrix, defaults to `fim.parameters` for a `FisherInformation`
    kappa
        Spread parameter of the unscented transform, >= 0: the centre has
        weight kappa / (p + kappa), and the points lie sqrt(p + kappa)
        standard deviations from it. The centre is always the first sample,
        even with weight 0 (the design's log / linear units are decided at
        the first sample)
    log
        Covariance matrix only: names whose entries are about their log10
        (the others are linear). A `FisherInformation`'s units are its
        `log_parameters`

    """

    def __init__(
        self,
        fim: FisherInformation | pd.DataFrame,
        *,
        parameters: pd.Series | None = None,
        kappa: float = 0.0,
        log: Iterable[str] = (),
    ) -> None:
        """Sigma points around the estimate of `fim`."""
        log_names = set(log)
        if isinstance(fim, FisherInformation):
            if log_names:
                msg = (
                    "log= is only for a covariance matrix; the units of a "
                    "FisherInformation are its log_parameters"
                )
                raise ValueError(msg)
            cov = fim.covariance
            centre = fim.parameters if parameters is None else parameters
            log_names = set(fim.log_parameters)
            if (rank := fim.rank) < cov.shape[0]:
                warnings.warn(
                    f"The Fisher information has rank {rank} < {cov.shape[0]}: its "
                    "covariance is a pseudo-inverse, so the sigma points have no "
                    "spread in the non-identifiable directions; pass a regularised "
                    "covariance with parameters= to spread them",
                    stacklevel=2,
                )
        else:
            if parameters is None:
                msg = "A covariance matrix needs parameters= (the centre of the points)"
                raise ValueError(msg)
            cov, centre = fim, parameters
        if not (math.isfinite(kappa) and kappa >= 0):
            msg = f"kappa must be finite and non-negative, not {kappa}"
            raise ValueError(msg)
        names = [str(k) for k in centre.index]
        self.kappa = float(kappa)
        self._centre = centre.astype(float)
        self._covariance = _aligned_covariance(cov, names)
        points = _points(self._centre, self._covariance, log_names, self.kappa)
        self._samples = points
        p = len(names)
        self._weights = pd.Series(
            [self.kappa / (p + self.kappa)] + [0.5 / (p + self.kappa)] * (2 * p),
            index=points.index,
        )

    def samples(self) -> pd.DataFrame:
        """The 2p+1 points (rows) in natural units, the centre first."""
        return self._samples.copy()

    def weights(self) -> pd.Series:
        """Unscented-transform weights, summing to 1."""
        return self._weights.copy()


def _aligned_covariance(cov: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """`cov` in the order of `names`; raises unless its index and columns are `names`."""
    if not names:
        msg = "SigmaPoints need at least one parameter"
        raise ValueError(msg)
    if len(set(names)) != len(names):
        msg = f"The parameters list a name twice: {names}"
        raise ValueError(msg)
    index, columns = (
        [str(k) for k in cov.index],
        [str(k) for k in cov.columns],
    )
    if (
        len(index) != len(names)
        or set(index) != set(names)
        or len(columns) != len(names)
        or set(columns) != set(names)
    ):
        msg = (
            "The index and columns of the covariance must be the parameter names "
            f"{names}, not {index} / {columns}"
        )
        raise ValueError(msg)
    out = cov.copy()
    out.index, out.columns = index, columns
    return out.loc[names, names].astype(float)


def _points(
    centre: pd.Series, cov: pd.DataFrame, log: set[str], kappa: float
) -> pd.DataFrame:
    """Centre, then centre ± sqrt(p + kappa) S_j, in natural units."""
    names = list(cov.columns)
    if unknown := sorted(log - set(names)):
        msg = f"log names {unknown} aren't parameters ({names})"
        raise ValueError(msg)
    values = centre.to_numpy()
    if not np.isfinite(values).all():
        msg = "The centre of the sigma points must be finite"
        raise ValueError(msg)
    is_log = np.array([n in log for n in names])
    if (values[is_log] <= 0).any():
        bad = [n for n, v in zip(names, values, strict=True) if n in log and v <= 0]
        msg = f"log names need a positive centre, not {bad}"
        raise ValueError(msg)
    root = _symmetric_sqrt(cov.to_numpy())
    p = len(names)
    u = np.where(is_log, np.log10(np.where(is_log, values, 1.0)), values)
    spread = math.sqrt(p + kappa) * root.T  # row j: sqrt(p + kappa) S_j
    rows = np.vstack([u, u + spread, u - spread])
    rows[:, is_log] = 10.0 ** rows[:, is_log]
    return pd.DataFrame(rows, columns=names)


def _symmetric_sqrt(cov: np.ndarray) -> np.ndarray:
    """Symmetric square root S (S S = cov) of a positive semi-definite matrix."""
    if not np.isfinite(cov).all():
        msg = "The covariance must be finite"
        raise ValueError(msg)
    scale = float(np.abs(cov).max(initial=0.0))
    if np.abs(cov - cov.T).max(initial=0.0) > _COV_RTOL * scale:
        msg = "The covariance must be symmetric"
        raise ValueError(msg)
    ev, vec = np.linalg.eigh((cov + cov.T) / 2)
    if ev.min(initial=0.0) < -_COV_RTOL * max(float(ev.max(initial=0.0)), 0.0):
        msg = (
            f"The covariance must be positive semi-definite (smallest eigenvalue "
            f"{ev.min():.3g})"
        )
        raise ValueError(msg)
    return (vec * np.sqrt(np.clip(ev, 0.0, None))) @ vec.T


def _joint_weights(info: CandidateInformation) -> np.ndarray:
    """Weight of every joint sample index (product over the models).

    One-sample models are paired with every index; the others need the same
    number of samples.
    """
    counts = {m: len(info.sample_weights[m]) for m in info.models}
    several = {m: n for m, n in counts.items() if n > 1}
    if len(set(several.values())) > 1:
        msg = (
            f"Models with several parameter samples need the same number of them "
            f"(got {several}); resample them to a common size"
        )
        raise ValueError(msg)
    n = next(iter(several.values()), 1)
    weights = np.ones(n)
    for m in several:
        weights *= info.sample_weights[m].to_numpy(dtype=float)
    return weights


def _at_sample(info: CandidateInformation, sample: int) -> CandidateInformation:
    """A view of `info` restricted to one parameter sample per model (shares the cache).

    Sample `sample` of every model with several samples, the only sample of
    the others, each with weight 1. The view shares the parent's prediction,
    Jacobian and target-Jacobian caches and `failed` (by reference; its
    sample 0 is translated to the parent's row), so computations in the
    view are written back. Views are cached in the parent per sample.
    """
    key = ("at-sample", sample)
    cached = info._cache.get(key)  # noqa: SLF001
    # A view copies the prior information: rebuild it if that changed since
    if (
        cached is not None
        and cached.prior is info.prior
        and cached.model_prior is info.model_prior
    ):
        return cached
    rows: dict[str, int] = {}
    samples: dict[str, pd.DataFrame] = {}
    for m in info.models:
        frame = info._samples[m]  # noqa: SLF001
        if len(frame) == 1:
            row = 0
        elif 0 <= sample < len(frame):
            row = sample
        else:
            msg = f"Model {m!r} has {len(frame)} parameter samples, not {sample + 1}"
            raise IndexError(msg)
        rows[m] = info._row(m, row)  # noqa: SLF001
        samples[m] = frame.iloc[[row]].reset_index(drop=True)
    view = replace(
        info,
        sample_weights={m: pd.Series([1.0]) for m in info.models},
        _samples=samples,
        _sample_rows=rows,
        _cache={},
    )
    info._cache[key] = view  # noqa: SLF001
    return view


def _aggregate(
    values: np.ndarray,
    weights: np.ndarray,
    aggregate: Literal["mean"] | float,
) -> float:
    """Weighted mean or lower-tail CVaR of criterion values.

    Samples with weight 0 are skipped, NaN counts as -inf, and -inf at a
    sample with positive weight (within the CVaR tail) makes the result -inf.
    """
    keep = weights > 0
    if not keep.any():
        msg = "No parameter sample has a positive weight"
        raise ValueError(msg)
    v = np.where(np.isnan(values[keep]), -math.inf, values[keep])
    w = weights[keep] / weights[keep].sum()
    if aggregate in {"mean", 1.0}:
        return _weighted_mean(v, w)
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    if aggregate == 0.0:
        return float(v[0])
    before = np.cumsum(w) - w
    take = np.clip(float(aggregate) - before, 0.0, w)
    tail = take > 0
    return _weighted_mean(v[tail], take[tail])


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean of values with positive weights; -inf if any value is -inf."""
    if np.isneginf(values).any():
        return -math.inf
    return float(weights @ values / weights.sum())
