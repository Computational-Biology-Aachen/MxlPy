# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Frequentist model-discrimination designs (#261).

Every criterion compares the predictions of two rival models at the selected
samples of an allocation (rows (candidate, time, observable), r replicates
each): the difference d = y_a - y_b at the nominal (fitted) parameters, the
measurement variances sigma_a², sigma_b² of the noise at each model's prediction, and
for `BuzziFerraris` / `BoxHill` the parameter uncertainty of each model from
its prior information P_m (the information of the data it was fitted to, in
the design's units). The model-weighted sum over all pairs is the score.

References
----------
- `HunterReiner`: Hunter & Reiner (1965). Designs for discriminating between two rival
  models. Technometrics 7(3). https://doi.org/10.1080/00401706.1965.10490265
- `BuzziFerraris`: Buzzi-Ferraris, Forzatti & Canu (1990). An improved version of a
  sequential design criterion for discriminating among rival multiresponse models. Chem.
  Eng. Sci. 45(2). https://doi.org/10.1016/0009-2509(90)87034-P
- `BoxHill`: Box & Hill (1967). Discrimination among mechanistic models. Technometrics
  9(1). https://doi.org/10.1080/00401706.1967.10490441
- `RobustMaxMin`: Stegmaier, Skanda & Lebiedz (2013). Robust optimal design of
  experiments for model discrimination using an interactive software tool. PLoS ONE
  8(2), e55723. https://doi.org/10.1371/journal.pone.0055723
"""

from __future__ import annotations

import contextlib
import math
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import optimize, stats

from mxlpy.design._criteria import _RTOL, _check_local, _cholesky
from mxlpy.design._information import (
    _aligned,
    _evaluation_values,
    _local_names,
    _predict,
    _SimulationFailedError,
    _with_sample,
)
from mxlpy.design._select import _PACKAGE, batch
from mxlpy.fit._problem import (
    _joint,
    condition_losses,
    is_likelihood,
    setup_problem,
)
from mxlpy.fit.losses import as_noise
from mxlpy.fit.penalties import Penalty

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from mxlpy import fit
    from mxlpy.design._candidate import Candidate
    from mxlpy.design._criteria import DesignCriterion, Requirement
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.design._select import Design, PriorInformation
    from mxlpy.distributions import Prior
    from mxlpy.fit._gradient import Transform
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.minimizers.abstract import Bounds
    from mxlpy.select import Selection
    from mxlpy.types import AnyModel, Array

__all__ = [
    "BoxHill",
    "BuzziFerraris",
    "DiscriminationCriterion",
    "HunterReiner",
    "KullbackLeibler",
    "RobustMaxMin",
    "discriminate",
]

# Central finite-difference step of the robust inner problem (in the log /
# linear coordinates of the parameters)
_FD_STEP = 1e-4
# Iteration limit of the robust inner problem
_MAX_ITER = 100


@dataclass(kw_only=True)
class DiscriminationCriterion:
    """Scores how well an allocation separates rival models (weighted by model weights).

    Needs the model axis of `CandidateInformation` (several models): the
    score is Σ_{a<b} w_a w_b · pair(a, b) with the normalised model weights
    `info.model_weights`. Local: one parameter sample per model.
    """

    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions", "jacobian"}), init=False, repr=False
    )
    uses_samples: bool = field(default=False, init=False, repr=False)

    def pair(
        self,
        info: CandidateInformation,
        allocation: Allocation,
        a: str,
        b: str,
    ) -> float:
        """Separation of models `a` and `b` by the allocation."""
        raise NotImplementedError

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Model-weighted sum of the pairwise separations."""
        return float(sum(self._terms(info, allocation).values()))

    def _terms(
        self, info: CandidateInformation, allocation: Allocation
    ) -> dict[str, float]:
        """w_a w_b · pair(a, b) of every pair with positive weights, by `"a vs b"`."""
        _check_local(self, info)
        w = info.model_weights
        active = [m for m in info.models if float(w.loc[m]) > 0]
        if len(active) < 2:  # noqa: PLR2004
            name = type(self).__name__
            msg = (
                f"{name} needs at least two rival models with positive weight, "
                f"got {active}"
            )
            raise ValueError(msg)
        return {
            f"{a} vs {b}": float(w.loc[a])
            * float(w.loc[b])
            * self.pair(info, allocation, a, b)
            for i, a in enumerate(active)
            for b in active[i + 1 :]
        }

    def _uses_prior(self) -> bool:
        """Whether the criterion uses the rivals' prior information."""
        return False

    def _check_design(self, info: CandidateInformation, allocation: Allocation) -> None:
        """Warn about a chosen design (scheduled + chosen samples); nothing by default."""

    def _table_columns(
        self, info: CandidateInformation, allocation: Allocation
    ) -> dict[str, float]:
        """Extra `Design.table` columns: the weighted pair terms (sum = score)."""
        if type(self).pair is DiscriminationCriterion.pair:
            # Not pairwise (e.g. the mutual information of ModelEig)
            return {}
        return self._terms(info, allocation)


@dataclass(kw_only=True)
class HunterReiner(DiscriminationCriterion):
    """Sum of squared, noise-scaled prediction differences (Hunter & Reiner 1965).

    Σ r d² / sigma_mean² over the selected samples, sigma_mean² = ½(sigma_a² + sigma_b²); the
    parameters are taken as known (no parameter uncertainty).
    """

    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Σ r (y_a - y_b)² / sigma_mean² over the selected samples."""
        rows = _difference(info, allocation, a, b)
        return float(np.sum(rows.r * rows.d**2 / rows.mean_variance))


@dataclass(kw_only=True)
class KullbackLeibler(DiscriminationCriterion):
    """Jeffreys (symmetrised Kullback-Leibler) divergence of the measurement distributions.

    KL(a‖b) + KL(b‖a) of the Gaussian noise distributions N(y_m, sigma_m²) at
    the nominal parameters, per replicate:
    ½(sigma_a²/sigma_b² + sigma_b²/sigma_a²) - 1 + ½ d² (1/sigma_a² + 1/sigma_b²). With a relative
    noise the two models predict different variances, which separates them
    too (the first term); with constant noise it equals `HunterReiner`.
    Parameter uncertainty isn't included (see `BoxHill`).
    """

    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Symmetrised Gaussian KL divergence of the two measurement distributions."""
        rows = _difference(info, allocation, a, b)
        return float(np.sum(rows.r * _jeffreys_terms(rows)))


@dataclass(kw_only=True)
class BuzziFerraris(DiscriminationCriterion):
    """Prediction differences relative to their covariance (Buzzi-Ferraris et al. 1990, default).

    dᵀ (2Σ̄/r + V_a + V_b)⁻¹ d with Σ̄ = diag(½(sigma_a² + sigma_b²)) and the
    parameter-induced prediction covariances V_m = J_m P_m⁻¹ J_mᵀ, P_m the
    prior information of model m (`prior_information=` per model: the
    information of the data it was fitted to).

    Computed as min_δ ‖L(d - [J_a, J_b] δ)‖² + δᵀ diag(P_a, P_b) δ,
    L = (2Σ̄/r)^(-1/2), which equals the formula for positive-definite P and
    is its limit for singular or missing prior information: directions of
    the parameters no data determines can absorb any difference (they are
    refitted), so with no prior information a design scores 0 until it has
    more samples than the rivals have free parameters together.
    """

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """dᵀ (2Σ̄/r + V_a + V_b)⁻¹ d with the parameter-induced covariances V."""
        rows = _difference(info, allocation, a, b, jacobian=True)
        lhs, rhs = _bf_system(info, rows, a, b)
        if not len(rhs):
            return 0.0
        delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        return float(np.sum(np.square(rhs - lhs @ delta)))

    def _uses_prior(self) -> bool:
        return True

    def _check_design(self, info: CandidateInformation, allocation: Allocation) -> None:
        """Warn if no pair is separated beyond what noise and parameters explain.

        Buzzi-Ferraris' rule: a pair value at most the number of independent
        samples (selected samples minus the parameter directions without
        prior information that they determine) is what indistinguishable
        models give on average.
        """
        w = info.model_weights
        active = [m for m in info.models if float(w.loc[m]) > 0]
        pairs = {
            (a, b): (
                self.pair(info, allocation, a, b),
                _bf_dof(info, _difference(info, allocation, a, b, jacobian=True), a, b),
            )
            for i, a in enumerate(active)
            for b in active[i + 1 :]
        }
        if pairs and all(value <= dof for value, dof in pairs.values()):
            detail = ", ".join(
                f"{a} vs {b}: {value:.3g} <= {dof}"
                for (a, b), (value, dof) in pairs.items()
            )
            warnings.warn(
                "No pair of models is separated beyond what the noise and their "
                f"parameter uncertainty explain ({detail}): the design can't "
                "discriminate them",
                skip_file_prefixes=(_PACKAGE,),
            )


@dataclass(kw_only=True)
class BoxHill(DiscriminationCriterion):
    """Jeffreys divergence of the predictive distributions (Box & Hill 1967).

    The upper bound of the expected entropy change of the model
    probabilities: per pair the Jeffreys divergence of N(y_m, S_m), with
    S_m = Σ_m/r + V_m the covariance of the replicate means (noise at
    model m's prediction plus V_m = J_m P_m⁻¹ J_mᵀ, multivariate over the
    selected samples), plus (r - 1) times the variance term of the
    replicate scatter (which doesn't depend on V). Without parameter
    uncertainty it equals `KullbackLeibler`. Needs positive-definite prior
    information of both models (`prior_information=` per model).
    """

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Jeffreys divergence of the predictive distributions of one pair."""
        rows = _difference(info, allocation, a, b, jacobian=True)
        if not len(rows.d):
            return 0.0
        s_a = np.diag(rows.var_a / rows.r) + _prediction_covariance(info, rows.jac_a, a)
        s_b = np.diag(rows.var_b / rows.r) + _prediction_covariance(info, rows.jac_b, b)
        inv_a = _spd_inverse(s_a)
        inv_b = _spd_inverse(s_b)
        n = len(rows.d)
        means = (
            0.5 * float(np.sum(inv_b * s_a) + np.sum(inv_a * s_b))
            - n
            + 0.5 * float(rows.d @ (inv_a + inv_b) @ rows.d)
        )
        scatter = float(np.sum(np.maximum(rows.r - 1, 0.0) * _variance_term(rows)))
        return means + scatter

    def _uses_prior(self) -> bool:
        return True


@dataclass(kw_only=True)
class RobustMaxMin(DiscriminationCriterion):
    """Worst case over each model's likelihood confidence region (Stegmaier 2013).

    Per pair, the parameters (θ_a, θ_b) inside both models' likelihood
    confidence regions, NLL_m(θ_m) - NLL_m(θ̂_m) ≤ ½χ²_{p_m}(alpha) with p_m
    the model's estimated parameters, that bring the two models' predictions
    closest at the allocation's samples (minimum of Σ r d²/sigma_mean², sigma_mean at the
    nominal predictions; SLSQP from the fitted parameters, a local
    optimum). The pair value is `criterion` at those parameters, or at the
    fitted ones if that is smaller. The least-separating parameters are
    solved for every distinct allocation (cached), so scoring is expensive:
    use `next_experiment(models, None, candidates, criterion=RobustMaxMin(...),
    select_samples=False)` and small pools (`discriminate` chooses samples
    within each candidate, one solve per trial).

    Holds the data the rivals were fitted to (the same for all, with a
    likelihood loss: a noise for every condition). The robustification gap
    (`criterion` at the fitted parameters minus the robust score) is the
    `gap` column of `Design.table`.

    Parameters
    ----------
    data
        The data the rival models were fitted to
    alpha
        Confidence level of the likelihood regions
    criterion
        Pairwise separation evaluated at the worst case
    bounds, prior, penalty, transform
        As in the fits, by name for every rival (a prior or penalty applies to
        the rivals that have all its parameters): the regions are bounded by
        `bounds` (the least-separating parameters stay within them) and use
        the objective NLL + priors + penalties. `transform` sets the
        coordinates of the search (default: log for positive fitted values,
        else linear; `"log"` only applies to positive ones)

    """

    data: fit.Data
    alpha: float = 0.95
    criterion: DiscriminationCriterion = field(default_factory=BuzziFerraris)
    bounds: Bounds | None = None
    prior: Mapping[str, Prior] | None = None
    penalty: Penalty | Sequence[Penalty] | None = None
    transform: Transform | None = None

    def __post_init__(self) -> None:
        """Check the confidence level and that the data has a likelihood."""
        if not 0 < self.alpha < 1:
            msg = f"alpha has to be between 0 and 1, got {self.alpha}"
            raise ValueError(msg)
        if isinstance(self.criterion, RobustMaxMin):
            msg = "RobustMaxMin can't wrap another RobustMaxMin"
            raise TypeError(msg)
        if not is_likelihood(condition_losses(self.data, None)):
            msg = (
                "RobustMaxMin needs a likelihood: give every condition of the data "
                "a noise (fit.Condition(..., noise=fit.Noise(...)))"
            )
            raise ValueError(msg)
        self.requires = self.criterion.requires

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """Minimum separation over the confidence regions of `a` and `b`."""
        nominal = self.criterion.pair(info, allocation, a, b)
        key = ("robust-view", id(self), a, b, _signature(allocation))
        if (cached := info._cache.get(key)) is None or cached[0] is not self:  # noqa: SLF001
            worst_a, worst_b = _confidence_region_worst(self, info, allocation, a, b)
            cached = (self, info._view({a: worst_a, b: worst_b}))  # noqa: SLF001
            info._cache[key] = cached  # noqa: SLF001
        try:
            worst = self.criterion.pair(cached[1], allocation, a, b)
        except _SimulationFailedError:
            # The solver checked the predictions there, not the sensitivities
            warnings.warn(
                f"The sensitivities of {a!r} / {b!r} failed at their least-separating "
                "parameters; used the fitted ones",
                skip_file_prefixes=(_PACKAGE,),
            )
            return nominal
        return min(nominal, worst)

    def _uses_prior(self) -> bool:
        return self.criterion._uses_prior()  # noqa: SLF001

    def _check_design(self, info: CandidateInformation, allocation: Allocation) -> None:
        """The wrapped criterion's check, at the fitted parameters."""
        self.criterion._check_design(info, allocation)  # noqa: SLF001

    def _table_columns(
        self, info: CandidateInformation, allocation: Allocation
    ) -> dict[str, float]:
        """The weighted robust pair terms and the robustification gap."""
        terms = self._terms(info, allocation)
        nominal = self.criterion.score(info, allocation)
        return terms | {"gap": nominal - float(sum(terms.values()))}


def discriminate(
    models: Mapping[str, tuple[AnyModel, fit.Fit | fit.Posterior]] | Selection,
    candidates: Sequence[Candidate],
    *,
    criterion: DesignCriterion | None = None,
    model_weights: Mapping[str, float] | None = None,
    noise: NoiseLike | None = None,
    variance_term: bool = True,
    prior_information: Mapping[str, PriorInformation] | None = None,
    ridge: float = 0.0,
    scheduled: Sequence[Candidate] | Design | None = None,
    budget: float | None = None,
) -> Design:
    """Next experiment that best separates rival models (`batch(k=1)`, `BuzziFerraris` default).

    `Design.table` has one column per pair of models (`"a vs b"`, the
    weighted pair terms, which add up to the score), so it shows which pair
    a candidate separates. With `BuzziFerraris` it warns if the chosen
    experiment separates no pair beyond what the noise and the parameter
    uncertainty explain.

    Parameters
    ----------
    models
        Rival models with their fits (or posteriors, e.g. `SmcResult`s, for
        `ModelEig` / `PredictiveDivergence`), or a `select.Selection`
    candidates
        Candidate experiments; every rival needs their observables and
        settings
    criterion
        Discrimination criterion (default `BuzziFerraris`), or any model-axis
        criterion (`ModelEig`, `PredictiveDivergence`)
    model_weights
        Weight per model (default: the Akaike weights of a `Selection`, else
        equal)
    noise, variance_term
        As in `design.batch`
    prior_information
        Information per model about its parameters from the data it was
        fitted to (e.g. `identify.fisher_information(model, data, fit)`), used
        by `BuzziFerraris` / `BoxHill`. A model without one has unknown
        parameters (warns)
    ridge, scheduled, budget
        As in `design.batch`

    Examples
    --------
        >>> sel = select.compare({"mm": m_mm, "ma": m_ma}, data, p0)
        >>> fims = {k: identify.fisher_information(c.model, data, c.best_pars,
        ...                                        transform="log")
        ...         for k, c in sel.candidates.items()}
        >>> choice = design.discriminate(sel, candidates, noise=noise,
        ...                              prior_information=fims)
        >>> choice.best, choice.table

    """
    return batch(
        models,
        None,
        candidates,
        model_weights=model_weights,
        k=1,
        criterion=BuzziFerraris() if criterion is None else criterion,
        noise=noise,
        variance_term=variance_term,
        prior_information=prior_information,
        ridge=ridge,
        scheduled=scheduled,
        budget=budget,
        exchange=False,
    )


@dataclass(kw_only=True)
class _Rows:
    """The selected samples of an allocation for one pair of models (flat)."""

    d: Array
    var_a: Array
    var_b: Array
    r: Array
    jac_a: Array
    jac_b: Array

    @property
    def mean_variance(self) -> Array:
        return 0.5 * (self.var_a + self.var_b)


def _difference(
    info: CandidateInformation,
    allocation: Allocation,
    a: str,
    b: str,
    *,
    jacobian: bool = False,
) -> _Rows:
    """Differences y_a - y_b, noise variances, replicates (and unweighted Jacobians).

    Rows: every (candidate, time, observable) the allocation measures (with
    a positive number of replicates). Noise variances at each model's own
    prediction, the candidate's noise winning over the design's;
    detection limits are ignored.
    """
    parts: dict[str, list[Array]] = {
        k: [] for k in ("d", "var_a", "var_b", "r", "jac_a", "jac_b")
    }
    for cname, samples in allocation.samples.items():
        candidate = info._candidate(cname)  # noqa: SLF001
        r = _aligned(samples, candidate)
        keep = r > 0
        if not keep.any():
            continue
        noise = info.noise if candidate.noise is None else as_noise(candidate.noise)
        pred = {
            m: info._get((m, 0, cname), jacobian=jacobian)[0]  # noqa: SLF001
            for m in (a, b)
        }
        var = {
            m: np.square(noise.sigma(p).to_numpy(dtype=float).ravel())
            for m, p in pred.items()
        }
        parts["d"].append(
            (pred[a].to_numpy(dtype=float) - pred[b].to_numpy(dtype=float)).ravel()[
                keep
            ]
        )
        parts["var_a"].append(var[a][keep])
        parts["var_b"].append(var[b][keep])
        parts["r"].append(r[keep])
        if jacobian:
            parts["jac_a"].append(info._raw_jacobian(a, 0, cname)[keep])  # noqa: SLF001
            parts["jac_b"].append(info._raw_jacobian(b, 0, cname)[keep])  # noqa: SLF001
    widths = {
        "jac_a": len(info._wrt(a)),  # noqa: SLF001
        "jac_b": len(info._wrt(b)),  # noqa: SLF001
    }
    flat = {
        k: (
            np.concatenate(v)
            if v
            else (np.zeros((0, widths[k])) if k in widths else np.zeros(0))
        )
        for k, v in parts.items()
    }
    if not (flat["var_a"] > 0).all() or not (flat["var_b"] > 0).all():
        msg = "Discrimination criteria need a positive measurement noise"
        raise ValueError(msg)
    return _Rows(**flat)


def _jeffreys_terms(rows: _Rows) -> Array:
    """Jeffreys divergence of N(y_a, sigma_a²) and N(y_b, sigma_b²) per sample."""
    return _variance_term(rows) + 0.5 * rows.d**2 * (1 / rows.var_a + 1 / rows.var_b)


def _variance_term(rows: _Rows) -> Array:
    """½(sigma_a²/sigma_b² + sigma_b²/sigma_a²) - 1 per sample (0 for equal variances)."""
    ratio = rows.var_a / rows.var_b
    return 0.5 * (ratio + 1 / ratio) - 1


def _prior(info: CandidateInformation, model_name: str) -> Array:
    """Prior information of a rival about its own `wrt` names (zero without one)."""
    own = info._wrt(model_name)  # noqa: SLF001
    if (prior := info.model_prior.get(model_name)) is None:
        return np.zeros((len(own), len(own)))
    return prior.loc[own, own].to_numpy(dtype=float)


def _psd_sqrt(matrix: Array) -> Array:
    """R with RᵀR = matrix (symmetric positive semi-definite)."""
    ev, vecs = np.linalg.eigh(0.5 * (matrix + matrix.T))
    ev = np.where(ev > _RTOL * max(float(ev.max(initial=0.0)), 0.0), ev, 0.0)
    return (vecs * np.sqrt(ev)).T


def _bf_system(
    info: CandidateInformation, rows: _Rows, a: str, b: str
) -> tuple[Array, Array]:
    """Stacked least-squares system [L J_a, L J_b; √P̃] δ ≈ [L d; 0] of `BuzziFerraris`."""
    scale = np.sqrt(rows.r / (2 * rows.mean_variance))
    g = scale[:, None] * np.hstack([rows.jac_a, rows.jac_b])
    root = _block_diagonal(_psd_sqrt(_prior(info, a)), _psd_sqrt(_prior(info, b)))
    lhs = np.vstack([g, root])
    rhs = np.concatenate([scale * rows.d, np.zeros(g.shape[1])])
    return lhs, rhs


def _block_diagonal(first: Array, second: Array) -> Array:
    out = np.zeros((first.shape[0] + second.shape[0], first.shape[1] + second.shape[1]))
    out[: first.shape[0], : first.shape[1]] = first
    out[first.shape[0] :, first.shape[1] :] = second
    return out


def _free_directions(prior: Array) -> Array:
    """Orthonormal basis of the directions a prior gives no information about."""
    ev, vecs = np.linalg.eigh(0.5 * (prior + prior.T))
    return vecs[:, ev <= _RTOL * max(float(ev.max(initial=0.0)), 0.0)]


def _bf_dof(info: CandidateInformation, rows: _Rows, a: str, b: str) -> int:
    """Selected samples minus the prior-free parameter directions they determine."""
    jac = np.hstack([rows.jac_a, rows.jac_b])
    # Per model: the information scales of the rivals may differ widely
    free = _block_diagonal(
        _free_directions(_prior(info, a)), _free_directions(_prior(info, b))
    )
    scale = np.sqrt(rows.r / rows.mean_variance)[:, None]
    absorbed = (
        int(np.linalg.matrix_rank(scale * jac @ free)) if free.size and len(jac) else 0
    )
    return len(rows.d) - absorbed


def _prediction_covariance(
    info: CandidateInformation, jac: Array, model_name: str
) -> Array:
    """Parameter-induced prediction covariance J P⁻¹ Jᵀ of one model at the selected samples.

    P is the model's prior information; raises if it isn't positive definite.
    """
    chol = _cholesky(_prior(info, model_name))
    if chol is None:
        msg = (
            f"BoxHill needs positive-definite prior information of model "
            f"{model_name!r} (its parameter covariance): pass prior_information="
            "{model: identify.fisher_information(...)} or ridge="
        )
        raise ValueError(msg)
    half = np.linalg.solve(chol, jac.T)
    return half.T @ half


def _spd_inverse(matrix: Array) -> Array:
    chol = np.linalg.cholesky(0.5 * (matrix + matrix.T))
    inv = np.linalg.inv(chol)
    return inv.T @ inv


def _signature(allocation: Allocation) -> tuple[tuple[str, bytes, bytes, bytes], ...]:
    """Hashable identity of an allocation's samples (cost aside)."""
    return tuple(
        sorted(
            (
                name,
                s.to_numpy(dtype=float).tobytes(),
                s.index.to_numpy(dtype=float).tobytes(),
                "\0".join(map(str, s.columns)).encode(),
            )
            for name, s in allocation.samples.items()
        )
    )


@dataclass(kw_only=True)
class _Region:
    """One rival's parameters in log / linear coordinates and its likelihood region."""

    names: list[str]
    nominal: Array
    log: NDArray[np.bool_]
    nll: Callable[[dict[str, float]], float]
    nll0: float
    threshold: float
    bounds: list[tuple[float | None, float | None]] = field(default_factory=list)

    def values(self, x: Array) -> dict[str, float]:
        theta = np.where(self.log, np.exp(x), x)
        return dict(zip(self.names, theta.tolist(), strict=True))

    def start(self) -> Array:
        return np.where(
            self.log, np.log(np.where(self.log, self.nominal, 1.0)), self.nominal
        )


def _region(
    criterion: RobustMaxMin, info: CandidateInformation, model_name: str
) -> _Region:
    """Likelihood confidence region of a rival on the criterion's data (cached)."""
    key = ("robust-region", id(criterion), model_name)
    if (cached := info._cache.get(key)) is not None and cached[0] is criterion:  # noqa: SLF001
        return cached[1]
    parameters = info.parameters(model_name).iloc[0]
    start = {str(k): float(v) for k, v in parameters.items()}
    problem = setup_problem(
        info._models[model_name],  # noqa: SLF001
        criterion.data,
        start,
        loss_fn=None,
        minimizer=None,
        y0=None,
        protocol=None,
        runner=info._problems[model_name].runner,  # noqa: SLF001
        bounds=criterion.bounds,
        prior={k: v for k, v in (criterion.prior or {}).items() if k in start},
        penalty=_own_penalties(criterion.penalty, start),
        transform=criterion.transform,
        postprocess_fn=None,
        standard_scale=True,
    )
    parts, sources = problem._settings(deepcopy(problem.model), list(start), {})  # noqa: SLF001
    joint = _joint(parts, sources, start)
    penalties = problem.penalties

    def nll(values: dict[str, float]) -> float:
        loss = float(joint(values))
        return loss + problem._penalty(penalties, values) if penalties else loss  # noqa: SLF001

    nll0 = float(nll(start))
    if not math.isfinite(nll0):
        msg = f"The likelihood of model {model_name!r} at its fit isn't finite"
        raise ValueError(msg)
    nominal = np.array(list(start.values()), dtype=float)
    log = _log_coordinates(list(start), nominal, criterion.transform)
    region = _Region(
        names=list(start),
        nominal=nominal,
        log=log,
        nll=nll,
        nll0=nll0,
        threshold=float(stats.chi2.ppf(criterion.alpha, df=len(start)) / 2),
        bounds=[
            _coordinate_bounds((criterion.bounds or {}).get(k), log=bool(lg))
            for k, lg in zip(start, log, strict=True)
        ],
    )
    info._cache[key] = (criterion, region)  # noqa: SLF001
    return region


def _own_penalties(
    penalty: Penalty | Sequence[Penalty] | None, names: Mapping[str, float]
) -> list[Penalty]:
    """The penalties on parameters of one rival only."""
    given = (
        []
        if penalty is None
        else [penalty]
        if isinstance(penalty, Penalty)
        else list(penalty)
    )
    return [p for p in given if set(p.names) <= set(names)]


def _log_coordinates(
    names: list[str], nominal: Array, transform: Transform | None
) -> NDArray[np.bool_]:
    """Which coordinates of a region are log: positive values, unless `transform` says linear."""
    if transform is None:
        return nominal > 0
    wanted = [
        (transform if isinstance(transform, str) else transform.get(k, "linear"))
        == "log"
        for k in names
    ]
    return np.array(wanted, dtype=bool) & (nominal > 0)


def _coordinate_bounds(
    bounds: tuple[float | None, float | None] | None, *, log: bool
) -> tuple[float | None, float | None]:
    """Fit bounds of one parameter in its region coordinate (log or linear)."""
    lower, upper = bounds if bounds is not None else (None, None)
    if not log:
        return lower, upper
    return (
        None if lower is None or lower <= 0 else math.log(lower),
        None if upper is None or upper <= 0 else math.log(upper),
    )


def _confidence_region_worst(
    criterion: RobustMaxMin,
    info: CandidateInformation,
    allocation: Allocation,
    a: str,
    b: str,
) -> tuple[pd.Series, pd.Series]:
    """Parameters of `a` and `b` within their confidence regions that separate them least.

    Minimises Σ r (y_a(θ_a) - y_b(θ_b))² / sigma_mean² over the allocation's samples
    (sigma_mean at the nominal predictions) subject to both likelihood regions, by
    SLSQP from the fitted parameters with central finite differences. The
    best feasible point found (the fitted parameters at worst) is returned.
    """
    regions = {m: _region(criterion, info, m) for m in (a, b)}
    rows = _difference(info, allocation, a, b)
    weights = rows.r / rows.mean_variance
    split = len(regions[a].names)

    def predictions(model_name: str, x: Array) -> Array:
        theta = pd.Series(regions[model_name].values(x))
        model = _with_sample(info._models[model_name], theta)  # noqa: SLF001
        out = []
        for cname, samples in allocation.samples.items():
            candidate = info._candidate(cname)  # noqa: SLF001
            keep = _aligned(samples, candidate) > 0
            if not keep.any():
                continue
            values = _evaluation_values(
                model,
                theta,
                info._wrt(model_name),  # noqa: SLF001
                extra=_local_names(candidate),
            )
            pred = _predict(
                info._problems[model_name],  # noqa: SLF001
                model,
                pd.Series(values),
                candidate,
            )
            out.append(pred.to_numpy(dtype=float).ravel()[keep])
        return np.concatenate(out) if out else np.zeros(0)

    memo: dict[bytes, tuple[float, Array]] = {}

    def evaluate(x: Array) -> tuple[float, Array]:
        """Distance and constraint slacks (thresholds minus NLL rises) at x."""
        if (hit := memo.get(x.tobytes())) is not None:
            return hit
        xa, xb = x[:split], x[split:]
        try:
            d = predictions(a, xa) - predictions(b, xb)
            slack = np.array(
                [
                    r.threshold - (float(r.nll(r.values(xm))) - r.nll0)
                    for r, xm in ((regions[a], xa), (regions[b], xb))
                ]
            )
            distance = float(np.sum(weights * d**2))
        except (_SimulationFailedError, ArithmeticError):
            distance, slack = math.nan, np.full(2, -math.inf)
        if not (math.isfinite(distance) and np.isfinite(slack).all()):
            distance, slack = math.nan, np.full(2, -math.inf)
        memo[x.tobytes()] = (distance, slack)
        return distance, slack

    def gradient(fn: Callable[[Array], Array], x: Array) -> Array:
        cols = []
        for i in range(len(x)):
            h = _FD_STEP * max(1.0, abs(float(x[i])))
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            cols.append((fn(up) - fn(down)) / (2 * h))
        return np.stack(cols, axis=-1)

    def objective(x: Array) -> float:
        value = evaluate(x)[0]
        return value if math.isfinite(value) else 1e300

    def slack(x: Array) -> Array:
        s = evaluate(x)[1]
        return np.where(np.isfinite(s), s, -1e300)

    x0 = np.concatenate([regions[a].start(), regions[b].start()])
    box = [*regions[a].bounds, *regions[b].bounds]
    scale = max(objective(x0), 1e-300)
    with contextlib.suppress(ValueError, ArithmeticError, np.linalg.LinAlgError):
        optimize.minimize(
            lambda x: objective(x) / scale,
            x0,
            jac=lambda x: gradient(lambda y: np.array(objective(y) / scale), x),
            method="SLSQP",
            bounds=box
            if any(lo is not None or hi is not None for lo, hi in box)
            else None,
            constraints=[
                {"type": "ineq", "fun": slack, "jac": lambda x: gradient(slack, x)}
            ],
            options={"maxiter": _MAX_ITER, "ftol": 1e-10},
        )
    best, best_x = math.inf, x0
    for key, (distance, s) in memo.items():
        if math.isfinite(distance) and (s >= 0).all() and distance < best:
            best, best_x = distance, np.frombuffer(key, dtype=float)
    return (
        pd.Series(regions[a].values(best_x[:split])),
        pd.Series(regions[b].values(best_x[split:])),
    )
