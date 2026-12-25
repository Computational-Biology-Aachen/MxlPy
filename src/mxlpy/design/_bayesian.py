# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Bayesian OED: nested-MC EIG, model-index EIG and predictive divergence (#266).

Every criterion here works on weighted parameter samples (e.g. an
`SmcResult`) and their cached predictions: the likelihood of a simulated
outcome is analytic (Gaussian, with the design's noise), so no estimator
simulates more than once per sample and candidate.

Shared conventions:

- Outcomes: the mean of n replicates of a cell, ŷ + sigma(ŷ)/√n · z, with the
  candidate's noise (`info.noise` otherwise); fractional n (relaxed designs)
  allowed, n = 0 leaves the cell out. Outside a detection limit the outcome
  is censored at the limit and its likelihood is the normal tail mass
  (Tobit), as in the fit. The score is smooth in a fractional n only
  without limits.
- Common random numbers: outer sample indices from
  `default_rng([seed, 0(, model)])`, the noise of a cell from
  `default_rng([seed, 1(, model), cell hash]).standard_normal(n_outer)`, so
  a cell has the same realisations in every allocation and differences
  between candidates are paired. The model part keys the strata of the
  model-axis criteria.
- Outer draws are drawn multinomially from the weighted cloud and averaged
  unweighted.
- Leave-one-out: the density of an outer outcome under its own model leaves
  out every sample whose parameter row equals the one it was simulated
  from (SMC resampling makes exact duplicates). A model whose samples are
  one distinct row (a point estimate) keeps it: its predictive is exact.

References
----------
- Expected information gain: Lindley (1956). On a measure of the information provided by
  an experiment. Ann. Math. Stat. 27(4). https://doi.org/10.1214/aoms/1177728069
- Nested Monte Carlo estimator: Ryan (2003). Estimating expected information gains for
  experimental designs with application to the random fatigue-limit model. J. Comput.
  Graph. Stat. 12(3). https://doi.org/10.1198/1061860032012
- Mutual information with the model index: Cavagnaro, Myung, Pitt & Kujala (2010).
  Adaptive design optimization: a mutual information-based approach to model
  discrimination in cognitive science. Neural Comput. 22(4).
  https://doi.org/10.1162/neco.2009.02-09-959
- Jensen-Shannon divergence: Lin (1991). Divergence measures based on the Shannon
  entropy. IEEE Trans. Inf. Theory 37(1). https://doi.org/10.1109/18.61115
"""

from __future__ import annotations

import hashlib
import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from scipy.special import log_ndtr
from scipy.special import logsumexp as _scipy_logsumexp

from mxlpy.design._discrimination import DiscriminationCriterion, _signature
from mxlpy.design._information import _aligned, _cell_hashes
from mxlpy.design._select import _PACKAGE
from mxlpy.fit._problem import Prediction
from mxlpy.fit.losses import _broadcast, as_noise

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    from numpy.typing import NDArray

    from mxlpy.design._criteria import Requirement
    from mxlpy.design._gradient_eig import Pce
    from mxlpy.design._information import Allocation, CandidateInformation
    from mxlpy.fit.losses import Noise
    from mxlpy.types import Array

__all__ = ["Eig", "ModelEig", "PredictiveDivergence"]

_LOG_2PI = math.log(2 * math.pi)
# Remaining inner weight (relative) below which the leave-one-out density is undefined
_DEGENERATE = 1e-12
# Relative ridge of the target covariances (times their prior variances)
_TARGET_RIDGE = 1e-9
# Reweighted ESS per target dimension (+1) below which the Gaussian-in-z EIG warns
_TARGET_ESS = 5

type _Index = NDArray[np.intp]
"""Sample indices."""

type _Groups = list[tuple[float, Array]]
"""Strata of an estimate: (weight p_g, per-outer-draw terms t_g); value Σ p_g mean(t_g)."""


@dataclass(kw_only=True)
class Eig:
    """Expected information gain about the parameters (or target predictions), nested Monte Carlo.

    The parameter samples of the design (`parameters=`, e.g. an
    `SmcResult`, weighted) are the prior. For outer draws θ_n (drawn
    multinomially from the weighted samples) and simulated outcomes y_n
    (with the design's noise, see the module notes on replicates and
    detection limits), the estimate in nats is

        mean_n [log p(y_n | θ_n) - log Σ_j w̃_j p(y_n | θ_j)]

    with the inner sum over the inner samples, leaving out every sample
    whose parameter row equals θ_n (leave-one-out; weights w̃ renormalised
    over the rest). `score_se` gives the Monte Carlo standard error
    std(terms)/√n_outer (of the outer draws only: with n_inner below the
    number of samples, the fixed inner subset adds an error it doesn't
    include); `Design.table` shows it (`se`), whether a candidate
    is tied with the best one (`tied`) and whether the estimate is
    saturated (`saturated`).

    Nested MC with leave-one-out is biased upwards, O(1/n_inner); negative
    estimates are kept (no clipping). It can't resolve information gains
    beyond about log(ESS) of the inner samples (copies of a row counted
    once): such estimates are flagged `saturated` (and warned about once
    per table), increase the number of parameter samples (the SMC N) to
    rank those designs.

    With `target`, the gain is about the target predictions z instead:
    per outer draw the samples are reweighted by the likelihood of y_n and

        ½ [log det Cov_prior(z) - mean_n log det Cov_n(z)]

    a Gaussian approximation of the target posterior (exact for linear
    models with Gaussian noise and samples), not a consistent EIG for a
    multimodal z. Both covariances get a ridge of 1e-9 times the prior
    variances; it warns if the reweighted samples get few (their median
    effective sample size below 5 per target dimension + 1).

    Parameters
    ----------
    n_outer, n_inner
        Outer (outcome) draws and inner samples (marginal likelihood). With
        `reuse` and n_inner ≥ the number of samples, every sample is an
        inner one; fewer: a fixed random subset
    reuse
        True: inner samples are taken from the whole cloud, outer draws may
        coincide with them (left out, see above). False: a fixed subset of
        n_inner samples is the inner set and outer draws are resampled from
        the remaining samples (needs n_inner < the number of samples)
    target
        Goal-oriented EIG about target predictions instead of parameters
    seed
        Seed of the common random numbers, drawn once if None

    """

    n_outer: int = 500
    n_inner: int = 500
    reuse: bool = True
    target: Prediction | Sequence[Prediction] | None = None
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=True, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the sample sizes and fix the seed."""
        _check_sizes(self.n_outer, n_inner=self.n_inner)
        if self.target is not None and not _targets(self.target):
            msg = "Eig needs at least one target (or target=None)"
            raise ValueError(msg)
        if self.seed is None:
            self.seed = _random_seed()

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """EIG estimate in nats."""
        return self.score_se(info, allocation)[0]

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """EIG estimate and its Monte Carlo standard error."""
        return _value_se(self._outer_terms(info, allocation))

    def _outer_terms(
        self, info: CandidateInformation, allocation: Allocation
    ) -> _Groups:
        """Per-outer-draw terms (one stratum) of the estimate."""
        return _nmc_eig(self, info, allocation)[0]

    def _saturated(self, info: CandidateInformation, allocation: Allocation) -> bool:
        """Whether the estimate reaches log(ESS) of the inner samples."""
        groups, log_ess = _nmc_eig(self, info, allocation)
        value, _ = _value_se(groups)
        return self.target is None and log_ess is not None and value >= log_ess


@dataclass(kw_only=True)
class ModelEig(DiscriminationCriterion):
    """Mutual information I(y; m) between the next outcome and the model index, in nats.

    Each model's predictive distribution is the Gaussian mixture of its
    weighted parameter samples (one sample, e.g. a fit: a single Gaussian);
    the model probabilities p(m) are `info.model_weights`
    (`batch(model_weights=...)`). Models with weight 0 are left out. Pass
    `select.posterior_probabilities` of comparably updated SMC results for
    a Bayesian design: the default Akaike weights of a `Selection` are not
    Bayesian model probabilities.

    Stratified Monte Carlo: n_outer outcome draws per model,

        Σ_m p(m) mean_n [log p_m(y_n) - log Σ_k p(k) p_k(y_n)]

    with the leave-one-out density of the own model (module notes) and
    common random numbers per model. At most H(m) ≤ log(number of models).

    Parameters
    ----------
    n_outer
        Outcome draws per model
    seed
        Seed of the common random numbers, drawn once if None

    """

    n_outer: int = 500
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=True, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the sample size and fix the seed."""
        _check_sizes(self.n_outer)
        if self.seed is None:
            self.seed = _random_seed()

    def score(self, info: CandidateInformation, allocation: Allocation) -> float:
        """Mutual information estimate in nats."""
        return self.score_se(info, allocation)[0]

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Estimate and Monte Carlo standard error."""
        return _value_se(self._outer_terms(info, allocation))

    def _outer_terms(
        self, info: CandidateInformation, allocation: Allocation
    ) -> _Groups:
        """Per-outer-draw terms, one stratum per model weighted by p(m)."""
        return _model_mutual_information(self, info, allocation)


@dataclass(kw_only=True)
class PredictiveDivergence(DiscriminationCriterion):
    """Jensen-Shannon divergence of the rival models' predictive distributions.

    `pair(a, b)` is the JS divergence, in nats (≤ log 2), of the Gaussian
    mixture predictives of `a` and `b` with weights π = (w_a, w_b)/(w_a + w_b)
    of the model weights:

        π_a KL(p_a ‖ π_a p_a + π_b p_b) + π_b KL(p_b ‖ π_a p_a + π_b p_b)

    by Monte Carlo with the outcome draws and densities of `ModelEig` (same
    seed: same draws), so for two models it equals `ModelEig`. The score is
    Σ_{a<b} w_a w_b pair(a, b), with `Design.table` columns per pair; for
    more than two models it is not the mutual information I(y; m).

    Parameters
    ----------
    metric
        Divergence (only `"js"`)
    n_outer
        Outcome draws per model
    seed
        Seed of the common random numbers, drawn once if None

    """

    metric: Literal["js"] = "js"
    n_outer: int = 500
    seed: int | None = None
    requires: frozenset[Requirement] = field(
        default=frozenset({"predictions"}), init=False, repr=False
    )
    uses_samples: bool = field(default=True, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the inputs and fix the seed."""
        if self.metric != "js":
            msg = f"metric has to be 'js', not {self.metric!r}"
            raise ValueError(msg)
        _check_sizes(self.n_outer)
        if self.seed is None:
            self.seed = _random_seed()

    def pair(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> float:
        """JS divergence (nats) of the predictives of `a` and `b`, weighted by π (needs positive weights)."""
        return _value_se(self._pair_terms(info, allocation, a, b))[0]

    def score_se(
        self, info: CandidateInformation, allocation: Allocation
    ) -> tuple[float, float]:
        """Weighted divergence and its Monte Carlo standard error (pairs jointly)."""
        return _value_se(self._outer_terms(info, allocation))

    def _pair_terms(
        self, info: CandidateInformation, allocation: Allocation, a: str, b: str
    ) -> _Groups:
        w = info.model_weights
        if not (float(w.loc[a]) > 0 and float(w.loc[b]) > 0):
            msg = (
                f"PredictiveDivergence.pair weighs the predictives by the model "
                f"weights: {a!r} and {b!r} need positive weights"
            )
            raise ValueError(msg)
        # The densities of a stratum don't depend on the other models
        logs = _mixture_logs(self, info, allocation, [a, b])
        pi_a = float(w.loc[a]) / (float(w.loc[a]) + float(w.loc[b]))
        return [
            (pi_a, _js_terms(logs, a, b, pi_a)),
            (1 - pi_a, _js_terms(logs, b, a, 1 - pi_a)),
        ]

    def _outer_terms(
        self, info: CandidateInformation, allocation: Allocation
    ) -> _Groups:
        """Per-outer-draw terms of the score, one stratum per model.

        The draws of model m carry the terms of every pair with m, so the
        correlation of pairs sharing a model enters the standard error.
        """
        active = _active_models(self, info)
        logs = _mixture_logs(self, info, allocation, active)
        w = info.model_weights
        out: _Groups = []
        for m in active:
            t = np.zeros(self.n_outer)
            for b in active:
                if b == m:
                    continue
                wm, wb = float(w.loc[m]), float(w.loc[b])
                pi = wm / (wm + wb)
                t += wm * wb * pi * _js_terms(logs, m, b, pi)
            out.append((1.0, t))
        return out


###############################################################################
# Estimators
###############################################################################


def _nmc_eig(
    criterion: Eig, info: CandidateInformation, allocation: Allocation
) -> tuple[_Groups, float | None]:
    """Nested MC EIG terms and log(ESS) of the inner samples (None: nothing allocated).

    Cached per criterion and allocation in `info`.
    """
    name = info._model_name(None)  # noqa: SLF001
    key = ("bayes-eig", id(criterion), _signature(allocation))
    if (cached := info._cache.get(key)) is not None and cached[0] is criterion:  # noqa: SLF001
        return cached[1]
    cells = _cells(info, name, allocation)
    if cells is None:
        out: tuple[_Groups, float | None] = ([(1.0, np.zeros(criterion.n_outer))], None)
    else:
        out = _nmc_terms(criterion, info, name, cells)
    info._cache[key] = (criterion, out)  # noqa: SLF001
    return out


def _nmc_terms(
    criterion: Eig, info: CandidateInformation, name: str, cells: _Cells
) -> tuple[_Groups, float]:
    seed = cast("int", criterion.seed)  # fixed in __post_init__
    w = info.sample_weights[name].to_numpy(dtype=float)
    n_samples = len(w)
    inner, outer = _eig_draws(criterion, w, seed)
    rows = _row_ids(info, name)
    y = _outcomes(info, criterion, cells, outer, (seed,))
    ll = _log_likelihood(y, cells, inner)
    lw = _log_weights(w[inner])
    own = rows[outer][:, None] == rows[inner][None, :]
    if np.unique(rows).size == 1 or n_samples == 1:
        msg = (
            "Eig needs a cloud of parameter samples (e.g. an SmcResult), "
            "got a single parameter vector"
        )
        raise ValueError(msg)
    log_marginal = _excluded_logsumexp(ll, lw, own)
    # Leave-one-out drops every copy of a row: the cloud resolves distinct rows
    w_rows = np.bincount(rows[inner], weights=np.exp(lw))
    log_ess = float(2 * np.log(w_rows.sum()) - np.log(np.sum(w_rows**2)))
    if criterion.target is None:
        own_ll = _log_likelihood_own(y, cells, outer)
        return [(1.0, own_ll - log_marginal)], log_ess
    targets = _targets(criterion.target)
    z = info.target_predictions(targets, model_name=name).to_numpy()[inner]
    return [(1.0, _target_terms(z, ll, lw, own))], log_ess


def _eig_draws(criterion: Eig, w: Array, seed: int) -> tuple[_Index, _Index]:
    """Inner sample indices and outer draws (sample indices) of `Eig`."""
    n = len(w)
    if criterion.reuse:
        if criterion.n_inner >= n:
            inner = np.arange(n)
        else:
            rng = np.random.default_rng([seed, 2])
            inner = np.sort(rng.choice(n, size=criterion.n_inner, replace=False))
        outer = _multinomial(np.random.default_rng([seed, 0]), w, criterion.n_outer)
        return inner, outer
    if criterion.n_inner >= n:
        msg = (
            f"reuse=False splits the {n} parameter samples into inner and outer ones: "
            f"n_inner ({criterion.n_inner}) has to be smaller"
        )
        raise ValueError(msg)
    rng = np.random.default_rng([seed, 2])
    inner = np.sort(rng.choice(n, size=criterion.n_inner, replace=False))
    rest = np.setdiff1d(np.arange(n), inner)
    if not w[rest].sum() > 0:
        msg = "reuse=False: the outer samples (not in the inner subset) have no weight"
        raise ValueError(msg)
    picks = _multinomial(np.random.default_rng([seed, 0]), w[rest], criterion.n_outer)
    return inner, rest[picks]


def _target_terms(z: Array, ll: Array, lw: Array, own: Array) -> Array:
    """½[log det Cov_prior(z) - log det Cov_n(z)] per outer draw (Gaussian in z)."""
    w = np.exp(lw - _logsumexp(lw))
    mean = w @ z
    d = z - mean
    prior = (w[:, None] * d).T @ d
    var = np.diag(prior).copy()
    if not (var > 0).all():
        msg = "A target doesn't vary over the parameter samples: Eig(target=...) is 0"
        raise ValueError(msg)
    ridge = np.diag(_TARGET_RIDGE * var)
    _, logdet_prior = np.linalg.slogdet(prior + ridge)
    logp = np.where(own, -np.inf, lw[None, :] + ll)
    top = _logsumexp(logp, axis=1, keepdims=True)
    v = np.exp(logp - top)
    v /= v.sum(axis=1, keepdims=True)
    post_mean = v @ z
    dev = z[None, :, :] - post_mean[:, None, :]
    cov = np.einsum("nj,njt,nju->ntu", v, dev, dev) + ridge[None]
    _, logdet = np.linalg.slogdet(cov)
    ess = 1 / np.sum(v**2, axis=1)
    threshold = _TARGET_ESS * (z.shape[1] + 1)
    if np.median(ess) < threshold:
        warnings.warn(
            f"Eig(target=...): the reweighted parameter samples are few (median "
            f"effective sample size {np.median(ess):.3g} < {threshold}); the Gaussian "
            "approximation of the target posterior is unreliable, increase the number "
            "of parameter samples",
            stacklevel=2,
            skip_file_prefixes=(_PACKAGE,),
        )
    return 0.5 * (logdet_prior - logdet)


def _model_mutual_information(
    criterion: ModelEig, info: CandidateInformation, allocation: Allocation
) -> _Groups:
    """I(y; m) terms: per model, log p_m(y) - log Σ_k p(k) p_k(y), weighted by p(m)."""
    active = _active_models(criterion, info)
    logs = _mixture_logs(criterion, info, allocation, active)
    w = info.model_weights
    p = np.array([float(w.loc[m]) for m in active])
    p /= p.sum()
    lp = np.log(p)
    out: _Groups = []
    for i, m in enumerate(active):
        lm = logs[m]
        out.append((float(p[i]), lm[:, i] - _logsumexp(lm + lp[None, :], axis=1)))
    return out


def _js_terms(logs: dict[str, Array], a: str, b: str, pi_a: float) -> Array:
    """Log p_a(y) - log(π_a p_a(y) + π_b p_b(y)) over the outcome draws of `a`."""
    names = list(logs)
    la = logs[a][:, names.index(a)]
    lb = logs[a][:, names.index(b)]
    mix = np.logaddexp(math.log(pi_a) + la, math.log1p(-pi_a) + lb)
    return la - mix


def _mixture_logs(
    criterion: ModelEig | PredictiveDivergence,
    info: CandidateInformation,
    allocation: Allocation,
    active: list[str],
) -> dict[str, Array]:
    """Per active model m: log predictive densities (n_outer x active) of m's outcome draws.

    Column k is log p_k(y_n) for the draws y_n of model m, with the
    leave-one-out density for k = m. Zeros if nothing is allocated (equal
    densities). Cached per criterion and allocation in `info`.
    """
    key = ("bayes-mixture", id(criterion), _signature(allocation), tuple(active))
    if (cached := info._cache.get(key)) is not None and cached[0] is criterion:  # noqa: SLF001
        return cached[1]
    seed = cast("int", criterion.seed)  # fixed in __post_init__
    n = criterion.n_outer
    cells = {m: _cells(info, m, allocation) for m in active}
    out: dict[str, Array] = {}
    for m in active:
        cm = cells[m]
        if cm is None:
            out[m] = np.zeros((n, len(active)))
            continue
        w = info.sample_weights[m].to_numpy(dtype=float)
        mh = _name_hash(m)
        outer = _multinomial(np.random.default_rng([seed, 0, mh]), w, n)
        y = _outcomes(info, criterion, cm, outer, (seed, mh))
        logs = np.empty((n, len(active)))
        for j, k in enumerate(active):
            ck = cast("_Cells", cells[k])
            wk = info.sample_weights[k].to_numpy(dtype=float)
            inner = np.arange(len(wk))
            ll = _log_likelihood(y, ck, inner)
            lw = _log_weights(wk)
            rows = _row_ids(info, k)
            if k == m and np.unique(rows).size > 1:
                own = rows[outer][:, None] == rows[None, :]
                logs[:, j] = _excluded_logsumexp(ll, lw, own, model=m)
            else:
                logs[:, j] = _logsumexp(ll + lw[None, :], axis=1)
        out[m] = logs
    info._cache[key] = (criterion, out)  # noqa: SLF001
    return out


###############################################################################
# Cells, outcomes and likelihoods
###############################################################################


@dataclass(frozen=True)
class _Cells:
    """Allocated cells of one model: predictions and noise per sample.

    `mean` / `sd`: (samples x cells) predictions and standard deviations of
    the mean of the cell's replicates; `lower` / `upper`: detection limits
    per cell; `hashes`: `_cell_hashes` of the cells.
    """

    mean: Array
    sd: Array
    lower: Array
    upper: Array
    hashes: list[int]


def _cells(
    info: CandidateInformation, name: str, allocation: Allocation
) -> _Cells | None:
    """The allocated cells (replicates > 0) of a model, None if there are none."""
    means, sds, lowers, uppers, hashes = [], [], [], [], []
    for cname, samples in allocation.samples.items():
        candidate = info._candidate(cname)  # noqa: SLF001
        r = _aligned(samples, candidate)
        used = np.flatnonzero(r > 0)
        if not used.size:
            continue
        pred, sd, lower, upper, cell_hashes = _candidate_arrays(info, name, cname)
        root = np.sqrt(r[used])
        means.append(pred[:, used])
        sds.append(sd[:, used] / root)
        lowers.append(lower[used])
        uppers.append(upper[used])
        hashes.extend(cell_hashes[i] for i in used)
    if not means:
        return None
    return _Cells(
        mean=np.hstack(means),
        sd=np.hstack(sds),
        lower=np.concatenate(lowers),
        upper=np.concatenate(uppers),
        hashes=hashes,
    )


def _candidate_arrays(
    info: CandidateInformation, name: str, cname: str
) -> tuple[Array, Array, Array, Array, list[int]]:
    """Predictions and sigma (samples x cells), limits and cell hashes of a candidate.

    Cells in the order of the allocation grid (time-major). Cached in `info`.
    """
    key = ("bayes-cells", name, cname)
    if (cached := info._cache.get(key)) is not None:  # noqa: SLF001
        return cached
    candidate = info._candidate(cname)  # noqa: SLF001
    noise = info.noise if candidate.noise is None else as_noise(candidate.noise)
    frames = [
        info._get((name, i, cname), jacobian=False)[0]  # noqa: SLF001
        for i in range(info._n_samples(name))  # noqa: SLF001
    ]
    pred = np.vstack([f.to_numpy(dtype=float).ravel() for f in frames])
    sd = np.vstack([noise.sigma(f).to_numpy(dtype=float).ravel() for f in frames])
    if not (np.isfinite(sd).all() and (sd > 0).all()):
        msg = (
            f"The noise of candidate {cname!r} has a zero (or non-finite) sigma at "
            "some parameter sample: the Bayesian criteria need positive sigma "
            "(add an absolute noise part)"
        )
        raise ValueError(msg)
    frame = frames[0]
    lower, upper = _cell_limits(noise, frame)
    hashes = _cell_hashes(info._candidate(cname), frame.index, frame.columns)  # noqa: SLF001
    out = (pred, sd, lower, upper, hashes)
    info._cache[key] = out  # noqa: SLF001
    return out


def _outcomes(
    info: CandidateInformation,
    criterion: Eig | ModelEig | PredictiveDivergence | Pce,
    cells: _Cells,
    outer: _Index,
    stream: tuple[int, ...],
) -> Array:
    """Simulated outcomes (n_outer x cells) of the outer draws, censored at the limits."""
    z = np.column_stack([_noise(info, criterion, stream, h) for h in cells.hashes])
    y = cells.mean[outer] + cells.sd[outer] * z
    return np.clip(y, cells.lower, cells.upper)


def _noise(
    info: CandidateInformation,
    criterion: Eig | ModelEig | PredictiveDivergence | Pce,
    stream: tuple[int, ...],
    cell: int,
) -> Array:
    """Standard normal noise of one cell over all outer draws (cached in `info`)."""
    key = ("bayes-noise", id(criterion), stream, cell)
    if (cached := info._cache.get(key)) is not None and cached[0] is criterion:  # noqa: SLF001
        return cached[1]
    seed, *model = stream
    z = np.random.default_rng([seed, 1, *model, cell]).standard_normal(
        criterion.n_outer
    )
    info._cache[key] = (criterion, z)  # noqa: SLF001
    return z


def _log_likelihood(y: Array, cells: _Cells, inner: _Index) -> Array:
    """Log p(y_n | θ_j) (n_outer x inner) summed over the cells (Tobit at the limits)."""
    out = np.zeros((y.shape[0], inner.size))
    for c in range(y.shape[1]):
        mu = cells.mean[inner, c][None, :]
        sd = cells.sd[inner, c][None, :]
        out += _cell_log_density(
            y[:, c][:, None], mu, sd, cells.lower[c], cells.upper[c]
        )
    return out


def _log_likelihood_own(y: Array, cells: _Cells, outer: _Index) -> Array:
    """Log p(y_n | θ_n) of every outer draw under its own sample."""
    out = np.zeros(y.shape[0])
    for c in range(y.shape[1]):
        out += _cell_log_density(
            y[:, c],
            cells.mean[outer, c],
            cells.sd[outer, c],
            cells.lower[c],
            cells.upper[c],
        )
    return out


def _cell_log_density(
    y: Array, mu: Array, sd: Array, lower: float | Array, upper: float | Array
) -> Array:
    """Gaussian log density; at or beyond a limit the log tail mass (censored).

    The limits are scalars or broadcast against `y` (per cell).
    """
    r = (y - mu) / sd
    dense = -0.5 * r * r - np.log(sd) - 0.5 * _LOG_2PI
    for limit, sign in ((np.asarray(lower), -1.0), (np.asarray(upper), 1.0)):
        finite = np.isfinite(limit)
        if not finite.any():
            continue
        at = np.where(finite, limit, 0.0)
        hit = finite & ((y <= at) if sign < 0 else (y >= at))
        dense = np.where(hit, log_ndtr(sign * (mu - at) / sd), dense)
    return dense


def _cell_limits(noise: Noise, frame: pd.DataFrame) -> tuple[Array, Array]:
    """Flat (time-major) lower / upper detection limits of the cells of `frame`."""
    lower = _broadcast(cast("float", noise.lower_limit), frame, -np.inf).ravel()
    upper = _broadcast(cast("float", noise.upper_limit), frame, np.inf).ravel()
    return lower, upper


def _excluded_logsumexp(
    ll: Array, lw: Array, own: Array, *, model: str | None = None
) -> Array:
    """Log Σ_{j not own} w̃_j p(y_n | θ_j), weights renormalised over the rest.

    Raises if the samples left have (almost) no weight: the cloud is
    degenerate (one distinct sample holds the weight).
    """
    masked_w = np.where(own, -np.inf, lw[None, :])
    rest = _logsumexp(masked_w, axis=1)
    if not (
        np.isfinite(rest).all()
        and (rest - _logsumexp(lw) > math.log(_DEGENERATE)).all()
    ):
        of = "" if model is None else f" of model {model!r}"
        msg = (
            f"The parameter samples{of} are degenerate: leaving out the sample an "
            "outcome was simulated from (and its duplicates) leaves no weight. "
            "Use more distinct parameter samples (e.g. a larger SMC N)"
        )
        raise ValueError(msg)
    return _logsumexp(masked_w + ll, axis=1) - rest


###############################################################################
# Helpers
###############################################################################


def _logsumexp(a: Array, axis: int | None = None, *, keepdims: bool = False) -> Array:
    """`scipy.special.logsumexp` (typed)."""
    return cast("Array", _scipy_logsumexp(a, axis=axis, keepdims=keepdims))


def _value_se(groups: _Groups) -> tuple[float, float]:
    """Σ p_g mean(t_g) and its standard error sqrt(Σ p_g² var(t_g)/n_g)."""
    value = float(sum(p * float(np.mean(t)) for p, t in groups))
    var = sum(p * p * float(np.var(t, ddof=1)) / t.size for p, t in groups)
    return value, math.sqrt(var)


def _active_models(
    criterion: ModelEig | PredictiveDivergence, info: CandidateInformation
) -> list[str]:
    """Models with positive weight; raises for fewer than two."""
    w = info.model_weights
    active = [m for m in info.models if float(w.loc[m]) > 0]
    if len(active) < 2:  # noqa: PLR2004
        name = type(criterion).__name__
        msg = (
            f"{name} needs at least two rival models with positive weight, got {active}"
        )
        raise ValueError(msg)
    return active


def _row_ids(info: CandidateInformation, name: str) -> _Index:
    """Id per parameter sample, equal for identical parameter rows (cached)."""
    key = ("bayes-rows", name)
    if (cached := info._cache.get(key)) is None:  # noqa: SLF001
        values = info.parameters(name).to_numpy(dtype=float)
        cached = np.asarray(
            np.unique(values, axis=0, return_inverse=True)[1], dtype=np.intp
        ).ravel()
        info._cache[key] = cached  # noqa: SLF001
    return cached


def _multinomial(rng: np.random.Generator, w: Array, size: int) -> _Index:
    """`size` iid indices drawn with probabilities ∝ w."""
    return np.asarray(rng.choice(len(w), size=size, p=w / w.sum()), dtype=np.intp)


def _log_weights(w: Array) -> Array:
    with np.errstate(divide="ignore"):
        return np.log(w / w.sum())


def _name_hash(name: str) -> int:
    """Stable 64-bit hash of a model name (keys its random number streams)."""
    return int.from_bytes(
        hashlib.blake2b(name.encode(), digest_size=8).digest(), "little"
    )


def _random_seed() -> int:
    return int(np.random.default_rng().integers(2**63))


def _targets(target: Prediction | Sequence[Prediction]) -> list[Prediction]:
    return [target] if isinstance(target, Prediction) else list(target)


def _check_sizes(n_outer: int, *, n_inner: int | None = None) -> None:
    if n_outer < 2:  # noqa: PLR2004
        msg = f"n_outer has to be at least 2 (for a standard error), got {n_outer}"
        raise ValueError(msg)
    if n_inner is not None and n_inner < 1:
        msg = f"n_inner has to be at least 1, got {n_inner}"
        raise ValueError(msg)
