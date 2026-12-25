# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Likelihood-tempered SMC with evidence and data-tempered updates (#265).

The particles start as draws from the priors and are moved through the
tempered posteriors p(θ) L(θ)^β, β from 0 to 1. Every stage reweights the
particles to the next β, resamples them (multinomial) and moves them with a
few MCMC steps that leave the tempered posterior invariant. The mean weights
of the stages multiply to the evidence p(data), and the particles' genealogy
gives its standard error (Lee & Whiteley 2018). `SmcResult.update` adds data
the same way, tempering the new data's likelihood with the old data kept in
the target (IBIS), so its evidence increment is the predictive likelihood of
the new data. Design notes: `docs/design/smc-design.md`.

References
----------
- SMC samplers: Del Moral, Doucet & Jasra (2006). Sequential Monte Carlo samplers. J. R.
  Stat. Soc. B 68(3). https://doi.org/10.1111/j.1467-9868.2006.00553.x
- Adaptive tempering by the ESS: Jasra, Stephens, Doucet & Tsagaris (2011). Inference
  for Lévy-driven stochastic volatility models via adaptive sequential Monte Carlo.
  Scand. J. Stat. 38(1). https://doi.org/10.1111/j.1467-9469.2010.00723.x
- Data tempering (IBIS): Chopin (2002). A sequential particle filter method for static
  models. Biometrika 89(3). https://doi.org/10.1093/biomet/89.3.539
- Number of move steps: Drovandi & Pettitt (2011). Estimation of parameters for
  macroparasite population evolution using approximate Bayesian computation. Biometrics
  67(1). https://doi.org/10.1111/j.1541-0420.2010.01410.x
- Standard error of the evidence: Lee & Whiteley (2018). Variance estimation in the
  particle filter. Biometrika 105(3). https://doi.org/10.1093/biomet/asy028
- Target acceptance rate 0.234: Roberts, Gelman & Gilks (1997). Weak convergence and
  optimal scaling of random walk Metropolis algorithms. Ann. Appl. Probab. 7(1).
  https://doi.org/10.1214/aoap/1034625254
"""

from __future__ import annotations

import math
import os
import warnings
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from wadler_lindig import pformat

from mxlpy.fit._mcmc import AdaptiveMetropolis, _Posterior, _setup_posterior
from mxlpy.fit.abstract import Condition, as_conditions
from mxlpy.parallel import _check_cancelled, parallelise
from mxlpy.types import Result

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from mxlpy.distributions import Prior
    from mxlpy.fit._mcmc import McmcSampler
    from mxlpy.fit.abstract import Data, PostprocessFn
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.types import AnyModel, Array

__all__ = ["SmcResult", "smc"]

# Acceptance rate the scale of the random-walk moves is tuned towards
_TARGET_ACCEPTANCE = 0.234
# Move steps of the first stage, and the range of the later ones
_FIRST_STEPS = 10
_MIN_STEPS, _MAX_STEPS = 2, 30
# Probability of a particle not moving at all within a stage's steps
_STUCK_PROBABILITY = 0.01
_MAX_STAGES = 1000
# Smallest temperature step before the run counts as stalled
_MIN_STEP = 1e-12
# Warn when fewer particles than this have a finite likelihood
_MIN_FINITE_FRACTION = 0.1
_DRAW_ATTEMPTS = 100
_CHUNKS_PER_WORKER = 4
# Proposal standard deviation (sampling space) of a degenerate particle cloud
_FALLBACK_SCALE = 0.1


###############################################################################
# State
###############################################################################


@dataclass(kw_only=True)
class _Setup:
    """What `SmcResult.update` needs to add conditions: the run's inputs."""

    model: AnyModel
    conditions: dict[str, Condition]
    prior: dict[str, Prior]
    noise: NoiseLike | None
    y0: dict[str, float] | None
    protocol: pd.DataFrame | None
    runner: Any | None
    postprocess_fn: PostprocessFn | None
    entropy: int | Sequence[int]
    parallel: bool
    max_workers: int | None
    timeout: float | None


@dataclass(kw_only=True)
class _Cloud:
    """Equally weighted particles after a run, and their genealogy.

    `eves` holds each particle's ancestor among the initial prior draws,
    `n_weightings` the number of weighting stages so far (both continue in
    `update`); `last_weights` and `last_eves` are those of the last
    weighting, before its resampling, for the evidence's standard error.
    """

    z: Array
    log_likelihoods: Array
    eves: NDArray[np.intp]
    n_weightings: int
    last_weights: Array
    last_eves: NDArray[np.intp]


@dataclass
class _Run:
    cloud: _Cloud
    log_evidence: float
    temperatures: list[float]
    stage_ess: list[float]


###############################################################################
# Result
###############################################################################


@dataclass(kw_only=True)
class SmcResult:
    """Particles of a tempered SMC run with the log evidence (a `fit.Posterior`).

    Every stage, including the last, ends with resampling and moves, so the
    final particles are equally weighted (`weights()` returns
    `log_weights` all the same, so consumers can treat SMC like any other
    weighted `fit.Posterior`).

    Attributes
    ----------
    parameter_names
        Sampled names
    particles
        Final particles (natural units), one row per particle
    log_weights
        Normalised log weights of the particles (all `-log(n_particles)`)
    log_evidence
        Estimate of log p(data) (sum of the per-stage log mean weights),
        including the data of all `update`s
    log_evidence_se
        Its standard error, from the particles' genealogy (Lee & Whiteley
        2018), NaN when all particles descend from the same prior draw.
        Consistent for a fixed temperature schedule; the adaptive schedule is
        outside the theory, and the estimate becomes unreliable when few
        lineages survive
    stage_ess
        Effective sample size of the particles per tempering stage, after
        reweighting (index `round`, `stage`; stage 0 holds the start)
    temperatures
        Likelihood exponent reached by each stage (index `round`, `stage`):
        round 0 is the run of `fit.smc` (β from 0 to 1), round k the k-th
        `update` (the exponent of its new data)
    predictive
        Log predictive likelihood of each `update` (its evidence increment),
        indexed by the round; empty after `fit.smc`

    """

    parameter_names: list[str]
    particles: Array
    log_weights: Array
    log_evidence: float
    log_evidence_se: float
    stage_ess: pd.Series
    temperatures: pd.Series
    predictive: pd.Series
    _posterior: _Posterior = field(repr=False)
    _sampler: McmcSampler = field(repr=False)
    _setup: _Setup = field(repr=False)
    _cloud: _Cloud = field(repr=False)

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def update(self, condition: Condition | Sequence[Condition]) -> Result[SmcResult]:
        """Add experiments by data tempering; evidence increment = their joint predictive likelihood.

        The particles are reweighted by the new conditions' likelihood in
        tempered stages (resample + `AdaptiveMetropolis` moves on the
        extended posterior), so no earlier data is refitted. The data are
        named `update<round>_<i>` (i from 1); conditions may only set or
        rename sampled names. The run continues with the settings of
        `fit.smc` (sampler, parallelism, seed), and this result is unchanged.

        Returns
        -------
        Result[SmcResult]
            The posterior given all data, with `predictive` extended by the
            log predictive likelihood p(new data | old data)

        """
        conditions = (
            [condition] if isinstance(condition, Condition) else list(condition)
        )
        if not conditions:
            return Result(ValueError("update needs at least one condition"))
        round_ = len(self.predictive) + 1
        setup = self._setup
        try:
            setup, extended = _extend_posterior(setup, conditions, round_)
            n_old = len(self._posterior.residuals)
            tempered = np.arange(len(extended.residuals)) >= n_old
            new_only = replace(
                extended,
                residuals=extended.residuals[n_old:],
                sources=extended.sources[n_old:],
            )
            cloud = replace(
                self._cloud,
                log_likelihoods=np.hstack(
                    [
                        self._cloud.log_likelihoods,
                        _log_likelihoods(new_only, self._cloud.z, setup),
                    ]
                ),
            )
            run = _temper(
                extended,
                cloud,
                tempered,
                sampler=self._sampler,
                setup=setup,
                round_=round_,
            )
        except Exception as e:  # noqa: BLE001
            return Result(e)
        predictive = pd.concat(
            [self.predictive, pd.Series([run.log_evidence], index=[round_])]
        )
        predictive.index.name = "round"
        return Result(
            _result(
                extended,
                self._sampler,
                setup,
                run,
                log_evidence=self.log_evidence + run.log_evidence,
                previous=self,
                predictive=predictive,
                round_=round_,
            )
        )

    def samples(self) -> pd.DataFrame:
        """Particles, one row per particle."""
        return pd.DataFrame(self.particles, columns=self.parameter_names)

    def weights(self) -> pd.Series:
        """Particle weights, summing to 1."""
        w = np.exp(self.log_weights - _lse(self.log_weights))
        return pd.Series(w / w.sum(), name="weight")

    def credible_intervals(self, level: float = 0.95) -> pd.DataFrame:
        """Weighted equal-tailed credible intervals per parameter.

        Returns
        -------
        pd.DataFrame
            One row per parameter, with columns `lower`, `median` and `upper`

        """
        tail = (1 - level) / 2
        quantiles = [tail, 0.5, 1 - tail]
        w = self.weights().to_numpy()
        rows = {}
        for name, x in self.samples().items():
            order = np.argsort(x.to_numpy(), kind="stable")
            values, ws = x.to_numpy()[order], w[order]
            # Weighted linear interpolation: with equal weights the i-th of N
            # sorted values sits at (i - 1) / (N - 1), as `McmcResult`'s quantiles
            cdf = (np.cumsum(ws) - ws) / (1 - ws[-1])
            rows[name] = np.interp(quantiles, cdf, values)
        return pd.DataFrame.from_dict(
            rows, orient="index", columns=["lower", "median", "upper"]
        )


def smc(
    model: AnyModel,
    data: Data,
    *,
    prior: Mapping[str, Prior],
    noise: NoiseLike | None = None,
    n_particles: int = 2000,
    sampler: McmcSampler | None = None,
    y0: dict[str, float] | None = None,
    protocol: pd.DataFrame | None = None,
    runner: Any | None = None,
    postprocess_fn: PostprocessFn | None = None,
    seed: int | None = None,
    parallel: bool = True,
    max_workers: int | None = None,
    timeout: float | None = None,
) -> Result[SmcResult]:
    """Likelihood-tempered SMC; mirrors `fit.mcmc`.

    Particles drawn from the prior are moved through tempered posteriors
    p(θ) L(θ)^β, β from 0 to 1 chosen adaptively so that the effective sample
    size drops to half (of the particles with a finite likelihood) per
    stage, with multinomial resampling and MCMC moves (default sampler:
    `AdaptiveMetropolis` started from the particle covariance). The product
    of the stages' mean weights estimates the evidence, so
    `select.posterior_probabilities` compares models.

    Every stage, including the one reaching β = 1, reweights, resamples and
    moves the particles, so the result is equally weighted. The moves are a
    random walk with the weighted particle covariance times `s · 2.38² / d`,
    where the scale `s` is tuned towards an acceptance rate of 0.234, and as
    many steps as leave a particle unmoved with probability 0.01 at the last
    stage's acceptance rate (2 to 30, 10 in the first stage); both are fixed
    within a stage. A run takes about `n_particles * steps * stages`
    simulations. A particle whose simulation fails has likelihood 0: it
    counts towards the evidence (prior mass without support by the data) but
    never survives a resampling.

    Parameters
    ----------
    model, data, prior, noise, y0, protocol, runner, postprocess_fn
        As in `fit.mcmc`; every prior needs a `sample(n, rng)` method
    n_particles
        Number of particles
    sampler
        MCMC kernel of the move steps. An `AdaptiveMetropolis` gets the
        scaled particle covariance as `initial_covariance` and, unless its
        `n_warmup` is set, no warm-up; another sampler is called as is
    seed, parallel, max_workers
        As in `fit.mcmc` (the move steps run in parallel, in chunks of
        particles); the result doesn't depend on `parallel` or the chunks
    timeout
        Maximum time per chunk of particles (about a quarter of a worker's
        share) in seconds, only with `parallel`; a chunk that doesn't finish
        in time fails the run

    Returns
    -------
    Result[SmcResult]
        The particles, the log evidence and the stages

    Examples
    --------
        >>> res = fit.smc(
        ...     model, data, prior={"k1": LogNormal(0, 1)}, noise=0.1
        ... ).unwrap_or_err()
        >>> res.log_evidence, res.credible_intervals()

    """
    if not prior:
        return Result(ValueError("prior is empty, so there is nothing to sample"))
    if n_particles < 2:  # noqa: PLR2004
        return Result(ValueError(f"smc needs at least 2 particles, got {n_particles}"))
    sampler = AdaptiveMetropolis() if sampler is None else sampler
    try:
        posterior = _build_posterior(
            model,
            data,
            prior=prior,
            noise=noise,
            y0=y0,
            protocol=protocol,
            runner=runner,
            postprocess_fn=postprocess_fn,
        )
        setup = _Setup(
            model=deepcopy(model),
            conditions=as_conditions(data),
            prior=dict(prior),
            noise=noise,
            y0=None if y0 is None else dict(y0),
            protocol=protocol,
            runner=runner,
            postprocess_fn=postprocess_fn,
            entropy=np.random.SeedSequence(seed).entropy,  # type: ignore[arg-type]
            parallel=parallel,
            max_workers=max_workers,
            timeout=timeout,
        )
        run = _start(posterior, n_particles, sampler=sampler, setup=setup)
    except Exception as e:  # noqa: BLE001
        return Result(e)
    return Result(
        _result(
            posterior,
            sampler,
            setup,
            run,
            log_evidence=run.log_evidence,
            previous=None,
            predictive=pd.Series(
                dtype=float, index=pd.Index([], dtype=int, name="round")
            ),
            round_=0,
        )
    )


def _result(
    posterior: _Posterior,
    sampler: McmcSampler,
    setup: _Setup,
    run: _Run,
    *,
    log_evidence: float,
    previous: SmcResult | None,
    predictive: pd.Series,
    round_: int,
) -> SmcResult:
    index = pd.MultiIndex.from_product(
        [[round_], range(len(run.temperatures))], names=["round", "stage"]
    )
    temperatures = pd.Series(run.temperatures, index=index, name="temperature")
    stage_ess = pd.Series(run.stage_ess, index=index, name="ess")
    if previous is not None:
        temperatures = pd.concat([previous.temperatures, temperatures])
        stage_ess = pd.concat([previous.stage_ess, stage_ess])
    cloud = run.cloud
    n = len(cloud.z)
    return SmcResult(
        parameter_names=list(posterior.names),
        particles=posterior.to_natural(cloud.z),
        log_weights=np.full(n, -math.log(n)),
        log_evidence=log_evidence,
        log_evidence_se=_log_evidence_se(
            cloud.last_weights, cloud.last_eves, cloud.n_weightings
        ),
        stage_ess=stage_ess,
        temperatures=temperatures,
        predictive=predictive.rename("predictive"),
        _posterior=posterior,
        _sampler=sampler,
        _setup=setup,
        _cloud=cloud,
    )


###############################################################################
# Setup
###############################################################################


def _build_posterior(
    model: AnyModel,
    data: Data,
    *,
    prior: Mapping[str, Prior],
    noise: NoiseLike | None,
    y0: dict[str, float] | None,
    protocol: pd.DataFrame | None,
    runner: Any | None,
    postprocess_fn: PostprocessFn | None,
) -> _Posterior:
    """The posterior density of `fit.mcmc` (shared setup, factored out of `mcmc`)."""
    _, posterior = _setup_posterior(
        model,
        data,
        prior=prior,
        noise=noise,
        y0=y0,
        protocol=protocol,
        runner=runner,
        postprocess_fn=postprocess_fn,
    )
    return posterior


def _extend_posterior(
    setup: _Setup, conditions: list[Condition], round_: int
) -> tuple[_Setup, _Posterior]:
    """The posterior with the residuals of further conditions added (after the old ones)."""
    new = {f"update{round_}_{i}": c for i, c in enumerate(conditions, start=1)}
    if clash := sorted(set(new) & set(setup.conditions)):
        msg = f"The data already has data sets named {clash}"
        raise ValueError(msg)
    for name, c in new.items():
        if not isinstance(c, Condition):  # pyright: ignore[reportUnnecessaryIsInstance]
            msg = f"update takes fit.Conditions, got {type(c).__name__} for {name!r}"
            raise TypeError(msg)
    setup = replace(setup, conditions=setup.conditions | new)
    posterior = _build_posterior(
        setup.model,
        setup.conditions,
        prior=setup.prior,
        noise=setup.noise,
        y0=setup.y0,
        protocol=setup.protocol,
        runner=setup.runner,
        postprocess_fn=setup.postprocess_fn,
    )
    return setup, posterior


def _rng(setup: _Setup, *key: int) -> np.random.Generator:
    """Generator of a fixed place in the run (round, stage, particle), independent of chunking."""
    return np.random.default_rng(np.random.SeedSequence(setup.entropy, spawn_key=key))


def _prior_draws(posterior: _Posterior, n: int, rng: np.random.Generator) -> Array:
    """N draws from the priors in sampling space.

    Draws outside a prior's support (by `log_pdf`), or on the boundary of a
    log-sampled one, are drawn again.
    """
    if missing := [
        name
        for name, p in zip(posterior.names, posterior.priors, strict=True)
        if not callable(getattr(p, "sample", None))
    ]:
        msg = f"fit.smc draws from the priors, which need a sample(n, rng) method: missing for {missing}"
        raise ValueError(msg)
    theta = np.empty((n, len(posterior.names)))
    z = theta
    redraw = np.arange(n)
    for _ in range(_DRAW_ATTEMPTS):
        for j, p in enumerate(posterior.priors):
            theta[redraw, j] = np.asarray(
                p.sample(len(redraw), rng),  # type: ignore[attr-defined]
                dtype=float,
            )
        z = posterior.to_sampling(theta)
        valid = np.isfinite(z[redraw]).all(axis=1) & np.isfinite(
            [posterior.log_prior(t) for t in theta[redraw]]
        )
        redraw = redraw[~valid]
        if not len(redraw):
            return z
    bad = [
        name
        for j, name in enumerate(posterior.names)
        if not np.isfinite(z[redraw, j]).all()
        or not all(
            np.isfinite(posterior.priors[j].log_pdf(theta[i, j])) for i in redraw
        )
    ]
    msg = f"The priors of {bad} draw values outside their own support"
    raise ValueError(msg)


###############################################################################
# Tempering
###############################################################################


def _temper(
    posterior: _Posterior,
    cloud: _Cloud,
    tempered: NDArray[np.bool_],
    *,
    sampler: McmcSampler,
    setup: _Setup,
    round_: int,
) -> _Run:
    """Temper the likelihood of the `tempered` data sets from 0 to 1 (raises)."""
    n = len(cloud.z)
    z, lls, eves = cloud.z, cloud.log_likelihoods, cloud.eves
    n_weightings = cloud.n_weightings
    beta, log_evidence = 0.0, 0.0
    temperatures, stage_ess = [0.0], [float(n)]
    scale, n_steps = 1.0, _FIRST_STEPS
    warned = False
    stage = 0
    while beta < 1.0:
        stage += 1
        if stage > _MAX_STAGES:
            msg = f"SMC didn't reach the posterior within {_MAX_STAGES} stages"
            raise RuntimeError(msg)
        if np.isposinf(lls).any():
            msg = "A particle has an infinite likelihood (+inf log-likelihood)"
            raise ValueError(msg)
        ll = lls[:, tempered].sum(axis=1)
        n_finite = int(np.isfinite(ll).sum())
        if n_finite == 0:
            msg = "No particle has a finite likelihood (all simulations failed)"
            raise ValueError(msg)
        if n_finite < _MIN_FINITE_FRACTION * n and not warned:
            warned = True
            warnings.warn(
                f"Only {n_finite} of {n} particles have a finite likelihood (the "
                "others' simulations failed or miss data entries), so the SMC "
                "estimates rest on few particles",
                RuntimeWarning,
                stacklevel=3,
            )
        beta_next = _next_temperature(ll, beta)
        increments = _temper_weights(ll, beta, beta_next)
        # The weights before are uniform, as every stage resamples
        log_mean = _lse(increments) - math.log(n)
        log_evidence += log_mean
        weights = np.exp(increments - _lse(increments))
        n_weightings += 1
        last_weights, last_eves = weights, eves
        temperatures.append(beta_next)
        stage_ess.append(float(1 / np.sum(weights**2)))

        covariance = _proposal_covariance(z, weights, scale)
        idx = _resample(weights, _rng(setup, round_, stage, 0))
        z, lls, eves = z[idx], lls[idx], eves[idx]
        z, lls, acceptance = _mutate(
            posterior,
            z,
            lls,
            beta_next,
            tempered,
            sampler=sampler,
            covariance=covariance,
            n_steps=n_steps,
            setup=setup,
            key=(round_, stage),
        )
        mean_acceptance = float(np.mean(acceptance))
        scale *= math.exp(mean_acceptance - _TARGET_ACCEPTANCE)
        n_steps = _n_steps(mean_acceptance)
        beta = beta_next
    return _Run(
        cloud=_Cloud(
            z=z,
            log_likelihoods=lls,
            eves=eves,
            n_weightings=n_weightings,
            last_weights=last_weights,  # pyright: ignore[reportPossiblyUnboundVariable]
            last_eves=last_eves,  # pyright: ignore[reportPossiblyUnboundVariable]
        ),
        log_evidence=log_evidence,
        temperatures=temperatures,
        stage_ess=stage_ess,
    )


def _start(
    posterior: _Posterior, n_particles: int, *, sampler: McmcSampler, setup: _Setup
) -> _Run:
    """The run of `fit.smc`: prior draws tempered to the posterior (raises)."""
    z = _prior_draws(posterior, n_particles, _rng(setup, 0, 0))
    cloud = _Cloud(
        z=z,
        log_likelihoods=_log_likelihoods(posterior, z, setup),
        eves=np.arange(n_particles),
        n_weightings=0,
        last_weights=np.full(n_particles, 1 / n_particles),
        last_eves=np.arange(n_particles),
    )
    tempered = np.ones(len(posterior.residuals), dtype=bool)
    return _temper(posterior, cloud, tempered, sampler=sampler, setup=setup, round_=0)


def _lse(x: Array) -> float:
    """Log Σ exp(x), -inf for an empty x."""
    return float(cast("float", logsumexp(x))) if len(x) else -math.inf


def _ess(log_weights: Array) -> float:
    """Effective sample size (Σw)² / Σw² of unnormalised log weights."""
    return math.exp(2 * _lse(log_weights) - _lse(2 * log_weights))


def _next_temperature(log_likelihood: Array, beta: float) -> float:
    """Next β by bisection so that the ESS halves.

    The particles are equally weighted (after resampling or as prior draws),
    so the target is half the ESS of an infinitesimal step, the number of
    particles with a finite likelihood: particles without one don't stall
    the run. Jumps to 1 if the ESS stays above it. Raises for +inf
    log-likelihoods and for steps below `_MIN_STEP`.
    """
    ll = np.where(np.isnan(log_likelihood), -np.inf, log_likelihood)
    if np.isposinf(ll).any():
        msg = "A particle has an infinite likelihood (+inf log-likelihood)"
        raise ValueError(msg)
    ll = ll[np.isfinite(ll)]
    target = 0.5 * len(ll)
    remaining = 1.0 - beta
    if _ess(remaining * ll) >= target:
        return 1.0
    lo, hi = 0.0, remaining
    while hi - lo > _MIN_STEP * 1e-3:
        mid = 0.5 * (lo + hi)
        if _ess(mid * ll) >= target:
            lo = mid
        else:
            hi = mid
    if lo < _MIN_STEP:
        msg = (
            "SMC stalled: even a temperature step below "
            f"{_MIN_STEP} halves the effective sample size (at β = {beta})"
        )
        raise RuntimeError(msg)
    return min(beta + lo, 1.0)


def _temper_weights(log_likelihood: Array, beta: float, beta_next: float) -> Array:
    """Incremental log weights (β_next - β) log L of every particle.

    Particles without a finite likelihood get -inf (never `0 * -inf`).
    """
    out = np.full(len(log_likelihood), -np.inf)
    finite = np.isfinite(log_likelihood)
    out[finite] = (beta_next - beta) * log_likelihood[finite]
    return out


def _resample(weights: Array, rng: np.random.Generator) -> NDArray[np.intp]:
    """Multinomial resampling by the normalised weights: indices of the new particles.

    Multinomial (rather than systematic) resampling, as the genealogy
    estimate of the evidence's standard error is proven for it.
    """
    n = len(weights)
    return np.repeat(np.arange(n), rng.multinomial(n, weights / weights.sum()))


def _log_evidence_se(
    weights: Array, eves: NDArray[np.intp], n_weightings: int
) -> float:
    """Standard error of the log evidence (Lee & Whiteley 2018).

    The relative variance of the evidence is estimated as
    `1 - (N / (N - 1))^n (1 - Σ_k (Σ_{i: E_i = k} W_i)²)` with the
    normalised weights `W` of the last weighting (before its resampling),
    the particles' ancestors `E` among the initial draws and `n` weighting
    stages; the delta method turns it into the standard error of log Z.
    """
    n = len(weights)
    if len(np.unique(eves[weights > 0])) < 2:  # noqa: PLR2004
        return math.nan
    mass = np.bincount(eves, weights=weights, minlength=n)
    inflation = math.exp(n_weightings * math.log1p(1 / (n - 1)))
    variance = 1 - inflation * (1 - float(np.sum(mass**2)))
    return math.sqrt(max(variance, 0.0))


###############################################################################
# Moves
###############################################################################


@dataclass
class _Tempered:
    """Log density of a tempered posterior in sampling space, for the moves of one particle.

    log p(θ) + log-likelihood of the other data sets + β times that of the
    `tempered` ones + the log-transform's Jacobian. Remembers the
    log-likelihoods per data set of every evaluated point (seeded with the
    particle's own), so the moved particle's are known.
    """

    posterior: _Posterior
    beta: float
    tempered: NDArray[np.bool_]
    cache: dict[bytes, Array]

    def log_likelihoods(self, z: Array) -> Array:
        key = z.tobytes()
        if (lls := self.cache.get(key)) is None:
            lls = self.posterior.log_likelihoods(self.posterior.to_natural(z))
            self.cache[key] = lls
        return lls

    def __call__(self, z: Array) -> float:
        _check_cancelled()
        z = np.asarray(z, dtype=float)
        if not np.isfinite(z).all():
            return -np.inf
        if not np.isfinite(
            lp := self.posterior.log_prior(self.posterior.to_natural(z))
        ):
            return -np.inf
        lls = self.log_likelihoods(z)
        if not np.isfinite(fixed := float(np.sum(lls[~self.tempered]))):
            return -np.inf
        out = lp + fixed + float(np.sum(z[self.posterior.log_scaled]))
        if self.beta > 0:
            if not np.isfinite(ll := float(np.sum(lls[self.tempered]))):
                return -np.inf
            out += self.beta * ll
        return out


def _proposal_covariance(z: Array, weights: Array, scale: float) -> Array:
    """`scale · 2.38² / d` times the weighted particle covariance (plus a ridge).

    The covariance of a degenerate cloud (a single particle with weight, or
    none spread) is replaced by a small isotropic one.
    """
    dim = z.shape[1]
    cov = np.zeros((dim, dim))
    if np.count_nonzero(weights) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = np.atleast_2d(np.cov(z, rowvar=False, aweights=weights))
    if not np.isfinite(cov).all() or np.trace(cov) <= 0:
        cov = np.eye(dim) * _FALLBACK_SCALE**2
    cov = cov + 1e-10 * float(np.mean(np.diag(cov))) * np.eye(dim)
    return scale * 2.38**2 / dim * cov


def _n_steps(acceptance: float) -> int:
    """Move steps leaving a particle unmoved with probability 0.01 (Drovandi & Pettitt 2011)."""
    if acceptance <= 0:
        return _MAX_STEPS
    if acceptance >= 1:
        return _MIN_STEPS
    steps = math.ceil(math.log(_STUCK_PROBABILITY) / math.log1p(-acceptance))
    return min(max(steps, _MIN_STEPS), _MAX_STEPS)


def _n_chunks(n: int, setup: _Setup) -> int:
    if not setup.parallel:
        return 1
    workers = setup.max_workers or os.cpu_count() or 1
    return max(1, min(n, _CHUNKS_PER_WORKER * workers))


def _move(
    inp: tuple[Array, Array, NDArray[np.intp]],
    *,
    posterior: _Posterior,
    beta: float,
    tempered: NDArray[np.bool_],
    sampler: McmcSampler,
    covariance: Array,
    n_steps: int,
    setup: _Setup,
    key: tuple[int, int],
) -> tuple[Array, Array, Array]:
    """`n_steps` MCMC steps of each particle of a chunk on the tempered posterior.

    Each particle has its own generator (by its position in the cloud), so
    the moves don't depend on the chunking.
    """
    if isinstance(sampler, AdaptiveMetropolis):
        sampler = replace(
            sampler,
            initial_covariance=covariance,
            n_warmup=0 if sampler.n_warmup is None else sampler.n_warmup,
        )
    zs, lls, positions = inp
    z_out, ll_out = np.empty_like(zs), np.empty_like(lls)
    acceptance = np.empty(len(zs))
    for row, (start, ll0, i) in enumerate(zip(zs, lls, positions, strict=True)):
        z0 = np.array(start, dtype=float)
        target = _Tempered(posterior, beta, tempered, {z0.tobytes(): ll0})
        chain = sampler(target, z0, n_steps, _rng(setup, *key, int(i) + 1))
        z_new = np.array(chain.samples[-1], dtype=float)
        z_out[row] = z_new
        ll_out[row] = target.log_likelihoods(z_new)
        acceptance[row] = chain.acceptance_rate
    return z_out, ll_out, acceptance


def _mutate(
    posterior: _Posterior,
    z: Array,
    log_likelihoods: Array,
    beta: float,
    tempered: NDArray[np.bool_],
    *,
    sampler: McmcSampler,
    covariance: Array,
    n_steps: int,
    setup: _Setup,
    key: tuple[int, int],
) -> tuple[Array, Array, Array]:
    """Move every particle with the MCMC kernel (scaled by the particle covariance).

    Returns the moved particles, their log-likelihoods per data set and
    their acceptance rates; raises `TimeoutError` if a chunk times out.
    """
    positions = np.arange(len(z))
    chunks = np.array_split(positions, _n_chunks(len(z), setup))
    moved = dict(
        parallelise(
            partial(
                _move,
                posterior=posterior,
                beta=beta,
                tempered=tempered,
                sampler=sampler,
                covariance=covariance,
                n_steps=n_steps,
                setup=setup,
                key=key,
            ),
            [(c, (z[idx], log_likelihoods[idx], idx)) for c, idx in enumerate(chunks)],
            parallel=setup.parallel,
            max_workers=setup.max_workers,
            timeout=setup.timeout,
            disable_tqdm=True,
        )
    )
    if len(moved) < len(chunks):
        msg = (
            f"{len(chunks) - len(moved)} of {len(chunks)} chunks of particles didn't "
            f"move within the timeout of {setup.timeout} s"
        )
        raise TimeoutError(msg)
    parts = [moved[c] for c in range(len(chunks))]
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def _evaluate(inp: Array, *, posterior: _Posterior) -> Array:
    """Log-likelihoods per data set of a chunk of particles."""
    _check_cancelled()
    return posterior.sample_log_likelihoods(inp)


def _log_likelihoods(posterior: _Posterior, z: Array, setup: _Setup) -> Array:
    """Log-likelihoods per data set of all particles, in parallel chunks (raises on timeout)."""
    chunks = np.array_split(np.arange(len(z)), _n_chunks(len(z), setup))
    done = dict(
        parallelise(
            partial(_evaluate, posterior=posterior),
            [(c, z[idx]) for c, idx in enumerate(chunks)],
            parallel=setup.parallel,
            max_workers=setup.max_workers,
            timeout=setup.timeout,
            disable_tqdm=True,
        )
    )
    if len(done) < len(chunks):
        msg = f"Simulating the particles didn't finish within the timeout of {setup.timeout} s"
        raise TimeoutError(msg)
    return np.concatenate([done[c] for c in range(len(chunks))])
