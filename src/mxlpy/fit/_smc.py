# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Likelihood-tempered SMC with evidence and data-tempered updates (#265)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy._planned import planned, todo
from mxlpy.fit._mcmc import AdaptiveMetropolis, McmcChain, _Posterior
from mxlpy.fit.abstract import Condition
from mxlpy.parallel import parallelise

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from mxlpy.distributions import Prior
    from mxlpy.fit._mcmc import McmcSampler
    from mxlpy.fit.abstract import Data, PostprocessFn
    from mxlpy.fit.losses import NoiseLike
    from mxlpy.types import AnyModel, Array, Result

__all__ = ["SmcResult", "smc"]


@planned(265)
@dataclass(kw_only=True)
class SmcResult:
    """Particles of a tempered SMC run with the log evidence (a `fit.Posterior`).

    Attributes
    ----------
    parameter_names
        Sampled names
    particles
        Final particles (natural units), one row per particle
    log_weights
        Normalised log weights of the particles
    log_evidence
        Estimate of log p(data) (sum of the per-stage log mean weights)
    log_evidence_se
        Its standard error
    stage_ess
        Effective sample size of the particles per tempering stage
    temperatures
        Likelihood exponent per stage (0 to 1, then one stage per update)
    predictive
        Log predictive likelihood of each `update` (its evidence increment)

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

    def update(self, condition: Condition | Sequence[Condition]) -> Result[SmcResult]:
        """Add experiments by data tempering; evidence increment = their joint predictive likelihood.

        The particles are reweighted by the new conditions' likelihood in
        tempered stages (resample + `AdaptiveMetropolis` moves on the
        extended posterior), so no earlier data is refitted.
        """
        conditions = (
            [condition] if isinstance(condition, Condition) else list(condition)
        )
        extended = _extend_posterior(self._posterior, conditions)
        todo(265, extended)

    def samples(self) -> pd.DataFrame:
        """Particles, one row per particle."""
        todo(265, self.particles)

    def weights(self) -> pd.Series:
        """Particle weights, summing to 1."""
        todo(265, self.log_weights)

    def credible_intervals(self, level: float = 0.95) -> pd.DataFrame:
        """Weighted equal-tailed credible intervals per parameter."""
        todo(265, level)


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
    size drops to half per stage, with multinomial resampling and MCMC moves
    (default sampler: `AdaptiveMetropolis` started from the particle
    covariance). The product of the stages' mean weights estimates the
    evidence, so `select.posterior_probabilities` compares models.

    Parameters
    ----------
    model, data, prior, noise, y0, protocol, runner, postprocess_fn
        As in `fit.mcmc`
    n_particles
        Number of particles
    sampler
        MCMC kernel of the move steps (gets the particle covariance)
    seed, parallel, max_workers, timeout
        As in `fit.mcmc` (the move steps run in parallel)

    """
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
    rng = np.random.default_rng(seed)
    particles = _prior_draws(posterior, n_particles, rng)
    beta = 0.0
    beta_next = _next_temperature(posterior, particles, beta)
    weights = _temper_weights(posterior, particles, beta, beta_next)
    particles = _resample(particles, weights, rng)
    particles = _mutate(
        posterior,
        particles,
        beta_next,
        sampler=sampler or AdaptiveMetropolis(),
        seed=seed,
        parallel=parallel,
        max_workers=max_workers,
        timeout=timeout,
    )
    todo(265, particles)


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
    todo(265, model, data, prior, noise, y0, protocol, runner, postprocess_fn)


def _extend_posterior(posterior: _Posterior, conditions: list[Condition]) -> _Posterior:
    """The posterior with the residuals of further conditions added."""
    todo(265, posterior, conditions)


def _prior_draws(posterior: _Posterior, n: int, rng: np.random.Generator) -> Array:
    """N draws from the priors in sampling space."""
    todo(265, posterior.priors, n, rng)


def _next_temperature(posterior: _Posterior, particles: Array, beta: float) -> float:
    """Next β by bisection so that the conditional ESS halves."""
    todo(265, posterior, particles, beta)


def _temper_weights(
    posterior: _Posterior, particles: Array, beta: float, beta_next: float
) -> Array:
    """Incremental log weights (β_next - β) log L of every particle."""
    todo(265, posterior, particles, beta, beta_next)


def _resample(particles: Array, log_weights: Array, rng: np.random.Generator) -> Array:
    """Systematic resampling by the weights."""
    todo(265, particles, log_weights, rng)


def _move(
    inp: tuple[Array, np.random.SeedSequence],
    *,
    posterior: _Posterior,
    beta: float,
    sampler: McmcSampler,
    covariance: Array,
) -> McmcChain:
    """A few MCMC steps of one particle on the tempered posterior."""
    if isinstance(sampler, AdaptiveMetropolis):
        sampler = replace(sampler, initial_covariance=covariance)
    todo(265, inp, posterior, beta, sampler)


def _mutate(
    posterior: _Posterior,
    particles: Array,
    beta: float,
    *,
    sampler: McmcSampler,
    seed: int | None,
    parallel: bool,
    max_workers: int | None,
    timeout: float | None,
) -> Array:
    """Move every particle with the MCMC kernel (scaled by the particle covariance)."""
    covariance = np.atleast_2d(np.cov(particles, rowvar=False))
    seeds = np.random.SeedSequence(seed).spawn(len(particles))
    moved = parallelise(
        partial(
            _move,
            posterior=posterior,
            beta=beta,
            sampler=sampler,
            covariance=covariance,
        ),
        [(i, (p, s)) for i, (p, s) in enumerate(zip(particles, seeds, strict=True))],
        parallel=parallel,
        max_workers=max_workers,
        timeout=timeout,
        disable_tqdm=True,
    )
    todo(265, moved)
