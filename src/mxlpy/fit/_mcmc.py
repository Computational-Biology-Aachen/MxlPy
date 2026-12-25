# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Bayesian posterior sampling of model parameters by MCMC.

The log posterior is the Gaussian log likelihood of the (unscaled) data, one
or several data sets, under their known measurement noise (`fit.Noise` or a
sigma), plus the log density of each parameter's prior.
Parameters whose prior lives on (0, inf) are sampled as their logarithm, which
mixes much better across orders of magnitude; all results are reported in
natural units.

References
----------
- Adaptive Metropolis: Haario, Saksman & Tamminen (2001). An adaptive Metropolis
  algorithm. Bernoulli 7(2). https://doi.org/10.2307/3318737
- Proposal scaling 2.38² / d: Roberts, Gelman & Gilks (1997). Weak convergence and
  optimal scaling of random walk Metropolis algorithms. Ann. Appl. Probab. 7(1).
  https://doi.org/10.1214/aoap/1034625254
- R-hat and bulk ESS: Vehtari, Gelman, Simpson, Carpenter & Bürkner (2021).
  Rank-normalization, folding, and localization: an improved R-hat for assessing
  convergence of MCMC. Bayesian Anal. 16(2). https://doi.org/10.1214/20-BA1221
- Initial monotone sequence of the ESS: Geyer (1992). Practical Markov chain Monte
  Carlo. Stat. Sci. 7(4). https://doi.org/10.1214/ss/1177011137
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import pandas as pd
from scipy import stats
from wadler_lindig import pformat

from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.fit._gradient import GradientResidual
from mxlpy.fit._problem import _Problem, setup_problem
from mxlpy.fit.abstract import as_conditions
from mxlpy.fit.losses import GaussianNll, NoiseLike
from mxlpy.parallel import _check_cancelled, parallelise
from mxlpy.types import Array, Result

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from mxlpy.distributions import Prior
    from mxlpy.fit.abstract import Data, PostprocessFn
    from mxlpy.fit.losses import _BoundNoise
    from mxlpy.plot import FigAxs

__all__ = [
    "AdaptiveMetropolis",
    "McmcChain",
    "McmcResult",
    "McmcSampler",
    "mcmc",
]

from mxlpy.types import AnyModel

# Relative spread of the chains' starting points around x0
_START_JITTER = 0.1
_START_ATTEMPTS = 100
# Converged: R-hat below and bulk ESS at least (Vehtari et al. 2021)
_R_HAT_MAX = 1.01
_ESS_MIN = 400


###############################################################################
# Samplers
###############################################################################


@dataclass
class McmcChain:
    """One chain of an MCMC sampler, in sampling space."""

    samples: Array
    log_density: Array
    acceptance_rate: float


class McmcSampler(Protocol):
    """Draws `n_samples` from an (unnormalised) log density, starting at `z0`."""

    def __call__(
        self,
        log_density: Callable[[Array], float],
        z0: Array,
        n_samples: int,
        rng: np.random.Generator,
    ) -> McmcChain:
        """Run one chain."""
        ...


@dataclass
class AdaptiveMetropolis:
    """Adaptive Metropolis sampler (Haario et al. 2001).

    During `n_warmup` steps, the Gaussian proposal's covariance is set every
    `adaptation_interval` steps to `2.38² / d` times the covariance of the
    chain so far (regularised by `epsilon`). The warm-up is then discarded, and
    the samples are drawn with the proposal frozen, so they form a proper
    Markov chain.

    Parameters
    ----------
    n_warmup
        Number of adaptation steps, defaults to the number of samples
    adaptation_interval
        Steps between two covariance updates
    initial_scale
        Standard deviation of the initial proposal per dimension (in sampling
        space, i.e. relative for log-sampled parameters)
    epsilon
        Regularisation added to the diagonal of the adapted covariance
    initial_covariance
        Covariance of the initial proposal (sampling space) instead of
        `initial_scale`, used as given (a diagonal proposal of its variances
        if it isn't positive definite); `fit.smc` sets it from the particles

    """

    n_warmup: int | None = None
    adaptation_interval: int = 100
    initial_scale: float = 0.1
    epsilon: float = 1e-10
    initial_covariance: Array | None = None

    def __call__(
        self,
        log_density: Callable[[Array], float],
        z0: Array,
        n_samples: int,
        rng: np.random.Generator,
    ) -> McmcChain:
        """Run one chain."""
        n_warmup = n_samples if self.n_warmup is None else self.n_warmup
        dim = len(z0)
        if self.initial_covariance is None:
            chol = np.eye(dim) * self.initial_scale
        else:
            chol = _proposal_factor(self.initial_covariance, dim)

        z, lp = np.asarray(z0, dtype=float), log_density(z0)
        warmup = np.empty((n_warmup, dim))
        samples = np.empty((n_samples, dim))
        densities = np.empty(n_samples)
        accepted = 0

        for step in range(n_warmup + n_samples):
            proposal = z + chol @ rng.standard_normal(dim)
            lp_proposal = log_density(proposal)
            is_accepted = np.log(rng.uniform()) < lp_proposal - lp
            if is_accepted:
                z, lp = proposal, lp_proposal

            if step < n_warmup:
                warmup[step] = z
                if (step + 1) % self.adaptation_interval == 0:
                    chol = self._adapt(warmup[: step + 1], chol)
            else:
                i = step - n_warmup
                samples[i] = z
                densities[i] = lp
                accepted += int(is_accepted)

        return McmcChain(
            samples=samples,
            log_density=densities,
            acceptance_rate=accepted / n_samples if n_samples else 0.0,
        )

    def _adapt(self, history: Array, chol: Array) -> Array:
        dim = history.shape[1]
        empirical = np.atleast_2d(np.cov(history, rowvar=False))
        if np.trace(empirical) <= self.epsilon * dim:
            # Nothing accepted yet: shrink the proposal instead
            return chol * 0.5
        cov = 2.38**2 / dim * (empirical + self.epsilon * np.eye(dim))
        try:
            return np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            return chol


def _proposal_factor(covariance: Array, dim: int) -> Array:
    """Cholesky factor of a proposal covariance, diagonal if it isn't positive definite."""
    cov = np.atleast_2d(np.asarray(covariance, dtype=float))
    if cov.shape != (dim, dim) or not np.isfinite(cov).all():
        msg = f"initial_covariance needs finite entries and shape {(dim, dim)}, got {cov.shape}"
        raise ValueError(msg)
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return np.diag(np.sqrt(np.clip(np.diag(cov), 0.0, None)))


###############################################################################
# Result
###############################################################################


def _split_chains(x: Array) -> Array:
    """Split each chain (rows) into two halves, dropping a middle draw if odd."""
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, -half:]]) if half else x


def _rank_normalise(x: Array) -> Array:
    ranks = stats.rankdata(x, method="average").reshape(x.shape)
    return np.asarray(stats.norm.ppf((ranks - 3 / 8) / (x.size + 1 / 4)))


def _basic_r_hat(x: Array) -> float:
    n = x.shape[1]
    within = np.mean(np.var(x, axis=1, ddof=1))
    between = np.var(np.mean(x, axis=1), ddof=1)
    if within == 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * within + between) / within))


def _r_hat(x: Array) -> float:
    """Rank-normalised split R-hat (Vehtari et al. 2021) of chains (rows) of draws."""
    split = _split_chains(x)
    if split.shape[0] < 2 or split.shape[1] < 2:  # noqa: PLR2004
        return np.nan
    bulk = _basic_r_hat(_rank_normalise(split))
    folded = _basic_r_hat(_rank_normalise(np.abs(split - np.median(split))))
    return max(bulk, folded)


def _autocov(x: Array) -> Array:
    n = x.shape[1]
    centered = x - x.mean(axis=1, keepdims=True)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(centered, size, axis=1)
    return np.fft.irfft(f * np.conj(f), size, axis=1)[:, :n] / n


def _basic_ess(x: Array) -> float:
    """Effective sample size via Geyer's initial monotone sequence."""
    n_chain, n_draw = x.shape
    if n_draw < 4:  # noqa: PLR2004
        return np.nan
    acov = _autocov(x)
    mean_var = np.mean(acov[:, 0]) * n_draw / (n_draw - 1)
    var_plus = mean_var * (n_draw - 1) / n_draw
    if n_chain > 1:
        var_plus += np.var(np.mean(x, axis=1), ddof=1)
    if var_plus == 0:
        return np.nan

    rho = np.zeros(n_draw)
    rho[0] = rho_even = 1.0
    rho[1] = rho_odd = 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    t = 1
    while t < n_draw - 3 and rho_even + rho_odd > 0:
        rho_even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1], rho[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    # Initial monotone sequence
    t = 1
    while t <= max_t - 2:
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2
        t += 2
    total = n_chain * n_draw
    tau = -1.0 + 2.0 * np.sum(rho[: max_t + 1]) + np.sum(rho[max_t + 1 : max_t + 2])
    return float(total / max(tau, 1 / np.log10(total)))


def _ess(x: Array) -> float:
    """Bulk effective sample size (Vehtari et al. 2021) of chains (rows) of draws."""
    return _basic_ess(_rank_normalise(_split_chains(x)))


@dataclass
class McmcResult:
    """Posterior samples of an MCMC run, in natural units.

    Attributes
    ----------
    parameter_names
        Names of the sampled parameters, the last axis of `chains`
    chains
        Samples, shape (n_chains, n_samples, n_parameters)
    log_posterior
        Unnormalised log posterior density of each sample, shape (n_chains, n_samples)
    acceptance_rates
        Fraction of accepted proposals per chain
    log_likelihood
        Normalised log-likelihood of each data set at each sample, shape
        (n_chains, n_samples, n_data_sets); summed over the data sets plus
        the log prior it is `log_posterior`
    data_set_names
        Names of the data sets, the last axis of `log_likelihood` (the keys
        of mapping data, `"data"` for a single data set)

    """

    parameter_names: list[str]
    chains: Array
    log_posterior: Array
    acceptance_rates: Array
    log_likelihood: Array
    data_set_names: list[str]

    def __repr__(self) -> str:
        """Return default representation."""
        return pformat(self)

    def samples(self) -> pd.DataFrame:
        """All samples, one row per (chain, draw)."""
        n_chains, n_samples, n_pars = self.chains.shape
        return pd.DataFrame(
            self.chains.reshape(n_chains * n_samples, n_pars),
            index=pd.MultiIndex.from_product(
                [range(n_chains), range(n_samples)], names=["chain", "draw"]
            ),
            columns=self.parameter_names,
        )

    def weights(self) -> pd.Series:
        """Equal weights summing to 1, indexed like the rows of `samples()`."""
        n_chains, n_samples = self.chains.shape[:2]
        return pd.Series(
            np.full(n_chains * n_samples, 1 / (n_chains * n_samples)),
            index=pd.MultiIndex.from_product(
                [range(n_chains), range(n_samples)], names=["chain", "draw"]
            ),
            name="weight",
        )

    def credible_intervals(self, level: float = 0.95) -> pd.DataFrame:
        """Equal-tailed credible intervals containing `level` of the posterior mass.

        Returns
        -------
        pd.DataFrame
            One row per parameter, with columns `lower`, `median` and `upper`

        """
        tail = (1 - level) / 2
        q = self.samples().quantile([tail, 0.5, 1 - tail]).T
        q.columns = pd.Index(["lower", "median", "upper"])
        return q

    def r_hat(self) -> pd.Series:
        """Rank-normalised split R-hat per parameter; below 1.01 suggests convergence."""
        return pd.Series(
            [_r_hat(self.chains[:, :, i]) for i in range(len(self.parameter_names))],
            index=self.parameter_names,
        )

    def ess(self) -> pd.Series:
        """Bulk effective sample size per parameter; at least 400 for reliable estimates."""
        return pd.Series(
            [_ess(self.chains[:, :, i]) for i in range(len(self.parameter_names))],
            index=self.parameter_names,
        )

    def plot_traces(self) -> FigAxs:
        """Plot the samples of every chain over the draws, one axes per parameter."""
        from mxlpy.plot import grid_layout  # noqa: PLC0415

        fig, axs = grid_layout(len(self.parameter_names), n_cols=1, col_width=8)
        for i, (name, ax) in enumerate(zip(self.parameter_names, axs, strict=False)):
            for chain in range(self.chains.shape[0]):
                ax.plot(self.chains[chain, :, i], lw=0.5, alpha=0.8)
            ax.set_ylabel(name)
        list(axs)[len(self.parameter_names) - 1].set_xlabel("draw")
        return fig, axs

    def plot_marginals(self, bins: int = 50) -> FigAxs:
        """Plot a histogram of the samples of all chains, one axes per parameter."""
        from mxlpy.plot import grid_layout  # noqa: PLC0415

        fig, axs = grid_layout(len(self.parameter_names), sharex=False)
        samples = self.samples()
        for name, ax in zip(self.parameter_names, axs, strict=False):
            ax.hist(samples[name], bins=bins, density=True)
            ax.set_xlabel(name)
        return fig, axs


###############################################################################
# Posterior
###############################################################################


@dataclass
class _Posterior:
    """Log posterior density in sampling space; picklable for parallel chains.

    The log-likelihood sums the normalised Gaussian log-likelihoods (with
    the noise model of each data set) of all data sets, each simulated in
    its own condition. Calls remember the log-likelihoods per data set of
    every evaluated point (`evaluated`), so that those of a chain's samples
    need no further simulations.
    """

    names: list[str]
    priors: list[Prior]
    log_scaled: NDArray[np.bool_]
    residuals: list[GradientResidual]
    sources: list[dict[str, str]]
    evaluated: dict[bytes, Array] = field(default_factory=dict, repr=False)

    def to_natural(self, z: Array) -> Array:
        theta = np.array(z, dtype=float)
        theta[..., self.log_scaled] = np.exp(theta[..., self.log_scaled])
        return theta

    def to_sampling(self, theta: Array) -> Array:
        z = np.array(theta, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z[..., self.log_scaled] = np.log(z[..., self.log_scaled])
        return z

    def log_prior(self, theta: Array) -> float:
        return float(
            sum(p.log_pdf(float(t)) for p, t in zip(self.priors, theta, strict=True))
        )

    def log_likelihoods(self, theta: Array) -> Array:
        """Normalised log-likelihood of every data set.

        -inf for a failed simulation or a NaN likelihood; +inf is kept (the
        log posterior rejects it, `fit.smc` fails on it).
        """
        values = dict(zip(self.names, theta.tolist(), strict=True))
        out = np.full(len(self.residuals), -np.inf)
        for i, (residual, sources) in enumerate(
            zip(self.residuals, self.sources, strict=True)
        ):
            pred = residual.prediction_vector(
                {k: values[v] for k, v in sources.items()}
            )
            # A prediction lacking data entries (or a failed simulation) is
            # impossible, rather than skipping those data
            if np.isfinite(pred).all():
                out[i] = cast("_BoundNoise", residual.noise).log_likelihood(pred)
        return np.where(np.isnan(out), -np.inf, out)

    def log_likelihood(self, theta: Array) -> float:
        return float(np.sum(self.log_likelihoods(theta)))

    def log_posterior(self, theta: Array) -> float:
        if not np.isfinite(lp := self.log_prior(theta)):
            return -np.inf
        total = lp + self.log_likelihood(theta)
        return total if np.isfinite(total) else -np.inf

    def __call__(self, z: Array) -> float:
        """Log posterior of the natural parameters, plus the log-transform's Jacobian."""
        _check_cancelled()
        z = np.asarray(z, dtype=float)
        theta = self.to_natural(z)
        if not np.isfinite(lp := self.log_prior(theta)):
            return -np.inf
        lls = self.log_likelihoods(theta)
        self.evaluated[z.tobytes()] = lls
        if not np.isfinite(lp := lp + float(np.sum(lls))):
            return -np.inf
        return lp + float(np.sum(z[self.log_scaled]))

    def sample_log_likelihoods(self, samples: Array) -> Array:
        """Log-likelihoods per data set of samples (rows), evaluated before if possible."""
        out = np.empty((len(samples), len(self.residuals)))
        for i, z in enumerate(np.asarray(samples, dtype=float)):
            lls = self.evaluated.get(z.tobytes())
            out[i] = self.log_likelihoods(self.to_natural(z)) if lls is None else lls
        return out


def _run_chain(
    inp: tuple[Array, np.random.SeedSequence],
    *,
    posterior: _Posterior,
    sampler: McmcSampler,
    n_samples: int,
) -> tuple[McmcChain, Array]:
    """One chain and the log-likelihoods per data set of its samples."""
    z0, seed = inp
    rng = np.random.default_rng(seed)
    posterior.evaluated.clear()
    # Spread the starts, so that R-hat can detect chains that don't mix
    start = z0
    for _ in range(_START_ATTEMPTS):
        candidate = z0 + _START_JITTER * rng.standard_normal(len(z0)) * np.where(
            posterior.log_scaled, 1.0, np.maximum(np.abs(z0), 1e-12)
        )
        if np.isfinite(posterior(candidate)):
            start = candidate
            break
    chain = sampler(posterior, start, n_samples, rng)
    log_likelihoods = posterior.sample_log_likelihoods(chain.samples)
    posterior.evaluated.clear()
    return chain, log_likelihoods


def _start_values(
    problem: _Problem, names: list[str], y0: Mapping[str, float] | None
) -> dict[str, float]:
    """Current values of the sampled names in the model and the conditions.

    A condition-specific name starts at the value of the parameter it
    renames, a variable at its value in `y0` (or the model).
    """
    model = problem.model
    current = dict(model.get_addressable_values())
    if not isinstance(model, SteadyStateModelBuilder):
        current |= dict(model.get_initial_conditions()) | dict(y0 or {})
    for part in problem.parts:
        current |= {v: current[k] for k, v in part.local.items() if k in current}
    return {k: float(current[k]) for k in names}


def _check_inputs(
    model: AnyModel, data: Data, noise: NoiseLike | None, y0: Mapping[str, float] | None
) -> None:
    conditions = as_conditions(data)
    if noise is None and (
        missing := [k for k, c in conditions.items() if c.noise is None]
    ):
        msg = f"MCMC needs a noise, or one for every fit.Condition (missing for {missing})"
        raise ValueError(msg)
    if isinstance(model, SteadyStateModelBuilder):
        return
    known = set(model.get_variable_names())
    for name, c in {"": None, **conditions}.items():
        values = y0 if c is None else c.y0
        if unknown := sorted(set(values or {}) - known):
            where = "y0" if c is None else f"y0 of {name!r}"
            msg = f"{where} has unknown variables {unknown}"
            raise ValueError(msg)


def _setup_posterior(
    model: AnyModel,
    data: Data,
    *,
    prior: Mapping[str, Prior],
    noise: NoiseLike | None,
    y0: dict[str, float] | None,
    protocol: pd.DataFrame | None,
    runner: Any | None,
    postprocess_fn: PostprocessFn | None,
) -> tuple[_Problem, _Posterior]:
    """The problem and posterior density of sampling the names of `prior` (raises)."""
    names = list(prior)
    _check_inputs(model, data, noise, y0)
    problem = setup_problem(
        model,
        data,
        dict.fromkeys(names, 1.0),
        loss_fn=None if noise is None else GaussianNll(noise),
        minimizer=None,
        y0=y0,
        protocol=protocol,
        runner=runner,
        bounds=None,
        prior=None,
        penalty=None,
        transform=None,
        postprocess_fn=postprocess_fn,
        standard_scale=False,
    )
    # `_settings` sets the first condition's values in the model it gets, so
    # it gets a copy: `problem.model` keeps the model's values (`_start_values`)
    parts, sources = problem._settings(deepcopy(problem.model), names, {})  # noqa: SLF001
    posterior = _Posterior(
        names=names,
        priors=list(prior.values()),
        log_scaled=np.array([p.positive_support for p in prior.values()]),
        residuals=[GradientResidual(fn, settings) for fn, settings in parts],
        sources=sources,
    )
    return problem, posterior


def mcmc(
    model: AnyModel,
    data: Data,
    *,
    prior: Mapping[str, Prior],
    noise: NoiseLike | None = None,
    n_samples: int = 1000,
    n_chains: int = 4,
    sampler: McmcSampler | None = None,
    x0: dict[str, float] | None = None,
    y0: dict[str, float] | None = None,
    protocol: pd.DataFrame | None = None,
    runner: Any | None = None,
    postprocess_fn: PostprocessFn | None = None,
    seed: int | None = None,
    parallel: bool = True,
    max_workers: int | None = None,
    timeout: float | None = None,
) -> Result[McmcResult]:
    """Sample the posterior of model parameters given one or several data sets.

    The log posterior is the Gaussian log-likelihood of the (unscaled) data
    under its known measurement noise, summed over all data sets, plus the
    log density of each parameter's prior. Like the fit functions, `data`
    determines what is simulated: a Series a steady state, a DataFrame
    (indexed by time) a time course, with `protocol` a protocol time course,
    and a mapping of names to data or `fit.Condition`s several data sets,
    each in its own condition (initial values, protocol, parameters and
    condition-specific names, see `fit.Condition`).

    Parameters
    ----------
    model
        Model whose parameters (or initial conditions) are sampled, which
        isn't modified
    data
        Experimental data, see above. Missing values (NaN) are ignored.
    prior
        Prior distribution of every sampled parameter, variable or
        condition-specific name, e.g. `{"k1": LogNormal(0, 1)}`. Its keys
        are the sampled names.
    noise
        Measurement noise of the data sets without one of their own
        (`fit.Condition(noise=)`): a `fit.Noise` (absolute and relative
        parts, detection limits) or the standard deviation (one for all
        data, a Series per column (time courses) or entry (steady states),
        or a DataFrame per data point)
    n_samples
        Number of samples per chain, after the sampler's warm-up
    n_chains
        Number of independent chains
    sampler
        MCMC sampler, defaults to `AdaptiveMetropolis()`
    x0
        Starting point of the chains, defaults to the model's current values
    y0
        Initial conditions of all data sets without their own
    protocol
        Protocol of all data sets without their own
    runner
        How the model is simulated, see `mxlpy.runners`
    postprocess_fn
        Applied to the simulation before it is compared with the data
    seed
        Seed of the random number generator
    parallel
        Whether to run the chains in parallel processes
    max_workers
        Maximum number of worker processes
    timeout
        Maximum time per chain in seconds, only with `parallel`; chains that
        don't finish in time are dropped

    Returns
    -------
    Result[McmcResult]
        Samples, log posterior and diagnostics of all chains

    Examples
    --------
        >>> res = fit.mcmc(
        ...     model,
        ...     {"wt": data_wt, "ko": fit.Condition(data_ko, parameters={"k2": 0.0})},
        ...     prior={"k1": LogNormal(0, 1)},
        ...     noise=0.1,
        ... ).unwrap_or_err()
        >>> res.credible_intervals()

    """
    if not prior:
        return Result(ValueError("prior is empty, so there is nothing to sample"))
    if unknown := set(x0 or {}) - set(prior):
        return Result(ValueError(f"x0 has entries without a prior: {sorted(unknown)}"))
    names = list(prior)
    try:
        problem, posterior = _setup_posterior(
            model,
            data,
            prior=prior,
            noise=noise,
            y0=y0,
            protocol=protocol,
            runner=runner,
            postprocess_fn=postprocess_fn,
        )
        theta0 = np.array(
            list((_start_values(problem, names, y0) | (x0 or {})).values()),
            dtype=float,
        )
        z0 = posterior.to_sampling(theta0)
        try:
            start_density = posterior(z0)
        except KeyError as e:
            msg = (
                f"Simulating the starting point failed with KeyError {e} (e.g. a "
                "data column the model doesn't output)"
            )
            raise ValueError(msg) from e
    except Exception as e:  # noqa: BLE001
        return Result(e)
    if not np.isfinite(start_density):
        msg = (
            "The log posterior at the starting point isn't finite: x0 is outside a "
            "prior's support (or on the boundary of a log-sampled one), the model "
            "can't be simulated there, or its output lacks data entries"
        )
        return Result(ValueError(msg))

    posterior.evaluated.clear()
    seeds = np.random.SeedSequence(seed).spawn(n_chains)
    runs = [
        run
        for _, run in sorted(
            parallelise(
                partial(
                    _run_chain,
                    posterior=posterior,
                    sampler=AdaptiveMetropolis() if sampler is None else sampler,
                    n_samples=n_samples,
                ),
                [(i, (z0, s)) for i, s in enumerate(seeds)],
                parallel=parallel,
                max_workers=max_workers,
                timeout=timeout,
                disable_tqdm=True,
            ),
            key=lambda x: x[0],
        )
    ]
    if not runs:
        return Result(TimeoutError("No chain finished within the timeout"))
    chains = [chain for chain, _ in runs]

    jacobian = np.array(
        [c.samples[:, posterior.log_scaled].sum(axis=1) for c in chains]
    )
    return Result(
        McmcResult(
            parameter_names=posterior.names,
            chains=np.array([posterior.to_natural(c.samples) for c in chains]),
            log_posterior=np.array([c.log_density for c in chains]) - jacobian,
            acceptance_rates=np.array([c.acceptance_rate for c in chains]),
            log_likelihood=np.array([lls for _, lls in runs]),
            data_set_names=[part.name for part in problem.parts],
        )
    )
