# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Bayesian posterior sampling (#120)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mxlpy import Model, Simulator, fit, fns, make_protocol
from mxlpy.distributions import (
    Beta,
    LogNormal,
    LogUniform,
    Normal,
    Skewnorm,
    Uniform,
)
from mxlpy.fit import AdaptiveMetropolis, McmcChain, McmcResult
from mxlpy.fit._mcmc import _ess, _Posterior, _r_hat

if TYPE_CHECKING:
    from collections.abc import Callable

mpl.use("Agg")

###############################################################################
# Priors
###############################################################################


@pytest.mark.parametrize(
    ("dist", "x", "expected", "positive"),
    [
        (Beta(2, 3), 0.3, stats.beta.logpdf(0.3, 2, 3), True),
        (Uniform(1, 3), 2.0, np.log(0.5), True),
        (Uniform(-1, 1), 0.0, np.log(0.5), False),
        (LogUniform(0.1, 10), 1.0, stats.loguniform.logpdf(1.0, 0.1, 10), True),
        (Normal(1, 2), 0.5, stats.norm.logpdf(0.5, 1, 2), False),
        (LogNormal(0, 1), 2.0, stats.lognorm.logpdf(2.0, 1), True),
        (Skewnorm(0, 1, 2), 0.1, stats.skewnorm.logpdf(0.1, 2), False),
    ],
)
def test_prior_log_pdf(dist, x: float, expected: float, positive: bool) -> None:  # noqa: ANN001, FBT001
    assert dist.log_pdf(x) == pytest.approx(expected)
    assert dist.positive_support is positive


def test_prior_log_pdf_outside_support() -> None:
    assert LogNormal(0, 1).log_pdf(-1.0) == -np.inf
    assert Uniform(1, 3).log_pdf(4.0) == -np.inf


###############################################################################
# Sampler
###############################################################################

_COV = np.array([[1.0, 0.8], [0.8, 2.0]])
_INV = np.linalg.inv(_COV)


def _gaussian(z: np.ndarray) -> float:
    return float(-0.5 * z @ _INV @ z)


def test_adaptive_metropolis_samples_target() -> None:
    chain = AdaptiveMetropolis(n_warmup=2000)(
        _gaussian, np.zeros(2), 20_000, np.random.default_rng(0)
    )
    assert chain.samples.shape == (20_000, 2)
    assert chain.samples.mean(axis=0) == pytest.approx([0, 0], abs=0.1)
    assert np.cov(chain.samples, rowvar=False) == pytest.approx(_COV, abs=0.15)
    # The optimal acceptance rate in 2D is ~0.35
    assert 0.2 < chain.acceptance_rate < 0.6


def test_adaptive_metropolis_recovers_from_tiny_initial_scale() -> None:
    chain = AdaptiveMetropolis(n_warmup=2000, initial_scale=1e-4)(
        _gaussian, np.zeros(2), 5000, np.random.default_rng(1)
    )
    assert np.cov(chain.samples, rowvar=False) == pytest.approx(_COV, abs=0.4)


def test_adaptive_metropolis_is_reproducible() -> None:
    a, b = (
        AdaptiveMetropolis()(_gaussian, np.zeros(2), 200, np.random.default_rng(3))
        for _ in range(2)
    )
    np.testing.assert_array_equal(a.samples, b.samples)


def test_adaptive_metropolis_initial_covariance_is_the_proposal() -> None:
    # Without warm-up, the proposal is the given covariance throughout
    chain = AdaptiveMetropolis(n_warmup=0, initial_covariance=2.38**2 / 2 * _COV)(
        _gaussian, np.zeros(2), 20_000, np.random.default_rng(0)
    )
    assert np.cov(chain.samples, rowvar=False) == pytest.approx(_COV, abs=0.15)
    assert 0.2 < chain.acceptance_rate < 0.5
    # A tiny proposal hardly ever gets rejected
    tiny = AdaptiveMetropolis(n_warmup=0, initial_covariance=1e-12 * np.eye(2))(
        _gaussian, np.zeros(2), 200, np.random.default_rng(0)
    )
    assert tiny.acceptance_rate > 0.99


def test_adaptive_metropolis_initial_covariance_fallbacks() -> None:
    # Not positive definite: a diagonal proposal of its variances
    chain = AdaptiveMetropolis(
        n_warmup=0, initial_covariance=np.array([[1.0, 2.0], [2.0, 0.0]])
    )(_gaussian, np.zeros(2), 50, np.random.default_rng(0))
    assert np.ptp(chain.samples[:, 1]) == 0.0
    assert np.ptp(chain.samples[:, 0]) > 0.0
    with pytest.raises(ValueError, match="shape"):
        AdaptiveMetropolis(initial_covariance=np.eye(3))(
            _gaussian, np.zeros(2), 5, np.random.default_rng(0)
        )
    with pytest.raises(ValueError, match="finite"):
        AdaptiveMetropolis(initial_covariance=np.full((2, 2), np.nan))(
            _gaussian, np.zeros(2), 5, np.random.default_rng(0)
        )


###############################################################################
# Diagnostics
###############################################################################


def test_diagnostics_of_independent_draws() -> None:
    draws = np.random.default_rng(0).normal(size=(4, 1000))
    assert _r_hat(draws) == pytest.approx(1.0, abs=0.01)
    assert _ess(draws) == pytest.approx(4000, rel=0.15)


def test_diagnostics_detect_unmixed_chains() -> None:
    draws = np.random.default_rng(0).normal(size=(4, 1000)) + np.arange(4)[:, None]
    assert _r_hat(draws) > 1.5


def test_ess_of_autocorrelated_draws_is_smaller() -> None:
    rng = np.random.default_rng(0)
    draws = np.zeros((4, 2000))
    for t in range(1, 2000):
        draws[:, t] = 0.9 * draws[:, t - 1] + rng.normal(size=4)
    # AR(1) with phi = 0.9: ESS ~ N (1 - phi) / (1 + phi)
    assert _ess(draws) == pytest.approx(8000 * 0.1 / 1.9, rel=0.3)


###############################################################################
# Posterior sampling
###############################################################################


def _model() -> Model:
    return (
        Model()
        .add_variable("x", 1.0)
        .add_parameters({"k_in": 1.0, "k_out": 0.5})
        .add_reaction("vin", fns.constant, args=["k_in"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "k_out"], stoichiometry={"x": -1}
        )
    )


def _data(sigma: float = 0.05) -> pd.DataFrame:
    truth = (
        Simulator(_model())
        .simulate_time_course(np.linspace(0, 10, 21))
        .get_result()
        .unwrap_or_err()
        .variables
    )
    return truth + np.random.default_rng(1).normal(0, sigma, truth.shape)


_PRIOR = {"k_in": LogNormal(0, 1), "k_out": LogNormal(0, 1)}


def _sample(**kwargs: object) -> McmcResult:
    settings: dict = {
        "data": _data(),
        "prior": _PRIOR,
        "noise": 0.05,
        "n_samples": 500,
        "n_chains": 2,
        "seed": 0,
        "parallel": False,
    } | kwargs
    return fit.mcmc(_model(), **settings).unwrap_or_err()


def test_time_course_recovers_parameters() -> None:
    res = _sample(n_chains=4, n_samples=600, parallel=True)
    assert res.chains.shape == (4, 600, 2)
    assert res.log_posterior.shape == (4, 600)
    ci = res.credible_intervals()
    assert (ci["lower"] < pd.Series({"k_in": 1.0, "k_out": 0.5})).all()
    assert (ci["upper"] > pd.Series({"k_in": 1.0, "k_out": 0.5})).all()
    assert (res.r_hat() < 1.1).all()
    assert (res.ess() > 100).all()


def test_seed_makes_samples_reproducible() -> None:
    first, again, other = (
        _sample(n_samples=50, seed=seed).chains for seed in (0, 0, 1)
    )
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_parallel_chains_match_sequential() -> None:
    np.testing.assert_array_equal(
        _sample(n_samples=100).chains, _sample(n_samples=100, parallel=True).chains
    )


def test_log_posterior_is_in_natural_units() -> None:
    res = _sample(n_samples=50, n_chains=1)
    theta = res.chains[0, -1]
    data = _data()
    pred = (
        Simulator(
            _model().update_parameters(
                dict(zip(res.parameter_names, theta, strict=True))
            )
        )
        .simulate_time_course(data.index)
        .get_result()
        .unwrap_or_err()
        .variables
    )
    log_lik = stats.norm.logpdf(data.to_numpy(), pred.to_numpy(), 0.05).sum()
    log_prior = sum(
        _PRIOR[k].log_pdf(v) for k, v in zip(res.parameter_names, theta, strict=True)
    )
    assert res.log_posterior[0, -1] == pytest.approx(log_lik + log_prior, rel=1e-4)


def test_linear_priors_can_be_negative() -> None:
    # Sampled linearly, a Normal prior must not be squeezed onto (0, inf)
    model = _model().add_parameter("offset", 0.0)
    res = fit.mcmc(
        model,
        data=_data(),
        prior={"offset": Normal(0, 1)},
        noise=0.05,
        n_samples=300,
        n_chains=1,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    assert (res.chains < 0).any()


def test_missing_data_is_ignored() -> None:
    data = _data()
    data.iloc[::2] = np.nan
    res = _sample(data=data, n_samples=200)
    assert np.isfinite(res.log_posterior).all()


def test_per_column_sigma() -> None:
    res = _sample(noise=pd.Series({"x": 0.05}), n_samples=50)
    np.testing.assert_allclose(res.chains, _sample(n_samples=50).chains)


def test_steady_state() -> None:
    # x* = k_in / k_out; with k_out fixed, k_in is identifiable
    res = fit.mcmc(
        _model(),
        data=pd.Series({"x": 2.0}),
        prior={"k_in": LogNormal(0, 1)},
        noise=0.1,
        n_samples=500,
        n_chains=2,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    assert res.credible_intervals().loc["k_in", "median"] == pytest.approx(1.0, abs=0.1)


def test_protocol_time_course() -> None:
    protocol = make_protocol([(5, {"k_in": 1.0}), (5, {"k_in": 2.0})])
    data = (
        Simulator(_model())
        .simulate_protocol_time_course(protocol, time_points=np.linspace(0, 10, 21))
        .get_result()
        .unwrap_or_err()
        .variables
    )
    res = fit.mcmc(
        _model(),
        data=data,
        protocol=protocol,
        prior={"k_out": LogNormal(0, 1)},
        noise=0.05,
        n_samples=300,
        n_chains=1,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    assert res.credible_intervals().loc["k_out", "median"] == pytest.approx(
        0.5, abs=0.05
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"prior": {}}, "prior is empty"),
        ({"x0": {"k_other": 1.0}}, "without a prior"),
        ({"prior": {"nope": LogNormal(0, 1)}}, "Unknown parameters or variables"),
        ({"x0": {"k_in": -1.0}}, "starting point isn't finite"),
        ({"noise": 0.0}, "sigma has to be positive"),
    ],
)
def test_invalid_input_is_an_err(kwargs: dict, match: str) -> None:
    settings: dict = {
        "data": _data(),
        "prior": _PRIOR,
        "noise": 0.05,
        "n_samples": 10,
        "n_chains": 1,
        "parallel": False,
    } | kwargs
    res = fit.mcmc(_model(), **settings)
    with pytest.raises(ValueError, match=match):
        res.unwrap_or_err()


def test_result_tables_and_plots() -> None:
    res = _sample(n_samples=100)
    samples = res.samples()
    assert samples.shape == (200, 2)
    assert list(samples.index.names) == ["chain", "draw"]
    assert list(res.credible_intervals(0.5).columns) == ["lower", "median", "upper"]
    fig, _ = res.plot_traces()
    assert fig is not None
    fig, _ = res.plot_marginals()
    assert fig is not None


def test_data_is_aligned_by_time_not_position() -> None:
    # Data without t = 0: the prediction has an extra row, matched by label
    res = _sample(data=_data().iloc[1:], n_samples=50)
    assert np.isfinite(res.log_posterior).all()


def test_protocol_data_between_protocol_steps() -> None:
    protocol = make_protocol([(5, {"k_in": 1.0}), (5, {"k_in": 2.0})])
    data = (
        Simulator(_model())
        .simulate_protocol_time_course(protocol, time_points=[1.0, 3.0, 7.0, 9.0])
        .get_result()
        .unwrap_or_err()
        .variables
    ).loc[[1.0, 3.0, 7.0, 9.0]]
    res = fit.mcmc(
        _model(),
        data=data,
        protocol=protocol,
        prior={"k_out": LogNormal(0, 1)},
        noise=0.05,
        n_samples=50,
        n_chains=1,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    assert np.isfinite(res.log_posterior).all()


@pytest.mark.parametrize(
    ("model_kwargs", "kwargs", "match"),
    [
        # Start on the boundary of a log-sampled prior: log(0) = -inf
        ({}, {"prior": {"k_in": Uniform(0, 2)}, "x0": {"k_in": 0.0}}, "isn't finite"),
        # A data column the model doesn't have
        ({"rename": {"x": "unknown"}}, {}, "data column the model doesn.t output"),
        # Per-point sigma for steady-state data
        ({"steady_state": True}, {"noise": pd.DataFrame({"x": [0.1]})}, "time course"),
    ],
)
def test_more_invalid_input_is_an_err(
    model_kwargs: dict, kwargs: dict, match: str
) -> None:
    data = _data()
    if (rename := model_kwargs.get("rename")) is not None:
        data = data.rename(columns=rename)
    settings: dict = {
        "prior": {"k_in": LogNormal(0, 1)},
        "noise": 0.05,
        "n_samples": 10,
        "n_chains": 1,
        "parallel": False,
    } | kwargs
    if model_kwargs.get("steady_state"):
        res = fit.mcmc(_model(), data=data.iloc[-1], **settings)
    else:
        res = fit.mcmc(_model(), data=data, **settings)
    with pytest.raises(ValueError, match=match):
        res.unwrap_or_err()


def test_y0_sets_the_default_start_of_sampled_variables() -> None:
    res = _sample(
        prior={"x": LogNormal(0, 1)},
        y0={"x": 5.0},
        n_samples=10,
        n_chains=1,
        sampler=AdaptiveMetropolis(n_warmup=0, initial_scale=1e-12),
    )
    assert res.chains[0, 0, 0] == pytest.approx(5.0, rel=0.5)


def test_linear_parameters_at_zero_do_not_warn() -> None:
    model = _model().add_parameter("offset", 0.0)
    with np.errstate(all="raise"):
        fit.mcmc(
            model,
            data=_data(),
            prior={"offset": Normal(0, 1)},
            noise=0.05,
            n_samples=5,
            n_chains=1,
            seed=0,
            parallel=False,
        ).unwrap_or_err()


def test_several_conditions_with_condition_specific_names() -> None:
    wt = _data()
    model_ko = _model().update_parameter("k_out", 1.5)
    ko = (
        Simulator(model_ko)
        .simulate_time_course(np.linspace(0, 10, 21))
        .get_result()
        .unwrap_or_err()
        .variables
    ) + np.random.default_rng(2).normal(0, 0.05, wt.shape)
    res = fit.mcmc(
        _model(),
        {"wt": wt, "ko": fit.Condition(ko, local={"k_out": "k_out_ko"}, noise=0.05)},
        prior=_PRIOR | {"k_out_ko": LogNormal(0, 1)},
        noise=0.05,
        n_samples=600,
        n_chains=2,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    medians = res.credible_intervals().loc[:, "median"]
    assert medians["k_out"] == pytest.approx(0.5, abs=0.1)
    assert medians["k_out_ko"] == pytest.approx(1.5, abs=0.3)


def test_several_conditions_need_a_noise() -> None:
    res = fit.mcmc(
        _model(),
        {"a": _data(), "b": _data()},
        prior=_PRIOR,
        n_samples=10,
        n_chains=1,
        parallel=False,
    )
    with pytest.raises(ValueError, match="MCMC needs a noise"):
        res.unwrap_or_err()


def test_several_conditions_in_parallel_and_y0_start() -> None:
    settings: dict = {
        "prior": _PRIOR,
        "noise": 0.05,
        "n_samples": 50,
        "n_chains": 2,
        "seed": 0,
    }
    data = {"a": _data(), "b": fit.Condition(_data(), parameters={"k_in": 1.0})}
    sequential = fit.mcmc(_model(), data, parallel=False, **settings).unwrap_or_err()
    parallel = fit.mcmc(_model(), data, parallel=True, **settings).unwrap_or_err()
    np.testing.assert_allclose(sequential.chains, parallel.chains)
    res = fit.mcmc(
        _model(),
        {"a": _data(), "b": _data()},
        prior={"x": LogNormal(0, 1)},
        noise=0.05,
        y0={"x": 3.0},
        n_samples=1,
        n_chains=1,
        sampler=AdaptiveMetropolis(n_warmup=0, initial_scale=1e-12),
        parallel=False,
        seed=0,
    ).unwrap_or_err()
    assert res.chains[0, 0, 0] == pytest.approx(3.0, rel=0.2)
    with pytest.raises(ValueError, match="unknown variables"):
        fit.mcmc(
            _model(), _data(), prior=_PRIOR, noise=0.05, y0={"nope": 1.0}
        ).unwrap_or_err()


###############################################################################
# Log-likelihoods per data set and the Posterior protocol
###############################################################################


def _log_prior(res: McmcResult) -> np.ndarray:
    return np.sum(
        [
            np.vectorize(_PRIOR[k].log_pdf)(res.chains[..., i])
            for i, k in enumerate(res.parameter_names)
        ],
        axis=0,
    )


def test_log_likelihood_of_a_single_data_set() -> None:
    res = _sample(n_samples=50)
    assert res.data_set_names == ["data"]
    assert res.log_likelihood.shape == (2, 50, 1)
    np.testing.assert_allclose(
        res.log_likelihood.sum(axis=-1) + _log_prior(res), res.log_posterior, rtol=1e-12
    )


@pytest.mark.parametrize("parallel", [False, True])
def test_log_likelihood_per_data_set(parallel: bool) -> None:  # noqa: FBT001
    data = {"a": _data(), "b": fit.Condition(_data(0.1), parameters={"k_in": 1.2})}
    res = fit.mcmc(
        _model(),
        data,
        prior=_PRIOR,
        noise=0.05,
        n_samples=60,
        n_chains=2,
        seed=0,
        parallel=parallel,
    ).unwrap_or_err()
    assert res.data_set_names == ["a", "b"]
    assert res.log_likelihood.shape == (2, 60, 2)
    np.testing.assert_allclose(
        res.log_likelihood.sum(axis=-1) + _log_prior(res), res.log_posterior, rtol=1e-12
    )
    # the data sets differ, so do their log-likelihoods
    assert not np.allclose(res.log_likelihood[..., 0], res.log_likelihood[..., 1])
    # a rejected proposal repeats the current state and its log-likelihoods
    repeated = np.all(res.chains[:, 1:] == res.chains[:, :-1], axis=-1)
    assert repeated.any()
    np.testing.assert_array_equal(
        res.log_likelihood[:, 1:][repeated], res.log_likelihood[:, :-1][repeated]
    )


def test_log_likelihoods_need_no_extra_simulations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"density": 0, "likelihood": 0}
    density, likelihoods = _Posterior.__call__, _Posterior.log_likelihoods

    def count_density(self: _Posterior, z: np.ndarray) -> float:
        calls["density"] += 1
        return density(self, z)

    def count_likelihoods(self: _Posterior, theta: np.ndarray) -> np.ndarray:
        calls["likelihood"] += 1
        return likelihoods(self, theta)

    monkeypatch.setattr(_Posterior, "__call__", count_density)
    monkeypatch.setattr(_Posterior, "log_likelihoods", count_likelihoods)
    res = _sample(n_samples=30, n_chains=1)
    assert res.log_likelihood.shape == (1, 30, 1)
    # every density evaluation (finite priors) simulates once, nothing more
    assert calls["likelihood"] == calls["density"]


def test_log_likelihood_with_a_custom_sampler() -> None:
    def resample_start(
        log_density: Callable[[np.ndarray], float],
        z0: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,  # noqa: ARG001
    ) -> McmcChain:
        lp = log_density(z0)
        # a sample the sampler never evaluated is evaluated afterwards
        samples = np.array([z0 if i % 2 else z0 + 0.01 for i in range(n_samples)])
        return McmcChain(samples, np.full(n_samples, lp), 0.0)

    res = _sample(n_samples=4, n_chains=1, sampler=resample_start)
    np.testing.assert_allclose(
        res.log_likelihood[0, 1::2], np.broadcast_to(res.log_likelihood[0, 1], (2, 1))
    )
    assert not np.allclose(res.log_likelihood[0, 0], res.log_likelihood[0, 1])


def test_weights_are_equal_and_match_samples() -> None:
    res = _sample(n_samples=20)
    posterior: fit.Posterior = res
    weights = posterior.weights()
    assert weights.index.equals(posterior.samples().index)
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(weights, 1 / 40)
