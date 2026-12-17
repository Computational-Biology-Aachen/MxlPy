# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Tempered SMC with evidence (#265)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mxlpy import SteadyStateModelBuilder, fit, fns, select
from mxlpy.distributions import LogNormal, Normal
from mxlpy.fit import AdaptiveMetropolis, SmcResult
from mxlpy.fit._mcmc import _Posterior
from mxlpy.fit._smc import (
    _log_evidence_se,
    _n_steps,
    _next_temperature,
    _resample,
    _Setup,
    _start,
    _temper_weights,
)

###############################################################################
# Conjugate Gaussian: d = k, k ~ N(MU, S²), y ~ N(k, SIGMA²)
###############################################################################

MU, S, SIGMA = 1.0, 1.0, 0.3


def _model() -> SteadyStateModelBuilder:
    return (
        SteadyStateModelBuilder()
        .add_parameter("k", 1.0)
        .add_derived("d", fn=fns.constant, args=["k"])
    )


def _smc(y: float = 1.5, **kwargs: object) -> SmcResult:
    settings: dict = {
        "prior": {"k": Normal(MU, S)},
        "noise": SIGMA,
        "n_particles": 400,
        "seed": 0,
        "parallel": False,
    } | kwargs
    return fit.smc(_model(), pd.Series({"d": y}), **settings).unwrap_or_err()


def _posterior_of(ys: list[float]) -> tuple[float, float]:
    var = 1 / (1 / S**2 + len(ys) / SIGMA**2)
    return var * (MU / S**2 + sum(ys) / SIGMA**2), var


def test_evidence_and_posterior_of_a_conjugate_gaussian() -> None:
    res = _smc()
    analytic = stats.norm.logpdf(1.5, MU, np.hypot(S, SIGMA))
    assert res.log_evidence == pytest.approx(
        analytic, abs=max(4 * res.log_evidence_se, 0.05)
    )
    assert 0 < res.log_evidence_se < 0.2
    mean, var = _posterior_of([1.5])
    k = res.samples()["k"].to_numpy()
    assert float(np.mean(k)) == pytest.approx(mean, abs=0.05)
    assert float(np.std(k, ddof=1)) == pytest.approx(np.sqrt(var), rel=0.15)
    ci = res.credible_intervals()
    assert list(ci.columns) == ["lower", "median", "upper"]
    assert ci.loc["k", "lower"] == pytest.approx(mean - 1.96 * np.sqrt(var), abs=0.1)
    assert ci.loc["k", "upper"] == pytest.approx(mean + 1.96 * np.sqrt(var), abs=0.1)


def test_result_is_an_equally_weighted_posterior() -> None:
    res = _smc(n_particles=50)
    posterior: fit.Posterior = res
    assert posterior.samples().shape == (50, 1)
    assert list(posterior.samples().columns) == ["k"]
    w = posterior.weights()
    assert w.index.equals(posterior.samples().index)
    assert w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(w, 1 / 50)
    np.testing.assert_allclose(res.log_weights, -np.log(50))
    # Stage 0 is the start; every stage reached a higher temperature, the last 1
    temps = res.temperatures.loc[0]
    assert temps.iloc[0] == 0.0
    assert temps.iloc[-1] == 1.0
    assert (np.diff(temps) > 0).all()
    assert res.temperatures.index.names == ["round", "stage"]
    assert res.stage_ess.index.equals(res.temperatures.index)
    assert res.stage_ess.iloc[0] == 50
    assert res.predictive.empty
    assert "k" in repr(res)


def test_censored_data_evidence_is_normalised() -> None:
    # A measurement at the detection limit L only says d <= L: the evidence is
    # P(k + noise <= L) = Φ((L - MU) / sqrt(S² + SIGMA²))
    limit = 0.5
    res = fit.smc(
        _model(),
        pd.Series({"d": limit}),
        prior={"k": Normal(MU, S)},
        noise=fit.Noise(SIGMA, lower_limit=limit),
        n_particles=400,
        seed=1,
        parallel=False,
    ).unwrap_or_err()
    analytic = stats.norm.logcdf(limit, MU, np.hypot(S, SIGMA))
    assert res.log_evidence == pytest.approx(
        analytic, abs=max(4 * res.log_evidence_se, 0.05)
    )


def test_log_sampled_prior_evidence() -> None:
    # k ~ LogNormal, sampled as log k: the evidence needs no Jacobian, the moves do
    res = _smc(prior={"k": LogNormal(0.0, 0.5)}, n_particles=400)
    grid = np.linspace(1e-4, 6, 200_001)
    density = stats.lognorm.pdf(grid, 0.5) * stats.norm.pdf(1.5, grid, SIGMA)
    analytic = np.log(np.trapezoid(density, grid))
    assert res.log_evidence == pytest.approx(
        analytic, abs=max(4 * res.log_evidence_se, 0.05)
    )
    assert (res.particles > 0).all()


def test_update_adds_the_predictive_likelihood() -> None:
    first = _smc(y=1.5, n_particles=400)
    updated = first.update(fit.Condition(pd.Series({"d": 1.2}))).unwrap_or_err()
    # p(y2 | y1) = N(y2; posterior mean, posterior var + SIGMA²)
    mean, var = _posterior_of([1.5])
    predictive = stats.norm.logpdf(1.2, mean, np.sqrt(var + SIGMA**2))
    tol = max(4 * updated.log_evidence_se, 0.05)
    assert updated.predictive.loc[1] == pytest.approx(predictive, abs=tol)
    assert updated.log_evidence == pytest.approx(
        first.log_evidence + updated.predictive.loc[1]
    )
    joint = stats.multivariate_normal.logpdf(
        [1.5, 1.2],
        [MU, MU],
        S**2 + SIGMA**2 * np.eye(2),  # pyright: ignore[reportArgumentType]
    )
    assert updated.log_evidence == pytest.approx(joint, abs=tol)
    mean2, var2 = _posterior_of([1.5, 1.2])
    assert float(np.mean(updated.samples()["k"].to_numpy())) == pytest.approx(
        mean2, abs=0.05
    )
    assert float(np.std(updated.samples()["k"].to_numpy(), ddof=1)) == pytest.approx(
        np.sqrt(var2), rel=0.15
    )
    assert updated.temperatures.index.get_level_values("round").unique().tolist() == [
        0,
        1,
    ]
    assert updated.temperatures.loc[1].iloc[-1] == 1.0
    assert updated.predictive.index.name == "round"
    assert list(updated._setup.conditions) == ["data", "update1_1"]
    # The original result is unchanged
    assert first.predictive.empty
    assert first.temperatures.index.get_level_values("round").unique().tolist() == [0]
    assert len(first._posterior.residuals) == 1
    # Updates chain, names continue by round
    again = updated.update([fit.Condition(pd.Series({"d": 1.4}))]).unwrap_or_err()
    assert list(again.predictive.index) == [1, 2]
    assert list(again._setup.conditions)[-1] == "update2_1"


def test_update_rejects_invalid_conditions() -> None:
    res = _smc(n_particles=20)
    assert isinstance(res.update([]).value, ValueError)
    unknown = res.update(fit.Condition(pd.Series({"d": 1.0}), local={"k": "k_new"}))
    assert isinstance(unknown.value, ValueError)
    missing_noise = fit.smc(
        _model(),
        {"a": fit.Condition(pd.Series({"d": 1.5}), noise=SIGMA)},
        prior={"k": Normal(MU, S)},
        n_particles=20,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    assert isinstance(
        missing_noise.update(fit.Condition(pd.Series({"d": 1.0}))).value, ValueError
    )


def test_seed_parallel_and_pickle() -> None:
    a = _smc(n_particles=40, seed=3)
    b = _smc(n_particles=40, seed=3)
    np.testing.assert_array_equal(a.particles, b.particles)
    assert a.log_evidence == b.log_evidence
    # Each particle has its own generator: independent of processes and chunks
    c = _smc(n_particles=40, seed=3, parallel=True, max_workers=2)
    np.testing.assert_array_equal(a.particles, c.particles)
    assert a.log_evidence == c.log_evidence
    restored = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(restored.particles, a.particles)
    condition = fit.Condition(pd.Series({"d": 1.2}))
    np.testing.assert_array_equal(
        restored.update(condition).unwrap_or_err().particles,
        a.update(condition).unwrap_or_err().particles,
    )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"prior": {}}, "prior is empty"),
        ({"n_particles": 1}, "at least 2 particles"),
        ({"noise": None}, "needs a noise"),
    ],
)
def test_invalid_input_is_an_err(kwargs: dict, error: str) -> None:
    settings: dict = {"prior": {"k": Normal(MU, S)}, "noise": SIGMA, "parallel": False}
    res = fit.smc(_model(), pd.Series({"d": 1.0}), **(settings | kwargs))
    assert isinstance(res.value, ValueError)
    assert error in str(res.value)


def test_prior_without_sample_is_an_err() -> None:
    class Flat:
        positive_support = False

        def log_pdf(self, x: float) -> float:  # noqa: ARG002
            return 0.0

    res = fit.smc(
        _model(),
        pd.Series({"d": 1.0}),
        prior={"k": Flat()},
        noise=SIGMA,
        parallel=False,
    )
    assert isinstance(res.value, ValueError)
    assert "['k']" in str(res.value)


###############################################################################
# Numerics, on a posterior with an analytic likelihood (fast)
###############################################################################

_Y = np.array([0.7, -0.4])
_SQRT_2PI = np.sqrt(2 * np.pi)


@dataclass
class _Gaussian(_Posterior):
    """y ~ N(θ, sigma²) for 2 parameters; with `cut`, likelihood 0 for θ_0 < 0."""

    sigma: float = 0.1
    cut: bool = False

    def log_likelihoods(self, theta: np.ndarray) -> np.ndarray:
        if self.cut and theta[0] < 0:
            return np.array([-np.inf])
        # Not scipy's logpdf: with ~10 000 calls per run it took half the time
        z = (_Y - theta) / self.sigma
        return np.array([-0.5 * z @ z - len(z) * np.log(self.sigma * _SQRT_2PI)])


def _fake(**kwargs: object) -> _Gaussian:
    return _Gaussian(
        names=["a", "b"],
        priors=[Normal(0, 1), Normal(0, 1)],
        log_scaled=np.array([False, False]),
        residuals=[None],  # type: ignore[list-item]
        sources=[{}],
        **kwargs,  # type: ignore[arg-type]
    )


def _run(posterior: _Posterior, n: int, seed: int) -> tuple[float, float]:
    setup = _Setup(
        model=None,  # type: ignore[arg-type]
        conditions={},
        prior={},
        noise=None,
        y0=None,
        protocol=None,
        runner=None,
        postprocess_fn=None,
        entropy=np.random.SeedSequence(seed).entropy,  # type: ignore[arg-type]
        parallel=False,
        max_workers=None,
        timeout=None,
    )
    run = _start(posterior, n, sampler=AdaptiveMetropolis(), setup=setup)
    c = run.cloud
    return run.log_evidence, _log_evidence_se(
        c.last_weights, c.last_eves, c.n_weightings
    )


def test_evidence_standard_error_matches_the_spread_over_seeds() -> None:
    # Lee & Whiteley: the single-run SE estimates the spread of log Z over runs.
    # Measured on 2026-12-17 with 600 seeds: spread 0.227, mean SE 0.234. Over its
    # 20 disjoint ranges of 30 seeds, the ratio below is 0.84 to 1.40 and the
    # bias at most 0.73 of its tolerance (150 particles: 0.84 to 1.48, 0.89).
    posterior = _fake()
    analytic = stats.norm.logpdf(_Y, 0, np.sqrt(1 + 0.1**2)).sum()
    runs = np.array([_run(posterior, 75, seed) for seed in range(30)])
    log_z, se = runs[:, 0], runs[:, 1]
    spread = log_z.std(ddof=1)
    assert 0.6 < se.mean() / spread < 1.6
    assert abs(log_z.mean() - analytic) < 3 * spread / np.sqrt(len(log_z)) + 0.02


def test_failed_likelihoods_count_as_zero_evidence() -> None:
    # Half the prior mass has likelihood 0: Z = N(y; 0, 1 + σ²) Φ(m / s) for a,
    # with the posterior mean m and sd s of a
    log_z, se = _run(_fake(cut=True, sigma=0.3), 400, 0)
    var = 1 / (1 + 1 / 0.3**2)
    m = var * _Y[0] / 0.3**2
    analytic = stats.norm.logpdf(_Y, 0, np.sqrt(1 + 0.3**2)).sum() + stats.norm.logcdf(
        m / np.sqrt(var)
    )
    assert log_z == pytest.approx(analytic, abs=max(4 * se, 0.05))


def test_infinite_likelihood_fails_the_run() -> None:
    @dataclass
    class Degenerate(_Gaussian):
        def log_likelihoods(self, theta: np.ndarray) -> np.ndarray:
            return np.array([np.inf if theta[0] > 0 else 0.0])

    posterior = Degenerate(
        names=["a", "b"],
        priors=[Normal(0, 1), Normal(0, 1)],
        log_scaled=np.array([False, False]),
        residuals=[None],  # type: ignore[list-item]
        sources=[{}],
    )
    with pytest.raises(ValueError, match="infinite likelihood"):
        _run(posterior, 20, 0)


def test_posterior_keeps_infinite_log_likelihoods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _Posterior maps only NaN to -inf, so fit.smc sees +inf (and fails)
    post = _smc(n_particles=20)._posterior
    noise_type: Any = type(post.residuals[0].noise)
    monkeypatch.setattr(noise_type, "log_likelihood", lambda *_: np.inf)
    assert post.log_likelihoods(np.array([1.0]))[0] == np.inf
    assert post(np.array([1.0])) == -np.inf
    monkeypatch.setattr(noise_type, "log_likelihood", lambda *_: np.nan)
    assert post.log_likelihoods(np.array([1.0]))[0] == -np.inf


def test_credible_intervals_match_unweighted_quantiles() -> None:
    res = _smc(n_particles=30)
    q = res.samples().quantile([0.025, 0.5, 0.975]).T
    np.testing.assert_allclose(res.credible_intervals().to_numpy(), q.to_numpy())


def test_few_finite_likelihoods_warn() -> None:
    @dataclass
    class Rare(_Gaussian):
        def log_likelihoods(self, theta: np.ndarray) -> np.ndarray:
            if theta[0] < 1.5:  # ~7 % of the prior
                return np.array([-np.inf])
            return np.array([0.0])

    posterior = Rare(
        names=["a", "b"],
        priors=[Normal(0, 1), Normal(0, 1)],
        log_scaled=np.array([False, False]),
        residuals=[None],  # type: ignore[list-item]
        sources=[{}],
    )
    with pytest.warns(RuntimeWarning, match="finite likelihood"):
        log_z, _ = _run(posterior, 200, 0)
    assert log_z == pytest.approx(stats.norm.logsf(1.5), abs=0.4)


def test_next_temperature() -> None:
    ll = np.random.default_rng(0).normal(-50, 10, 1000)

    def ess(step: float) -> float:
        w = np.exp(step * (ll - ll.max()))
        return w.sum() ** 2 / (w**2).sum()

    beta = _next_temperature(ll, 0.0)
    assert 0 < beta < 1
    assert ess(beta) == pytest.approx(500, rel=1e-6)
    # From beta = 0.5, the remaining step
    nxt = _next_temperature(ll, 0.5)
    assert nxt == 1.0 or ess(nxt - 0.5) == pytest.approx(500, rel=1e-6)
    # A flat likelihood jumps to 1
    assert _next_temperature(np.zeros(10), 0.3) == 1.0
    # Failed particles don't count towards the target, NaN counts as failed
    failed = np.concatenate([ll, np.full(1000, -np.inf), [np.nan]])
    assert _next_temperature(failed, 0.0) == pytest.approx(beta)
    with pytest.raises(ValueError, match="infinite likelihood"):
        _next_temperature(np.array([0.0, np.inf]), 0.0)
    with pytest.raises(RuntimeError, match="stalled"):
        _next_temperature(np.array([0.0, -1e300, -1e300]), 0.0)


def test_temper_weights_and_resampling() -> None:
    ll = np.array([-1.0, -np.inf, -3.0])
    np.testing.assert_allclose(_temper_weights(ll, 0.0, 0.5), [-0.5, -np.inf, -1.5])
    # β = 0: zero weights of failed particles stay -inf, never 0 * -inf = NaN
    assert not np.isnan(_temper_weights(ll, 0.0, 0.0)).any()
    idx = _resample(np.array([0.0, 0.25, 0.75]), np.random.default_rng(0))
    assert len(idx) == 3
    assert 0 not in idx
    counts = np.bincount(
        _resample(np.full(4, 0.25), np.random.default_rng(1)), minlength=4
    )
    assert counts.sum() == 4


def test_n_steps() -> None:
    assert _n_steps(0.0) == 30
    assert _n_steps(1.0) == 2
    assert _n_steps(0.5) == 7  # ceil(log 0.01 / log 0.5)
    assert _n_steps(0.01) == 30


def test_log_evidence_se() -> None:
    n = 4
    # Equal weights and distinct ancestors after one weighting: V = 1 - 4/3 (1 - 1/4) = 0
    assert _log_evidence_se(np.full(n, 0.25), np.arange(n), 1) == 0.0
    # Two lineages of equal mass after two weightings: V = 1 - (4/3)² / 2
    two = _log_evidence_se(np.full(n, 0.25), np.array([0, 0, 1, 1]), 2)
    assert two == pytest.approx(np.sqrt(1 - 16 / 9 / 2))
    # Negative estimates (here 1 - (4/3)² 3/4) are clipped at 0
    assert _log_evidence_se(np.full(n, 0.25), np.arange(n), 2) == 0.0
    # Uneven lineages: V = 1 - 4/3 (1 - (0.9² + 0.1²))
    w = np.array([0.45, 0.45, 0.05, 0.05])
    expected = np.sqrt(1 - 4 / 3 * (1 - 0.9**2 - 0.1**2))
    assert _log_evidence_se(w, np.array([0, 0, 1, 1]), 1) == pytest.approx(expected)
    # A single lineage left
    assert np.isnan(_log_evidence_se(np.full(n, 0.25), np.zeros(n, dtype=int), 3))


###############################################################################
# Model probabilities
###############################################################################


def test_posterior_probabilities() -> None:
    near = _smc(n_particles=200)
    far = _smc(n_particles=200, prior={"k": Normal(5.0, 1.0)})
    p = select.posterior_probabilities({"near": near, "far": far})
    assert list(p.index) == ["near", "far"]
    assert p.sum() == pytest.approx(1.0)
    log_bf = select.log_bayes_factor(near, far)
    assert log_bf == pytest.approx(near.log_evidence - far.log_evidence)
    assert p.to_dict()["near"] == pytest.approx(1 / (1 + np.exp(-log_bf)))
    # The prior shifts the odds by its ratio
    weighted = select.posterior_probabilities(
        {"near": near, "far": far}, model_prior={"near": 1.0, "far": 3.0}
    )
    assert np.log(weighted["near"] / weighted["far"]) == pytest.approx(
        log_bf - np.log(3)
    )
    # Zero evidence -> probability 0
    impossible = replace(far, log_evidence=-np.inf)
    p = select.posterior_probabilities({"near": near, "impossible": impossible})
    assert p.to_dict() == {"near": 1.0, "impossible": 0.0}


def test_posterior_probabilities_errors() -> None:
    a = _smc(n_particles=20)
    b = _smc(n_particles=20, seed=1)
    with pytest.raises(ValueError, match="at least one"):
        select.posterior_probabilities({})
    with pytest.raises(ValueError, match="model_prior has"):
        select.posterior_probabilities({"a": a, "b": b}, model_prior={"a": 1.0})
    with pytest.raises(ValueError, match="positive"):
        select.posterior_probabilities(
            {"a": a, "b": b}, model_prior={"a": 1.0, "b": 0.0}
        )
    with pytest.raises(ValueError, match="finite evidence"):
        select.posterior_probabilities({"a": replace(a, log_evidence=-np.inf)})
    with pytest.raises(ValueError, match="NaN"):
        select.posterior_probabilities({"a": replace(a, log_evidence=np.nan)})
    other = _smc(y=2.0, n_particles=20)
    with pytest.raises(ValueError, match="different data"):
        select.posterior_probabilities({"a": a, "other": other})
    with pytest.raises(ValueError, match="different data"):
        select.log_bayes_factor(a, other)
    updated = a.update(fit.Condition(pd.Series({"d": 1.0}))).unwrap_or_err()
    with pytest.raises(ValueError, match="different data"):
        select.log_bayes_factor(a, updated)
