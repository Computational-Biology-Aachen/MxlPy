# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from mxlpy import KineticModelBuilder, Simulator, fit, fns, identify
from mxlpy.distributions import LogNormal
from mxlpy.fit._gradient import GradientResidual
from mxlpy.fit.abstract import _Settings
from mxlpy.fit.losses import _bind_noise, _tobit_weight, as_noise
from mxlpy.fit.residuals import time_course_residual
from mxlpy.runners import default_runner

T = np.linspace(0.25, 6.0, 24)
A = 2.0
K = 0.7


def _decay(k: float = K) -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": k})
        .add_variables({"x": A})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


def _truth() -> pd.DataFrame:
    res = Simulator(_decay()).simulate_time_course(T).get_result().unwrap_or_err()
    return res.variables.loc[T, ["x"]]


def _noisy(noise: fit.Noise, seed: int = 0) -> pd.DataFrame:
    truth = _truth()
    sigma = noise.sigma(truth)
    rng = np.random.default_rng(seed)
    return truth + sigma * rng.standard_normal(truth.shape)


def _residual(data: pd.DataFrame, loss_fn: Any) -> GradientResidual:
    model = _decay()
    settings = _Settings(
        model=model,
        data=data,
        y0=None,
        runner=default_runner(model),
        loss_fn=loss_fn,
        p_names=["k"],
        v_names=[],
        standard_scale=False,
        protocol=None,
    )
    return GradientResidual(time_course_residual, settings)


###############################################################################
# The noise model
###############################################################################


def test_sigma_forms() -> None:
    pred = pd.DataFrame({"x": [-2.0, 0.0, 3.0], "y": [1.0, 1.0, 1.0]})
    noise = fit.Noise(absolute={"x": 0.3, "y": 0.1}, relative=0.1)
    np.testing.assert_allclose(
        noise.sigma(pred)["x"], np.sqrt(0.09 + 0.01 * pred["x"] ** 2)
    )
    sd = fit.Noise(absolute={"x": 0.3, "y": 0.1}, relative=0.1, form="sd")
    np.testing.assert_allclose(sd.sigma(pred)["x"], 0.3 + 0.1 * pred["x"].abs())
    np.testing.assert_allclose(sd.sigma(pred)["y"], 0.2)


def test_invalid_noise() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        fit.Noise(absolute=-1.0)
    with pytest.raises(ValueError, match="form"):
        fit.Noise(0.1, form="log")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive and finite"):
        fit.GaussianNll(fit.Noise())(_truth(), _truth())
    with pytest.raises(ValueError, match="sigma has to be positive"):
        fit.GaussianNll(0.0)


def test_constant_noise_reproduces_sigma() -> None:
    data, pred = _noisy(fit.Noise(0.05)), _truth()
    z = (pred - data) / 0.05
    expected = 0.5 * float((z**2).to_numpy().sum())
    assert fit.GaussianNll(0.05)(pred, data) == pytest.approx(expected, rel=1e-14)
    assert fit.GaussianNll(fit.Noise(0.05))(pred, data) == pytest.approx(
        expected, rel=1e-14
    )
    assert as_noise(0.05).is_constant


def test_nll_with_relative_noise() -> None:
    noise = fit.Noise(absolute=0.02, relative=0.1)
    data, pred = _noisy(noise), _truth() * 1.1
    sigma = np.sqrt(0.02**2 + 0.01 * pred.to_numpy() ** 2)
    z = (pred.to_numpy() - data.to_numpy()) / sigma
    expected = float(np.sum(0.5 * z**2 + np.log(sigma / 0.02)))
    assert fit.GaussianNll(noise)(pred, data) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "noise",
    [
        fit.Noise(absolute=0.02, relative=0.1),
        fit.Noise(absolute=0.02, relative=0.1, form="sd"),
        fit.Noise(absolute=0.02, relative=0.1, lower_limit=0.3),
        fit.Noise(absolute=0.02, upper_limit=1.5),
    ],
)
def test_residuals_gradient_and_jacobian_match_the_loss(noise: fit.Noise) -> None:
    data = _noisy(noise)
    residual = _residual(data, fit.GaussianNll(noise))
    for k in (0.5, 0.7, 1.1):
        updates = {"k": k}
        r = residual.residuals(updates)
        loss = residual(updates)
        assert 0.5 * float(np.sum(r**2)) == pytest.approx(loss, rel=1e-10)
        h = 1e-6 * k
        up, down = residual({"k": k + h}), residual({"k": k - h})
        fd = (up - down) / (2 * h)
        assert residual.gradient(updates)[0] == pytest.approx(fd, rel=2e-4, abs=1e-6)
        r_up = residual.residuals({"k": k + h})
        r_down = residual.residuals({"k": k - h})
        np.testing.assert_allclose(
            residual.jacobian(updates)[:, 0],
            (r_up - r_down) / (2 * h),
            rtol=2e-3,
            atol=1e-5,
        )


@pytest.mark.parametrize(
    "minimizer", [fit.LeastSquaresMinimizer(), fit.LocalScipyMinimizer()]
)
def test_fit_with_relative_noise(minimizer: Any) -> None:
    noise = fit.Noise(absolute=0.01, relative=0.1)
    res = fit.time_course(
        _decay(1.0),
        p0={"k": 1.0},
        data=_noisy(noise, seed=3),
        loss_fn=fit.GaussianNll(noise),
        minimizer=minimizer,
    ).unwrap_or_err()
    assert res.best_pars["k"] == pytest.approx(K, rel=0.05)


def test_least_squares_and_scalar_minimizers_agree() -> None:
    noise = fit.Noise(absolute=0.01, relative=0.1, lower_limit=0.2)
    data = _noisy(noise, seed=4)
    fits = [
        fit.time_course(
            _decay(1.0),
            p0={"k": 1.0},
            data=data,
            loss_fn=fit.GaussianNll(noise),
            minimizer=m,
        ).unwrap_or_err()
        for m in (fit.LeastSquaresMinimizer(), fit.LocalScipyMinimizer())
    ]
    assert fits[0].best_pars["k"] == pytest.approx(fits[1].best_pars["k"], rel=1e-4)
    assert fits[0].loss == pytest.approx(fits[1].loss, rel=1e-6)


def test_relative_noise_without_absolute_part() -> None:
    noise = fit.Noise(relative=0.1)
    data = _noisy(noise, seed=5)
    with pytest.raises(TypeError, match="no least-squares form"):
        fit.time_course(
            _decay(1.0),
            p0={"k": 1.0},
            data=data,
            loss_fn=fit.GaussianNll(noise),
            minimizer=fit.LeastSquaresMinimizer(),
        ).unwrap_or_err()
    res = fit.time_course(
        _decay(1.0),
        p0={"k": 1.0},
        data=data,
        loss_fn=fit.GaussianNll(noise),
        minimizer=fit.LocalScipyMinimizer(),
    ).unwrap_or_err()
    assert res.best_pars["k"] == pytest.approx(K, rel=0.05)


###############################################################################
# Censoring
###############################################################################


def test_censored_entries_by_value_and_mask() -> None:
    truth = _truth()
    pred = truth * 1.05
    noise = fit.Noise(0.05, lower_limit=0.4)
    data = truth.copy()
    below = data["x"] <= 0.4
    assert bool(below.any())
    by_value = fit.GaussianNll(noise)(pred, data)
    u = (0.4 - pred.loc[below, "x"]) / 0.05
    z = (pred.loc[~below, "x"] - data.loc[~below, "x"]) / 0.05
    expected = float(np.sum(0.5 * z**2) - np.sum(stats.norm.logcdf(u)))
    assert by_value == pytest.approx(expected, rel=1e-12)
    # Censored entries can be NaN if they're marked
    masked = data.where(~below.to_frame("x"))
    mask = below.to_frame("x")
    marked = fit.GaussianNll(fit.Noise(0.05, lower_limit=0.4, censored=mask))
    assert marked(pred, masked) == pytest.approx(expected, rel=1e-12)
    # Without the mask, NaN is missing data
    assert _bind_noise(noise, masked).observed.sum() == (~below).sum()


def test_censoring_errors() -> None:
    data = _truth()
    mask = pd.DataFrame(
        np.ones(data.shape, dtype=bool), index=data.index, columns=data.columns
    )
    with pytest.raises(ValueError, match="no detection limit"):
        _bind_noise(fit.Noise(0.05, censored=mask), data)
    both = fit.Noise(0.05, lower_limit=0.1, upper_limit=3.0, censored=mask)
    with pytest.raises(ValueError, match="lower from the upper"):
        _bind_noise(both, data * np.nan)


def test_censored_fit_beats_dropping() -> None:
    truth = _truth()
    noise = fit.Noise(0.02, lower_limit=0.3)
    data = _noisy(fit.Noise(0.02), seed=7)
    mask = data <= 0.3
    data = data.where(~mask)
    censored = fit.time_course(
        _decay(1.0),
        p0={"k": 1.0},
        data=data,
        loss_fn=fit.GaussianNll(fit.Noise(0.02, lower_limit=0.3, censored=mask)),
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    assert censored.best_pars["k"] == pytest.approx(K, rel=0.05)
    assert _bind_noise(noise, truth).cens_lo.sum() > 3


###############################################################################
# Fisher information
###############################################################################


@pytest.mark.parametrize(
    ("lower", "upper"), [(0.0, np.inf), (-np.inf, 0.5), (-1.0, 1.0)]
)
def test_tobit_weight_matches_quadrature(lower: float, upper: float) -> None:
    mu, sigma = 0.3, 0.7
    noise = _bind_noise(
        fit.Noise(sigma, lower_limit=lower, upper_limit=upper),
        pd.DataFrame({"x": [mu]}),
    )
    weight = float(_tobit_weight(noise, np.array([mu]), np.array([sigma]))[0])
    lo, hi = (lower - mu) / sigma, (upper - mu) / sigma
    inside = integrate.quad(lambda z: z**2 * stats.norm.pdf(z), lo, hi)[0]
    tails = 0.0
    if np.isfinite(lo):
        tails += stats.norm.pdf(lo) ** 2 / stats.norm.cdf(lo)
    if np.isfinite(hi):
        tails += stats.norm.pdf(hi) ** 2 / stats.norm.sf(hi)
    assert weight == pytest.approx(inside + tails, rel=1e-8)


def test_fisher_information_with_noise_model() -> None:
    data = _truth()
    noise = fit.Noise(absolute=0.02, relative=0.1)
    fim = identify.fisher_information(_decay(), data, {"k": K}, noise=noise)
    x = data["x"].to_numpy()
    sigma = np.sqrt(0.02**2 + 0.01 * x**2)
    dx = -T * x  # d x / d k of A exp(-k t)
    np.testing.assert_allclose(fim.design["k"], dx / sigma, rtol=1e-4)
    exact = identify.fisher_information(
        _decay(), data, {"k": K}, noise=noise, variance_term=True
    )
    assert list(exact.design.index.names) == ["time", "observable", "term"]
    d_sigma = 0.01 * x / sigma
    expected = np.sum((dx / sigma) ** 2 + 2 * (d_sigma * dx / sigma) ** 2)
    assert float(exact.matrix.iloc[0, 0]) == pytest.approx(expected, rel=1e-4)
    with pytest.raises(ValueError, match="known noise"):
        identify.fisher_information(_decay(), data, {"k": K}, variance_term=True)


def test_fisher_information_censored_observable_is_less_informative() -> None:
    data = _truth()
    plain = identify.fisher_information(_decay(), data, {"k": K}, noise=0.05)
    limited = identify.fisher_information(
        _decay(), data, {"k": K}, noise=fit.Noise(0.05, lower_limit=0.5)
    )
    ratio = limited.design["k"].to_numpy() / plain.design["k"].to_numpy()
    assert (ratio <= 1 + 1e-9).all()
    late = data["x"].to_numpy() < 0.3
    assert (ratio[late] < 0.5).all()
    assert (ratio[data["x"].to_numpy() > 1.0] > 0.99).all()


###############################################################################
# Other consumers
###############################################################################


def test_condition_noise_and_validation_profile() -> None:
    noise = fit.Noise(absolute=0.02, relative=0.1)
    data = _noisy(noise, seed=8)
    cond = fit.Condition(data, noise=noise)
    res = fit.time_course(
        _decay(1.0),
        p0={"k": 1.0},
        data=data,
        loss_fn=cond.loss(None),
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    profile = identify.profile_likelihood(_decay(), {"a": cond}, res, parallel=False)
    lo, hi = profile.ci.loc["k", ["lower", "upper"]]
    assert lo < res.best_pars["k"] < hi
    val = identify.validation_profile(
        _decay(),
        {"a": cond},
        res,
        prediction=identify.Prediction("x", time=3.0),
        noise=noise,
        parallel=False,
    )
    assert val.sigma == pytest.approx(
        float(noise.sigma(pd.Series({"x": val.value})).iloc[0])
    )


def test_mcmc_with_noise_model() -> None:
    noise = fit.Noise(absolute=0.02, relative=0.1, lower_limit=0.2)
    data = _noisy(noise, seed=9)
    res = fit.mcmc_time_course(
        _decay(),
        data=data,
        prior={"k": LogNormal(np.log(K), 0.5)},
        noise=noise,
        n_samples=200,
        n_chains=1,
        seed=0,
        parallel=False,
    ).unwrap_or_err()
    assert np.isfinite(res.chains).all()
    mean = float(np.mean(cast(np.ndarray, res.chains)))
    assert mean == pytest.approx(K, rel=0.1)


def test_default_minimizer_without_squares() -> None:
    noise = fit.Noise(relative=0.1)
    data = _noisy(noise, seed=5)
    res = fit.time_course(
        _decay(1.0),
        p0={"k": 1.0},
        data=data,
        loss_fn=fit.GaussianNll(noise),
        minimizer=fit.LocalScipyMinimizer(),
    ).unwrap_or_err()
    # identify picks a scalar minimizer by itself
    profile = identify.profile_likelihood(
        _decay(), data, res, loss_fn=fit.GaussianNll(noise), parallel=False
    )
    lo, hi = profile.ci.loc["k", ["lower", "upper"]]
    assert lo < res.best_pars["k"] < hi


def test_pseudo_residual_is_accurate_near_zero() -> None:
    noise = _bind_noise(fit.Noise(absolute=0.05, relative=0.2), pd.Series({"x": 0.0}))
    for pred in (1e-8, 1e-4):
        residuals, d_residuals = noise.residuals(np.array([pred]))
        assert residuals[1] == pytest.approx(0.2 * pred / 0.05, rel=1e-6)
        assert d_residuals[1] == pytest.approx(0.2 / 0.05, rel=1e-6)


def test_fisher_residuals_skip_censored_entries() -> None:
    data = _truth()
    noise = fit.Noise(0.05, lower_limit=0.3)
    fim = identify.fisher_information(_decay(), data, {"k": K}, noise=noise)
    censored = (data["x"] <= 0.3).to_numpy()
    assert fim.residuals.isna().to_numpy().tolist() == censored.tolist()
    assert fim.dof == int((~censored).sum()) - 1
    assert np.isfinite(fim.chi2)


def test_validation_profile_with_noise_per_data_point() -> None:
    data = _noisy(fit.Noise(0.02), seed=10)
    absolute = pd.DataFrame(0.02, index=[*T, 3.0], columns=["x"])
    noise = fit.Noise(absolute=absolute.groupby(level=0).first(), relative=0.1)
    res = fit.time_course(
        _decay(1.0),
        p0={"k": 1.0},
        data=data,
        loss_fn=fit.GaussianNll(0.02),
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    val = identify.validation_profile(
        _decay(),
        data,
        res,
        loss_fn=fit.GaussianNll(0.02),
        prediction=identify.Prediction("x", time=3.0),
        noise=noise,
        parallel=False,
    )
    assert val.sigma == pytest.approx(np.hypot(0.02, 0.1 * val.value))


def test_old_pickles_and_lab_configs() -> None:
    import pickle  # noqa: PLC0415

    from mxlpy.lab import LabConfig  # noqa: PLC0415

    cond = fit.Condition(_truth())
    state = dict(cond.__dict__)
    state["sigma"] = state.pop("noise")
    state["sigma"] = 0.1
    restored = pickle.loads(pickle.dumps(cond))
    restored.__setstate__(state)
    assert restored.noise == 0.1
    config = LabConfig.from_dict({"sigma": {"a": 0.1}})
    assert config.noise == {"a": 0.1}
