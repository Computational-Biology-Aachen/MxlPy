# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Profile-wise prediction sets and their plot (#264)."""

from __future__ import annotations

import math
import warnings
from functools import cache

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from scipy import stats

from mxlpy import KineticModelBuilder, Simulator, fit, fns, identify, plot

mpl.use("Agg")

A = 2.0
K = 0.7
SIGMA = 0.05
T_DATA = np.linspace(0.5, 3.0, 6)
T_PRED = np.array([1.0, 4.0])


def _decay() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": K})
        .add_variables({"x": A})
        .add_reaction("v", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1})
    )


@cache
def _setup() -> tuple[fit.Condition, dict[str, float]]:
    res = Simulator(_decay()).simulate_time_course(T_DATA).get_result().unwrap_or_err()
    df = res.variables.loc[T_DATA, ["x"]]
    df = df + np.random.default_rng(3).normal(scale=SIGMA, size=df.shape)
    fitted = fit.time_course(
        _decay(),
        p0={"k": 0.5, "x": 1.5},
        data=df,
        loss_fn=fit.GaussianNll(SIGMA),
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    return fit.Condition(df, noise=SIGMA), {
        k: float(v) for k, v in fitted.best_pars.items()
    }


@cache
def _sets(method: str) -> identify.ProfileWisePrediction:
    data, pars = _setup()
    return identify.profile_wise_prediction(
        _decay(),
        data,
        pars,
        targets=["x", identify.Prediction("x", 6.0)],
        time_points=T_PRED,
        method=method,  # type: ignore[arg-type]
    )


def test_profile_wise_band_is_the_projected_joint_region() -> None:
    data, pars = _setup()
    pw = _sets("slices")
    band = pw.band
    # Repeated names get their position
    assert list(band.index) == [("x[0]", 1.0), ("x[0]", 4.0), ("x[1]", 6.0)]
    assert bool((band["lower"] <= band["value"]).all())
    assert bool((band["value"] <= band["upper"]).all())
    pointwise = identify.prediction_band(
        _decay(), data, pars, prediction="x", times=T_PRED, parallel=False
    )
    # Nearly linear: the joint χ²₂ region projects onto a band wider by
    # sqrt(χ²₂ / χ²₁) than the pointwise χ²₁ interval (an inner
    # approximation, so not wider than that)
    ratio = math.sqrt(stats.chi2.ppf(0.95, 2) / stats.chi2.ppf(0.95, 1))
    width = (band["upper"] - band["lower"]).iloc[:2].to_numpy()
    point = (pointwise.upper - pointwise.lower).to_numpy()
    np.testing.assert_allclose(width / point, ratio, rtol=0.08)
    assert bool(((width / point) < ratio * 1.01).all())
    # One pair: its band is the union
    assert list(pw.per_pair) == [("k", "x")]
    np.testing.assert_allclose(
        pw.per_pair[("k", "x")][["lower", "upper"]].to_numpy(),
        band[["lower", "upper"]].to_numpy(),
    )
    ps = pw.parameter_set
    assert {"k", "x", "pair", "open"} <= set(ps.columns)
    assert not bool(ps["open"].any())
    assert set(ps["pair"]) == {("k", "x")}


def test_boundary_is_never_wider_than_slices() -> None:
    slices, boundary = _sets("slices"), _sets("boundary")
    assert bool((boundary.band["lower"] >= slices.band["lower"] - 1e-12).all())
    assert bool((boundary.band["upper"] <= slices.band["upper"] + 1e-12).all())
    # Slice ends are next to the boundary: nearly as wide
    w_s = slices.band["upper"] - slices.band["lower"]
    w_b = boundary.band["upper"] - boundary.band["lower"]
    np.testing.assert_allclose(w_b, w_s, rtol=0.1)
    pd.testing.assert_frame_equal(boundary.parameter_set, slices.parameter_set)


def test_fit_bounds_close_the_slices() -> None:
    data, pars = _setup()
    free = _sets("slices")
    x_free = free.parameter_set["x"].to_numpy(dtype=float)
    half = 0.25 * float(np.ptp(x_free)) / 2
    bounds: dict[str, tuple[float | None, float | None]] = {
        "x": (pars["x"] - half, pars["x"] + half)
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "strict inner approximation" warning
        bounded = identify.profile_wise_prediction(
            _decay(),
            data,
            pars,
            targets=["x"],
            time_points=T_PRED,
            bounds=bounds,
        )
    ps = bounded.parameter_set
    # the slices stop at the fit bounds of x, which close them
    assert not bool(ps["open"].any())
    x = ps["x"].to_numpy(dtype=float)
    assert x.min() >= pars["x"] - half - 1e-9
    assert x.max() <= pars["x"] + half + 1e-9
    width = (bounded.band["upper"] - bounded.band["lower"]).to_numpy()
    free_width = (free.band["upper"] - free.band["lower"]).iloc[:2].to_numpy()
    assert bool((width < free_width).all())


def test_profile_wise_checks() -> None:
    data, pars = _setup()
    with pytest.raises(ValueError, match="method"):
        identify.profile_wise_prediction(
            _decay(),
            data,
            pars,
            targets=["x"],
            method="contour",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="at least two"):
        identify.profile_wise_prediction(
            _decay(), data, {"k": pars["k"]}, targets=["x"]
        )
    with pytest.raises(ValueError, match="aren't fitted"):
        identify.profile_wise_prediction(
            _decay(), data, pars, targets=["x"], pairs=[("k", "q")]
        )
    with pytest.raises(ValueError, match="No targets"):
        identify.profile_wise_prediction(_decay(), data, pars, targets=[])


def test_confidence_sets_plot() -> None:
    before, after = _sets("slices"), _sets("boundary")
    shifted = identify.ProfileWisePrediction(
        band=after.band,
        parameter_set=after.parameter_set.assign(
            open=[True] + [False] * (len(after.parameter_set) - 1)
        ),
        per_pair=after.per_pair,
    )
    _, axs = plot.confidence_sets([before, shifted], labels=["before", "after"])
    ax = next(iter(axs))
    assert ax.get_xlabel() == "k"
    assert ax.get_ylabel() == "x"
    legend = ax.get_legend()
    assert legend is not None
    texts = [t.get_text() for t in legend.get_texts()]
    assert texts == ["before", "after", "after (open)"]
    # A set without the pair leaves it out of that round
    empty = identify.ProfileWisePrediction(
        band=before.band,
        parameter_set=before.parameter_set.iloc[:0],
        per_pair={},
    )
    plot.confidence_sets([before, empty])
    with pytest.raises(ValueError, match="labels"):
        plot.confidence_sets([before], labels=["a", "b"])
    plt.close("all")
