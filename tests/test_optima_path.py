# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from mxlpy import KineticModelBuilder, distributions, fit, fns, identify
from mxlpy.identify._optima_path import (
    _arc_length,
    _Path,
    _PlanePenalty,
    _resample,
    _Search,
    _tangents,
)
from mxlpy.identify._pulling import _Coordinates

if TYPE_CHECKING:
    from mxlpy.minimizers.abstract import Bounds

THRESHOLD = stats.chi2.ppf(0.95, 1) / 2
# Barriers may only undercut the exact ones by solver noise
SLACK = 0.01 * THRESHOLD

ENDS = ({"k": 0.5, "a": 4.75}, {"k": 2.0, "a": 1.0})
TARGET = pd.Series({"x": 0.4, "y": 5.0})
TARGET_X = pd.Series({"x": 0.4})
TARGET_Y = pd.Series({"y": 5.0})


def _peak(k: float) -> float:
    return k / (1 + k**2)


def _offset(a: float, k: float) -> float:
    return a + k**2


def _log_square(b: float, c: float) -> float:
    return math.log10(b) ** 2 + 0 * c


def _rate(k: float) -> float:
    return (k - 0.8) * (k - 1.25)


def _wells(k: float) -> float:
    """Local minima of 1 at k = ±1, 0 at k = 0."""
    return 1 - (1 - k**2) ** 2 * (1 - 4 * k**2)


def _relaxing(**rates: tuple) -> KineticModelBuilder:
    """Variables with steady states given by functions of the parameters."""
    model = KineticModelBuilder().add_parameters({"k": 1.0, "a": 1.0, "one": 1.0})
    for name, (fn, args) in rates.items():
        model.add_variable(name, 1.0)
        model.add_reaction(f"in_{name}", fn, args=args, stoichiometry={name: 1})
        model.add_reaction(
            f"out_{name}",
            fns.mass_action_1s,
            args=[name, "one"],
            stoichiometry={name: -1},
        )
    return model


def _peaked() -> KineticModelBuilder:
    """x = k / (1 + k²) is the same at k and 1 / k, y = a + k²."""
    return _relaxing(x=(_peak, ["k"]), y=(_offset, ["a", "k"]))


def _source() -> KineticModelBuilder:
    """Steady state x = p / k, so only p / k is identifiable from x."""
    return (
        KineticModelBuilder()
        .add_parameters({"p": 3.0, "k": 1.0})
        .add_variables({"x": 1.0})
        .add_reaction("vin", fns.constant, args=["p"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "k"], stoichiometry={"x": -1}
        )
    )


def _two_decays() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 0.3, "k2": 2.0})
        .add_variables({"x": 1.0, "y": 1.0})
        .add_derived("total", fns.add, args=["x", "y"])
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _check(path: identify.OptimaPath, exact: float, rel: float = 0.05) -> None:
    """The barrier is close to the exact one and not below it."""
    assert path.barrier >= exact - SLACK
    assert path.barrier == pytest.approx(exact, rel=rel)
    assert path.barrier >= float(path.delta.max())
    assert path.images.index[0] == 0
    assert path.images.index[-1] == 1
    assert path.images.index.is_monotonic_increasing


###############################################################################
# Barriers
###############################################################################


def test_barrier() -> None:
    # Every path crosses k = 1, where x = 0.5 and a still fits y
    path = identify.optima_path(
        _peaked(), TARGET, *ENDS, loss_fn=fit.GaussianNll(0.02), parallel=False
    )
    _check(path, (0.1 / 0.02) ** 2 / 2)
    assert path.status == "no_path_found"
    assert not path.connected
    assert path.hump == pytest.approx(path.barrier)
    assert path.threshold == pytest.approx(THRESHOLD)
    assert path.alpha == 0.95
    assert path.log_parameters == ["a", "k"]
    assert path.n_failed == 0
    assert path.n_rounds >= 3
    assert path.better_optimum is None
    assert list(path.images.columns) == ["k", "a"]
    assert path.images.iloc[0].to_dict() == path.start
    assert path.images.iloc[-1].to_dict() == path.end


@pytest.mark.parametrize("sigma", [0.02, 0.002])
def test_curved_valley(sigma: float) -> None:
    path = identify.optima_path(
        _relaxing(y=(_offset, ["a", "k"])),
        TARGET_Y,
        *ENDS,
        loss_fn=fit.GaussianNll(sigma),
        parallel=False,
    )
    assert path.status == "connected"
    assert path.connected
    assert 0 <= path.barrier <= THRESHOLD
    img = path.images
    np.testing.assert_allclose(img["a"] + img["k"] ** 2, 5.0, atol=3 * sigma)


@pytest.mark.parametrize("decades", [0, 2, 6])
def test_disconnected_valleys(decades: int) -> None:
    # log10(b)² = 1 at b = 0.1 and 10, c is free
    model = _relaxing(z=(_log_square, ["k", "a"]))
    path = identify.optima_path(
        model,
        pd.Series({"z": 1.0}),
        {"k": 0.1, "a": 10 ** (-decades / 2)},
        {"k": 10.0, "a": 10 ** (decades / 2)},
        loss_fn=fit.GaussianNll(0.1),
        parallel=False,
    )
    _check(path, 50.0)
    assert path.status == "no_path_found"


@pytest.mark.parametrize(
    ("sigma", "status"), [(0.05, "no_path_found"), (0.2, "connected")]
)
def test_label_swap(sigma: float, status: str) -> None:
    # Every continuous path crosses k1 = k2, where the model is a single
    # exponential, so its best fit bounds the barrier from below
    t = np.linspace(0.2, 5.0, 20)
    total = np.exp(-0.3 * t) + np.exp(-2.0 * t)

    def single(p: np.ndarray) -> np.ndarray:
        return (p[0] * np.exp(-p[1] * t) - total) / sigma

    exact = float(optimize.least_squares(single, [1.5, 0.5]).cost)
    assert (exact > THRESHOLD) == (status != "connected")
    path = identify.optima_path(
        _two_decays(),
        pd.DataFrame({"total": total}, index=t),
        {"k1": 0.3, "k2": 2.0, "x": 1.0, "y": 1.0},
        {"k1": 2.0, "k2": 0.3, "x": 1.0, "y": 1.0},
        loss_fn=fit.GaussianNll(sigma),
        parallel=False,
    )
    assert path.status == status
    assert path.barrier >= exact - SLACK
    if status == "connected":
        assert path.barrier <= THRESHOLD
    else:
        _check(path, exact)


###############################################################################
# Settings
###############################################################################


def test_source_valley() -> None:
    path = identify.optima_path(
        _source(),
        pd.Series({"x": 2.0}),
        {"p": 0.2, "k": 0.1},
        {"p": 20.0, "k": 10.0},
        loss_fn=fit.GaussianNll(0.1),
        parallel=False,
    )
    assert path.connected
    assert path.barrier == pytest.approx(0.0, abs=1e-6)
    # The straight path already is the valley
    assert path.n_rounds == 0
    assert len(path.images) == 15


def test_same_optimum() -> None:
    path = identify.optima_path(
        _peaked(),
        TARGET,
        ENDS[0],
        {"a": 4.7, "k": 0.52},
        loss_fn=fit.GaussianNll(0.02),
        parallel=False,
    )
    assert path.status == "same_optimum"
    assert path.connected
    assert path.barrier == 0
    assert path.hump == 0
    assert path.n_rounds == 0
    assert path.images.shape == (2, 2)


def test_max_rounds() -> None:
    path = identify.optima_path(
        _peaked(),
        TARGET,
        *ENDS,
        loss_fn=fit.GaussianNll(0.02),
        max_rounds=1,
        parallel=False,
    )
    assert path.status == "max_rounds"
    assert path.n_rounds == 1


def test_prior_makes_one_end_worse() -> None:
    path = identify.optima_path(
        _relaxing(x=(_peak, ["k"])),
        TARGET_X,
        {"k": 0.5},
        {"k": 2.0},
        loss_fn=fit.GaussianNll(0.02),
        prior={"k": distributions.Normal(0.5, 0.5)},
        parallel=False,
    )
    assert path.status == "no_path_found"
    # The prior is part of the objective: (2 - 0.5)² / (2 · 0.5²) = 4.5, less
    # what the refit of the end gains, and 0.5 at the ridge k = 1
    worse = path.objective_end - path.objective_start
    assert 3.5 < worse < 4.5
    _check(path, 12.5 + 0.5)
    assert path.hump == pytest.approx(path.barrier - worse)


def test_bounds() -> None:
    bounds: Bounds = {"k": (0.5, 2.0), "a": (1.0, 4.75)}
    path = identify.optima_path(
        _relaxing(y=(_offset, ["a", "k"])),
        TARGET_Y,
        *ENDS,
        loss_fn=fit.GaussianNll(0.02),
        bounds=bounds,
        parallel=False,
    )
    assert path.connected
    for name, (lower, upper) in bounds.items():
        assert path.images[name].between(lower, upper).all()


def test_joint_conditions_with_local_name() -> None:
    data = {
        "a": fit.Condition(pd.Series({"x": 2.0})),
        "b": fit.Condition(pd.Series({"x": 4.0}), local={"p": "p_b"}),
    }
    path = identify.optima_path(
        _source(),
        data,
        {"p": 0.2, "k": 0.1, "p_b": 0.4},
        {"p": 20.0, "k": 10.0, "p_b": 40.0},
        loss_fn=fit.GaussianNll(0.1),
        parallel=False,
    )
    assert path.connected
    np.testing.assert_allclose(path.images["p_b"] / path.images["p"], 2.0, rtol=1e-3)


def test_local_scipy_minimizer() -> None:
    path = identify.optima_path(
        _peaked(),
        TARGET,
        *ENDS,
        loss_fn=fit.GaussianNll(0.02),
        minimizer=fit.LocalScipyMinimizer(),
        parallel=False,
    )
    _check(path, 12.5)
    assert path.status == "no_path_found"


def test_initial_path() -> None:
    k = np.geomspace(0.5, 2.0, 8)
    valley = pd.DataFrame({"a": 5 - k**2, "k": k})
    kwargs = {"loss_fn": fit.GaussianNll(0.2), "parallel": False}
    model, data = _relaxing(y=(_offset, ["a", "k"])), TARGET_Y
    with_ends = identify.optima_path(model, data, *ENDS, initial_path=valley, **kwargs)
    without = identify.optima_path(
        model, data, *ENDS, initial_path=valley.iloc[1:-1], **kwargs
    )
    straight = identify.optima_path(model, data, *ENDS, **kwargs)
    assert with_ends.connected
    assert with_ends.n_rounds == without.n_rounds == 0
    assert straight.n_rounds > 0
    with pytest.raises(ValueError, match="columns"):
        identify.optima_path(
            model, data, *ENDS, initial_path=valley.drop(columns="k"), **kwargs
        )
    with pytest.raises(ValueError, match="positive"):
        identify.optima_path(model, data, *ENDS, initial_path=-valley, **kwargs)


def test_linear_with_negative_value() -> None:
    path = identify.optima_path(
        _relaxing(y=(_offset, ["a", "k"])),
        TARGET_Y,
        {"k": 1.0, "a": 4.0},
        {"k": 3.0, "a": -4.0},
        loss_fn=fit.GaussianNll(0.02),
        bounds={"a": (-10.0, 10.0)},
        transform="linear",
        parallel=False,
    )
    assert path.connected
    assert path.log_parameters == []
    assert path.images["a"].iloc[-1] == pytest.approx(-4.0)


def test_failing_region() -> None:
    # x' = r(k) · (1 - x) has the steady state 1, but diverges where r < 0
    model = (
        KineticModelBuilder()
        .add_parameters({"k": 0.5})
        .add_variables({"x": 0.5})
        .add_derived("r", _rate, args=["k"])
        .add_reaction("vin", fns.constant, args=["r"], stoichiometry={"x": 1})
        .add_reaction(
            "vout", fns.mass_action_1s, args=["x", "r"], stoichiometry={"x": -1}
        )
    )
    path = identify.optima_path(
        model,
        pd.Series({"x": 1.0}),
        {"k": 0.5},
        {"k": 2.0},
        loss_fn=fit.GaussianNll(0.1),
        n_images=6,
        parallel=False,
    )
    assert path.status == "failed"
    assert not path.connected
    assert path.barrier == math.inf
    assert path.n_failed > 0


def test_better_optimum() -> None:
    # A local optimum at each end, the global one in between
    with pytest.warns(UserWarning, match="better fit"):
        path = identify.optima_path(
            _relaxing(x=(_wells, ["k"])),
            pd.Series({"x": 0.0}),
            {"k": -1.0},
            {"k": 1.0},
            loss_fn=fit.GaussianNll(0.1),
            bounds={"k": (-3.0, 3.0)},
            transform="linear",
            parallel=False,
        )
    assert path.better_optimum is not None
    assert path.better_optimum["k"] == pytest.approx(0.0, abs=0.2)


def test_parallel_matches_serial() -> None:
    kwargs = {"loss_fn": fit.GaussianNll(0.02), "n_images": 7}
    serial = identify.optima_path(_peaked(), TARGET, *ENDS, parallel=False, **kwargs)
    par = identify.optima_path(
        _peaked(), TARGET, *ENDS, parallel=True, max_workers=2, **kwargs
    )
    pd.testing.assert_frame_equal(serial.images, par.images)
    pd.testing.assert_series_equal(serial.delta, par.delta)
    assert serial.barrier == par.barrier
    assert serial.status == par.status


def test_threshold_of_other_losses() -> None:
    kwargs = {"loss_fn": fit.losses.mean_squared, "standard_scale": False}
    args = (_source(), pd.Series({"x": 2.0}), {"p": 1, "k": 0.5}, {"p": 4, "k": 2})
    with pytest.raises(ValueError, match="threshold="):
        identify.optima_path(*args, parallel=False, **kwargs)
    path = identify.optima_path(*args, threshold=0.1, parallel=False, **kwargs)
    assert path.connected
    assert path.alpha is None
    assert path.threshold == 0.1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"end": {"p": 4.0}}, "same names"),
        ({"n_images": 2}, "n_images"),
        ({"max_rounds": 0}, "max_rounds"),
        ({"threshold": -1.0}, "threshold"),
        ({"alpha": 1.5}, "alpha"),
        ({"end": {"p": -4.0, "k": 2.0}}, "positive"),
    ],
)
def test_invalid_arguments(kwargs: dict, match: str) -> None:
    kwargs = {
        "start": {"p": 1.0, "k": 0.5},
        "end": {"p": 4.0, "k": 2.0},
        "loss_fn": fit.GaussianNll(0.1),
        **kwargs,
    }
    with pytest.raises(ValueError, match=match):
        identify.optima_path(_source(), pd.Series({"x": 2.0}), parallel=False, **kwargs)


###############################################################################
# Parts
###############################################################################


def _search(objective: Callable[[np.ndarray], float]) -> _Search:
    """A search on a given objective of u, with refits that leave the images."""

    class Analytic(_Search):
        def evaluate(self, points: np.ndarray) -> np.ndarray:
            return np.array([objective(u) for u in points])

        def relax(
            self, centers: np.ndarray, *_: Any, **__: Any
        ) -> tuple[np.ndarray, np.ndarray]:
            # Around the narrow ridge, which ends at u[1] = 0.1
            moved = centers + np.array([0.0, 0.2])
            return moved, self.evaluate(moved)

    n = np.ones(2)
    return Analytic(
        problem=cast(Any, None),
        coordinates=_Coordinates(names=["a", "b"], log=cast(Any, n < 0), scale=n),
        threshold=1.0,
        ends=(0.0, 0.0),
        parallel=False,
        max_workers=None,
    )


def _narrow_ridge(u: np.ndarray) -> float:
    return 50.0 if abs(u[0] - 0.51) < 0.004 and u[1] < 0.1 else 0.0


def test_ridge_found_by_the_final_check_is_bisected() -> None:
    search = _search(_narrow_ridge)
    straight = np.column_stack([np.linspace(0, 1, 8), np.zeros(8)])
    (path,) = search.paths((straight, None))
    assert path.height == 0  # missed between the points
    assert search.check(path).height == 50
    improved = search.improve(path)
    assert improved.final
    assert improved.height == 0
    assert len(improved.u) > len(straight)


def test_best_checked_path_is_kept() -> None:
    search = _search(_narrow_ridge)
    u = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    lower = _Path(u=u, objective=np.zeros(3), high=np.full(2, 2.0), final=True)
    higher = _Path(u=u, objective=np.zeros(3), high=np.full(2, 3.0), final=True)
    search._keep(lower)
    search._keep(higher)
    assert search.checked is lower


def test_plane_penalty_derivatives() -> None:
    pen = _PlanePenalty(
        names=["a", "b"],
        log=cast(Any, np.array([True, False])),
        scale=np.array([1.0, 2.0]),
        center=np.array([0.5, -0.25]),
        tangent=np.array([0.6, 0.8]),
        weight_tangent=30.0,
        weight=2.0,
    )
    np.testing.assert_allclose(pen.to_values(pen.center), [10**0.5, -0.5])
    assert pen(np.array([10**0.5, -0.5])) == pytest.approx(0.0)
    x = np.array([5.0, -0.2])
    u = np.array([math.log10(5.0), -0.1]) - pen.center
    expected = 30 * float(pen.tangent @ u) ** 2 + 2 * float(u @ u)
    assert pen(x) == pytest.approx(expected)
    h = 1e-6
    fd = np.array(
        [
            (pen.residuals(x + h * e) - pen.residuals(x - h * e)) / (2 * h)
            for e in np.eye(2)
        ]
    ).T
    np.testing.assert_allclose(pen.jacobian(x), fd, rtol=1e-5)


def test_resample_and_tangents() -> None:
    corner = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 1.0]])
    np.testing.assert_allclose(_arc_length(corner), [0, 0.75, 1])
    np.testing.assert_allclose(
        _resample(corner, 5), [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1]]
    )
    ahead, behind = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    central = np.array([3.0, 1.0]) / math.sqrt(10)

    def tangent(*objective: float) -> np.ndarray:
        return _tangents(corner, np.array(objective), 0.1)[0]

    np.testing.assert_allclose(tangent(0, 1, 2), ahead)
    np.testing.assert_allclose(tangent(2, 1, 0), behind)
    np.testing.assert_allclose(tangent(0, 0.01, 0.02), central)
    np.testing.assert_allclose(tangent(0, math.inf, 2), central)
    # At a maximum, the side of the higher neighbour gets the larger weight
    blend = 2 * np.array([0.0, 1.0]) * 1 + 1 * np.array([3.0, 0.0])
    np.testing.assert_allclose(tangent(0, 2, 1), blend / np.linalg.norm(blend))
