# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Fits to data with replicate time points (also at t = 0) and unsorted data (#249)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Simulator, fit, fns, identify, make_protocol
from mxlpy.fit._gradient import GradientResidual
from mxlpy.fit.abstract import _Settings
from mxlpy.fit.residuals import time_course_residual
from mxlpy.integrators import Scipy
from mxlpy.runners import KineticRunner
from mxlpy.simulation import _simulation_times

if TYPE_CHECKING:
    from collections.abc import Mapping

TRUE = {"k1": 0.7, "k2": 0.3}
P0 = {"k1": 0.5, "k2": 0.5}
TIMES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
INDICES = {
    "replicates_at_0": [0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0],
    "unsorted": [2.0, 0.5, 4.0, 1.0, 0.0, 0.25],
    "unsorted_replicates": [2.0, 0.5, 1.0, 0.5, 4.0, 2.0, 1.0, 0.0, 0.0, 4.0],
}


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 1.0, "k2": 0.5})
        .add_variables({"x": 1.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _data(index: list[float], **parameters: float) -> pd.DataFrame:
    model = _model().update_parameters(TRUE | parameters)
    full = (
        Simulator(model)
        .simulate_time_course(np.array(TIMES))
        .get_result()
        .unwrap_or_err()
        .variables
    )
    data = full.reindex(index)
    data.index = pd.Index(index, name="time")
    return data


def _assert_recovered(pars: Mapping[str, float], rel: float = 1e-4) -> None:
    for k, v in TRUE.items():
        assert abs(pars[k] - v) / v < rel, (k, pars[k])


def test_simulation_times() -> None:
    sorted_unique = np.array([0.0, 0.5, 1.0])
    np.testing.assert_array_equal(_simulation_times(sorted_unique), sorted_unique)
    np.testing.assert_array_equal(
        _simulation_times(pd.Index([1.0, 0.0, 0.5, 0.0, 1.0])), sorted_unique
    )
    np.testing.assert_array_equal(_simulation_times([2.0]), [2.0])


@pytest.mark.parametrize("index", INDICES.values(), ids=list(INDICES))
@pytest.mark.parametrize("derivatives", ["forward", "continuous_adjoint"])
@pytest.mark.parametrize("minimizer", ["lsq", "lbfgsb"])
def test_time_course(
    index: list[float],
    derivatives: Literal["forward", "continuous_adjoint"],
    minimizer: str,
) -> None:
    data = _data(index)
    original = data.copy()
    res = fit.time_course(
        _model(),
        p0=P0,
        data=data,
        runner=KineticRunner(integrator=Scipy, derivatives=derivatives),
        minimizer=(
            fit.LeastSquaresMinimizer()
            if minimizer == "lsq"
            else fit.LocalScipyMinimizer(method="L-BFGS-B", tol=1e-12)
        ),
    ).unwrap_or_err()
    _assert_recovered(res.best_pars, rel=1e-4 if minimizer == "lsq" else 1e-3)
    # The user's data isn't sorted in place
    pd.testing.assert_frame_equal(data, original)


def _settings(
    data: pd.DataFrame, derivatives: str = "forward", *, standard_scale: bool = True
) -> _Settings:
    return _Settings(
        model=_model(),
        data=data,
        y0=None,
        runner=KineticRunner(integrator=Scipy, derivatives=derivatives),  # type: ignore[arg-type]
        loss_fn=fit.mean_squared,
        p_names=list(P0),
        v_names=[],
        standard_scale=standard_scale,
    )


@pytest.mark.parametrize("index", INDICES.values(), ids=list(INDICES))
def test_rows_are_separate_observations(index: list[float]) -> None:
    """Loss and derivatives don't depend on the order of the data rows."""
    data = _data(index) * 1.05  # away from the optimum
    order = np.argsort(np.asarray(index), kind="stable")
    ordered = data.iloc[order]
    assert time_course_residual(P0, _settings(data)) == pytest.approx(
        time_course_residual(P0, _settings(ordered)), rel=1e-12
    )
    forward = GradientResidual(time_course_residual, _settings(data))
    reference = GradientResidual(time_course_residual, _settings(ordered))
    adjoint = GradientResidual(
        time_course_residual, _settings(data, "continuous_adjoint")
    )
    # Residual vectors follow the data rows
    r = forward.residuals(P0).reshape(data.shape)
    np.testing.assert_allclose(
        r[order], reference.residuals(P0).reshape(data.shape), rtol=1e-12
    )
    expected = reference.gradient(P0)
    np.testing.assert_allclose(forward.gradient(P0), expected, rtol=1e-8)
    np.testing.assert_allclose(adjoint.gradient(P0), expected, rtol=1e-4)
    # Replicates weigh in once per row, also at t = 0
    doubled = pd.concat([ordered, ordered]).sort_index(kind="stable")
    single = GradientResidual(
        time_course_residual, _settings(ordered, standard_scale=False)
    ).jacobian(P0)
    np.testing.assert_allclose(
        GradientResidual(
            time_course_residual, _settings(doubled, standard_scale=False)
        ).jacobian(P0),
        np.repeat(single.reshape(len(ordered), -1, len(P0)), 2, axis=0).reshape(
            -1, len(P0)
        ),
        rtol=1e-8,
    )


@pytest.mark.parametrize("index", INDICES.values(), ids=list(INDICES))
def test_protocol_time_course(index: list[float]) -> None:
    protocol = make_protocol([(1.0, {"k2": 0.3}), (3.0, {"k2": 0.3})])
    res = fit.protocol_time_course(
        _model(),
        p0={"k1": 0.5},
        data=_data(index),
        protocol=protocol,
        minimizer=fit.LeastSquaresMinimizer(),
    ).unwrap_or_err()
    assert abs(res.best_pars["k1"] - TRUE["k1"]) / TRUE["k1"] < 1e-4


def test_joint_time_course() -> None:
    res = fit.joint_time_course(
        [
            fit.FitSettings(model=_model(), data=_data(INDICES["unsorted_replicates"])),
            fit.FitSettings(model=_model(), data=_data(INDICES["replicates_at_0"])),
        ],
        p0=P0,
        minimizer=fit.LeastSquaresMinimizer(),
        loss_fn=fit.mean_squared,
        parallel=False,
    ).unwrap_or_err()
    _assert_recovered(res.best_pars)


def test_conditions_in_shared_problem() -> None:
    """The problem behind identify/select/mcmc, with several conditions."""
    conditions = {
        "a": fit.Condition(_data(INDICES["unsorted_replicates"]), noise=0.01),
        "b": fit.Condition(_data(INDICES["replicates_at_0"]), noise=0.01),
    }
    ordered = {
        k: fit.Condition(c.data.sort_index(kind="stable"), noise=0.01)
        for k, c in conditions.items()
    }
    fim = identify.fisher_information(_model(), conditions, TRUE)
    reference = identify.fisher_information(_model(), ordered, TRUE)
    np.testing.assert_allclose(fim.matrix, reference.matrix, rtol=1e-8)


def test_native_least_squares(caplog: pytest.LogCaptureFixture) -> None:
    from mxlpy.fit import _native  # noqa: PLC0415
    from mxlpy.integrators import Native  # noqa: PLC0415
    from mxlpy.integrators._native.backends import problem  # noqa: PLC0415

    if problem("llvm") is not None:
        pytest.skip("needs the llvm backend (mxlpy[native])")
    _native._WARNED.clear()
    for index in INDICES.values():
        with caplog.at_level(logging.WARNING):
            res = fit.time_course(
                _model(),
                p0=P0,
                data=_data(index),
                runner=KineticRunner(integrator=Native),
                minimizer=fit.LeastSquaresMinimizer(method="lm", backend="native"),
            ).unwrap_or_err()
        assert "instead of the compiled loop" not in caplog.text
        _assert_recovered(res.best_pars)


def test_augmented_time_course() -> None:
    model = _model().add_hidden_states(
        "aug", n_hidden=1, layers=(2,), targets=["y"], mechanism="additive"
    )
    index = INDICES["unsorted_replicates"]
    order = np.argsort(np.asarray(index), kind="stable")
    kwargs = {"p0": TRUE, "noise": 0.01, "joint_refinement": False}
    res = fit.augmented_time_course(model, data=_data(index), **kwargs).unwrap_or_err()
    reference = fit.augmented_time_course(
        model, data=_data(index).iloc[order], **kwargs
    ).unwrap_or_err()
    assert res.loss == pytest.approx(reference.loss, rel=1e-6, abs=1e-9)
