# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    InitialAssignment,
    KineticModelBuilder,
    OdeModelBuilder,
    Simulator,
    fit,
    fns,
    make_protocol,
    parallel,
)
from mxlpy.fit import _native
from mxlpy.fit.residuals import time_course_residual
from mxlpy.integrators import Native
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators.int_native import _LOCK
from mxlpy.runners import KineticRunner

pytestmark = pytest.mark.skipif(
    problem("llvm") is not None, reason="needs the llvm backend (mxlpy[native])"
)


@pytest.fixture(autouse=True)
def _reset_warnings() -> None:
    # Fallback warnings are logged once per process, which would hide later ones
    _native._WARNED.clear()


TRUE = {"k1": 0.5, "k2": 2.0}
P0 = {"k1": 1.5, "k2": 0.7}
T = np.linspace(0.2, 6.0, 30)
NATIVE = fit.LeastSquaresMinimizer(method="lm", backend="native")


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters(TRUE)
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _data(columns: list[str] | None = None) -> pd.DataFrame:
    res = Simulator(_model()).simulate_time_course(T).get_result().unwrap_or_err()
    return res.get_combined().loc[T, columns or ["x", "y", "v2"]]


def _fit(caplog: pytest.LogCaptureFixture, **kwargs: object) -> fit.Fit:
    defaults: dict[str, object] = {
        "p0": P0,
        "minimizer": NATIVE,
    }
    with caplog.at_level(logging.WARNING):
        return fit.time_course(_model(), **(defaults | kwargs)).unwrap_or_err()  # type: ignore[arg-type]


def _assert_native(caplog: pytest.LogCaptureFixture) -> None:
    assert "instead of the compiled loop" not in caplog.text


@pytest.mark.parametrize("transform", [None, "log"])
@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_time_course_with_derived_target(
    caplog: pytest.LogCaptureFixture, transform: str | None, method: str
) -> None:
    res = _fit(
        caplog,
        data=_data(),
        transform=transform,
        runner=KineticRunner(integrator=partial(Native, method=method)),  # type: ignore[arg-type]
    )
    _assert_native(caplog)
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)
    # The reported loss is the fit's own loss function
    assert res.loss == pytest.approx(0.0, abs=1e-5)


def test_missing_constant_and_replicate_data(caplog: pytest.LogCaptureFixture) -> None:
    data = _data(["x", "y", "v2"])
    data.iloc[3, 1] = np.nan
    data["x"] = 1.0  # constant: skipped like the losses do
    data = pd.concat([data, data]).sort_index()
    with caplog.at_level(logging.WARNING):
        res = fit.time_course(
            _model(),
            p0=P0,
            data=data,
            minimizer=NATIVE,
        ).unwrap_or_err()
    _assert_native(caplog)
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)


def test_matches_scipy_least_squares_on_noisy_data(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _data(["x", "y"])
    rng = np.random.default_rng(1)
    data += rng.normal(0, 0.01, data.shape)
    native = _fit(caplog, data=data, transform="log")
    _assert_native(caplog)
    scipy = fit.time_course(
        _model(),
        p0=P0,
        data=data,
        minimizer=fit.LeastSquaresMinimizer(),
        transform="log",
    ).unwrap_or_err()
    for k in TRUE:
        assert native.best_pars[k] == pytest.approx(scipy.best_pars[k], rel=1e-5)
    assert native.loss == pytest.approx(scipy.loss, rel=1e-6)


def test_steady_state(caplog: pytest.LogCaptureFixture) -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"kf": 1.0, "kr": 0.5})
        .add_variables({"A": 1.0, "B": 0.0})
        .add_reaction(
            "vf", fns.mass_action_1s, args=["A", "kf"], stoichiometry={"A": -1, "B": 1}
        )
        .add_reaction(
            "vr", fns.mass_action_1s, args=["B", "kr"], stoichiometry={"A": 1, "B": -1}
        )
    )
    with caplog.at_level(logging.WARNING):
        res = fit.steady_state(
            model,
            p0={"kf": 1.0, "kr": 2.0},
            data=pd.Series({"A": 1 / 3, "vf": 2 / 3}),
            minimizer=NATIVE,
            standard_scale=False,
            transform="log",
        ).unwrap_or_err()
    _assert_native(caplog)
    assert res.best_pars["kf"] == pytest.approx(2.0, rel=1e-5)
    assert res.best_pars["kr"] == pytest.approx(1.0, rel=1e-5)


def test_protocol_time_course(caplog: pytest.LogCaptureFixture) -> None:
    protocol = make_protocol([(2.0, {"k1": 0.5}), (4.0, {"k1": 1.0})])
    data = (
        Simulator(_model())
        .simulate_protocol_time_course(protocol, T)
        .get_result()
        .unwrap_or_err()
        .variables.reindex(T, method="nearest", tolerance=1e-9)
        .loc[:, ["x", "y"]]
    )
    with caplog.at_level(logging.WARNING):
        res = fit.protocol_time_course(
            _model(),
            p0={"k2": 0.7},
            data=data,
            protocol=protocol,
            minimizer=NATIVE,
        ).unwrap_or_err()
    _assert_native(caplog)
    assert res.best_pars["k2"] == pytest.approx(2.0, rel=1e-6)


def test_ode_model_builder(caplog: pytest.LogCaptureFixture) -> None:
    model = (
        OdeModelBuilder()
        .add_parameter("k", 1.5)
        .add_derived("rate", fns.mass_action_1s, args=["x", "k"])
        .add_diff_eq("x", fn=fns.neg, args=["rate"], initial_value=2.0)
    )
    data = pd.DataFrame({"x": 2.0 * np.exp(-0.7 * T)}, index=T)
    with caplog.at_level(logging.WARNING):
        res = fit.time_course(
            model,
            p0={"k": 1.5},
            data=data,
            minimizer=NATIVE,
        ).unwrap_or_err()
    _assert_native(caplog)
    assert res.best_pars["k"] == pytest.approx(0.7, rel=1e-6)


def test_falls_back_to_scipy(caplog: pytest.LogCaptureFixture) -> None:
    def double(df: pd.DataFrame) -> pd.DataFrame:
        return df * 2

    res = _fit(caplog, data=_data() * 2, postprocess_fn=double)
    assert "instead of the compiled loop" in caplog.text
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-4)

    # Fitted initial values can't be expressed either
    caplog.clear()
    res = _fit(caplog, data=_data(), p0=P0 | {"x": 1.0})
    assert res.best_pars["x"] == pytest.approx(2.0, rel=1e-4)


def test_needs_default_residual_fn() -> None:
    def custom(updates: dict[str, float], settings: object) -> float:
        return time_course_residual(updates, settings)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="residual functions"):
        fit.time_course(
            _model(), p0=P0, data=_data(), minimizer=NATIVE, residual_fn=custom
        )


def test_unsupported_integrator_method_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    res = _fit(
        caplog,
        data=_data(),
        runner=KineticRunner(integrator=partial(Native, method="CVODE_BDF")),
    )
    assert "instead of the compiled loop" in caplog.text
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-4)


def test_steady_state_with_standard_scaling(caplog: pytest.LogCaptureFixture) -> None:
    # The scale of a Series is a single number
    model = (
        KineticModelBuilder()
        .add_parameters({"kf": 1.0, "kr": 0.5})
        .add_variables({"A": 1.0, "B": 0.0})
        .add_reaction(
            "vf", fns.mass_action_1s, args=["A", "kf"], stoichiometry={"A": -1, "B": 1}
        )
        .add_reaction(
            "vr", fns.mass_action_1s, args=["B", "kr"], stoichiometry={"A": 1, "B": -1}
        )
    )
    with caplog.at_level(logging.WARNING):
        res = fit.steady_state(
            model,
            p0={"kf": 1.0, "kr": 2.0},
            data=pd.Series({"A": 1 / 3, "vf": 2 / 3}),
            minimizer=NATIVE,
            transform="log",
        ).unwrap_or_err()
    _assert_native(caplog)
    assert res.best_pars["kf"] == pytest.approx(2.0, rel=1e-5)
    assert res.loss == pytest.approx(0.0, abs=1e-6)


def _abs_rate(x: float, k: float) -> float:
    return k * abs(x - 3.0)


def _max_rate(x: float, k: float) -> float:
    return max(k * x, 0.1)


@pytest.mark.parametrize("rate", [_abs_rate, _max_rate])
def test_abs_and_max_are_differentiated(
    caplog: pytest.LogCaptureFixture, rate: object
) -> None:
    def model() -> KineticModelBuilder:
        return (
            KineticModelBuilder()
            .add_parameters({"k": 0.4})
            .add_variables({"x": 2.0})
            .add_reaction("v", rate, args=["x", "k"], stoichiometry={"x": -1})  # type: ignore[arg-type]
        )

    data = Simulator(model()).simulate_time_course(T).get_result().unwrap_or_err()
    with caplog.at_level(logging.WARNING):
        res = fit.time_course(
            model(),
            p0={"k": 1.0},
            data=data.variables.loc[T],
            minimizer=NATIVE,
        ).unwrap_or_err()
    _assert_native(caplog)
    assert res.best_pars["k"] == pytest.approx(0.4, rel=1e-6)


def test_parameter_assigned_from_fitted_one_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"ka": 0.5, "kb": InitialAssignment(fn=fns.twice, args=["ka"])})
        .add_variables({"x": 2.0})
        .add_reaction(
            "v", fns.mass_action_1s, args=["x", "kb"], stoichiometry={"x": -1}
        )
    )
    data = Simulator(model).simulate_time_course(T).get_result().unwrap_or_err()
    with caplog.at_level(logging.WARNING):
        res = fit.time_course(
            model,
            p0={"ka": 1.0},
            data=data.variables.loc[T],
            minimizer=NATIVE,
        ).unwrap_or_err()
    assert "instead of the compiled loop" in caplog.text
    assert res.best_pars["ka"] == pytest.approx(0.5, rel=1e-4)


def test_fallback_leaves_model_at_best_parameters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def double(df: pd.DataFrame) -> pd.DataFrame:
        return df * 2

    res = _fit(caplog, data=_data() * 2, postprocess_fn=double)
    assert "instead of the compiled loop" in caplog.text
    for k, v in TRUE.items():
        assert res.model.get_parameter_values()[k] == pytest.approx(v, rel=1e-4)


def test_protocol_data_after_the_protocol_is_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    protocol = make_protocol([(2.0, {"k1": 0.5}), (2.0, {"k1": 1.0})])
    data = (
        Simulator(_model())
        .simulate_protocol_time_course(protocol, T[T <= 4.0])
        .get_result()
        .unwrap_or_err()
        .variables.reindex(T[T <= 4.0], method="nearest", tolerance=1e-9)
        .loc[:, ["x", "y"]]
    )
    late = pd.DataFrame({"x": [9.0], "y": [9.0]}, index=[5.0])
    with caplog.at_level(logging.WARNING):
        res = fit.protocol_time_course(
            _model(),
            p0={"k2": 0.7},
            data=pd.concat([data, late]),
            protocol=protocol,
            minimizer=NATIVE,
        ).unwrap_or_err()
    _assert_native(caplog)
    assert res.best_pars["k2"] == pytest.approx(2.0, rel=1e-6)


def _noisy_data() -> pd.DataFrame:
    data = _data(["x", "y"])
    rng = np.random.default_rng(1)
    return data + rng.normal(0, [0.01, 0.05], data.shape)


def test_gaussian_nll_per_observable_sigma(caplog: pytest.LogCaptureFixture) -> None:
    data = _noisy_data()
    loss = fit.GaussianNll(pd.Series({"x": 0.01, "y": 0.05}))
    native = _fit(caplog, data=data, loss_fn=loss, transform="log")
    _assert_native(caplog)
    scipy = fit.time_course(
        _model(),
        p0=P0,
        data=data,
        loss_fn=loss,
        minimizer=fit.LeastSquaresMinimizer(),
        transform="log",
    ).unwrap_or_err()
    # k2 is poorly determined by the noisier y, so MINPACK's stopping
    # criterion leaves it slightly further from the optimum than scipy
    for k in TRUE:
        assert native.best_pars[k] == pytest.approx(scipy.best_pars[k], rel=1e-4)
    assert native.loss == pytest.approx(scipy.loss, rel=1e-7)


def test_gaussian_nll_per_point_sigma_falls_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _noisy_data()
    sigma = pd.DataFrame(0.02, index=data.index, columns=data.columns)
    res = _fit(caplog, data=data, loss_fn=fit.GaussianNll(sigma), transform="log")
    assert "sigma per data point" in caplog.text
    assert np.isfinite(res.loss)


def test_relative_noise_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    loss = fit.GaussianNll(fit.Noise(absolute=0.01, relative=0.05))
    res = _fit(caplog, data=_noisy_data(), loss_fn=loss, transform="log")
    assert "relative noise and detection limits can't be compiled" in caplog.text
    assert np.isfinite(res.loss)


def test_priors_fall_back_to_scipy(caplog: pytest.LogCaptureFixture) -> None:
    from mxlpy.distributions import Normal  # noqa: PLC0415

    prior = {"k1": Normal(0.5, 0.1)}
    loss = fit.GaussianNll(0.02)
    native = _fit(caplog, data=_noisy_data(), prior=prior, loss_fn=loss)
    assert "priors and penalties can't be compiled" in caplog.text
    scipy = fit.time_course(
        _model(),
        p0=P0,
        data=_noisy_data(),
        prior=prior,
        loss_fn=loss,
        minimizer=fit.LeastSquaresMinimizer(method="lm"),
    ).unwrap_or_err()
    for k in TRUE:
        assert native.best_pars[k] == pytest.approx(scipy.best_pars[k], rel=1e-6)
    assert native.penalty == pytest.approx(scipy.penalty, rel=1e-6)


class _ChunkSpy:
    def __init__(self, lib: object) -> None:
        self._lib = lib
        self.chunks = 0
        self.freed = 0

    def __getattr__(self, name: str) -> object:
        return getattr(self._lib, name)

    def mxn_fit_chunk(self, maxfev: int) -> int:
        self.chunks += 1
        return self._lib.mxn_fit_chunk(maxfev)  # type: ignore[attr-defined]

    def mxn_fit_free(self) -> None:
        self.freed += 1
        self._lib.mxn_fit_free()  # type: ignore[attr-defined]


def test_cancelled_token_stops_the_compiled_fit(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = _ChunkSpy(_native._library())
    monkeypatch.setattr(_native, "_library", lambda: spy)
    token = parallel.CancelToken()
    token.cancel()
    with token, pytest.raises(parallel.Cancelled):
        _fit(caplog, data=_data())
    _assert_native(caplog)
    # Stopped before the first chunk, and the compiled fit was freed
    assert (spy.chunks, spy.freed) == (0, 1)

    # The native lock was released (an RLock, so check from another thread)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(_native_lock_is_free).result()

    res = _fit(caplog, data=_data())
    _assert_native(caplog)
    assert spy.chunks > 0
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)


def _native_lock_is_free() -> bool:
    if not _LOCK.acquire(blocking=False):
        return False
    _LOCK.release()
    return True


def _count_compiles(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    from mxlpy.integrators._native import llvm_backend  # noqa: PLC0415

    calls: list[object] = []
    original = llvm_backend.compile_model

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(args[0])
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(llvm_backend, "compile_model", counting)
    return calls


def test_second_fit_reuses_the_compiled_code(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, data = _model(), _data()
    with caplog.at_level(logging.WARNING):
        fit.time_course(model, p0=P0, data=data, minimizer=NATIVE).unwrap_or_err()
        calls = _count_compiles(monkeypatch)
        res = fit.time_course(model, p0=P0, data=data, minimizer=NATIVE)
        # A copy of the model: shared by content, as parallel workers do
        fit.time_course(_model(), p0=P0, data=data, minimizer=NATIVE).unwrap_or_err()
    _assert_native(caplog)
    assert calls == []
    for k, v in TRUE.items():
        assert res.unwrap_or_err().best_pars[k] == pytest.approx(v, rel=1e-6)


def test_fit_and_forward_sensitivities_share_the_sensitivity_system(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same fitted names in the same order are the same compiled code."""
    from mxlpy import forward_sensitivities  # noqa: PLC0415
    from mxlpy.integrators import int_native  # noqa: PLC0415

    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())
    model = _model()
    _fit(caplog, data=_data(["x", "y"]))
    _assert_native(caplog)
    calls = _count_compiles(monkeypatch)
    forward_sensitivities.time_course(
        model, T, list(P0), integrator=Native, method="forward"
    ).unwrap_or_err()
    assert calls == []
    keys = cast("list[tuple]", list(int_native._SHARED))
    assert [k[:3] for k in keys if k[0] == "native_forward"] == [
        ("native_forward", tuple(P0), 0)
    ]


def test_check_failures_are_retried_at_other_start_values(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks run at a fit's start values, which another fit may change."""
    from mxlpy.integrators import int_native  # noqa: PLC0415
    from mxlpy.integrators._native import compiled  # noqa: PLC0415

    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())
    check = compiled.check_tangents
    calls: list[int] = []

    def failing(*args: object, **kwargs: object) -> None:
        calls.append(1)
        if len(calls) == 1:
            msg = "not finite at y0"
            raise compiled.CheckFailed(msg)
        check(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(compiled, "check_tangents", failing)
    model, data = _model(), _data()
    with caplog.at_level(logging.WARNING):
        fit.time_course(model, p0=P0, data=data, minimizer=NATIVE).unwrap_or_err()
    assert "not finite at y0" in caplog.text
    # Same start values, same check: its failure is cached
    fit.time_course(model, p0=P0, data=data, minimizer=NATIVE).unwrap_or_err()
    assert len(calls) == 1
    caplog.clear()
    p0 = {k: v * 1.1 for k, v in P0.items()}
    with caplog.at_level(logging.WARNING):
        res = fit.time_course(model, p0=p0, data=data, minimizer=NATIVE)
    assert len(calls) == 2
    _assert_native(caplog)
    for k, v in TRUE.items():
        assert res.unwrap_or_err().best_pars[k] == pytest.approx(v, rel=1e-6)
