# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import dataclasses
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    InitialAssignment,
    KineticModelBuilder,
    OdeModelBuilder,
    Scipy,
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
from mxlpy.integrators._native.compiled import NativeUnsupported
from mxlpy.integrators.int_native import _LOCK
from mxlpy.runners import KineticRunner
from mxlpy.types import FitFailure

pytestmark = pytest.mark.skipif(
    problem("llvm") is not None and problem("wasm") is not None,
    reason="needs a Native backend (mxlpy[native] or mxlpy[native-wasm])",
)
_NEEDS = {
    "llvm": "needs the llvm backend (mxlpy[native])",
    "wasm": "needs the wasm backend (wasmtime and solvers.wasm)",
}
BACKENDS = [
    pytest.param(b, marks=pytest.mark.skipif(problem(b) is not None, reason=why))
    for b, why in _NEEDS.items()
]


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


@dataclasses.dataclass
class _Backend:
    name: str
    # The backend of every compiled fit that started
    runs: list[str] = dataclasses.field(default_factory=list)


@pytest.fixture(params=BACKENDS)
def backend(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> _Backend:
    """Fit on this backend: Native's "auto" picks it, and `_run` records each run."""
    from mxlpy.integrators import int_native  # noqa: PLC0415

    b = _Backend(request.param)
    monkeypatch.setattr(int_native, "_pick_backend", lambda: b.name)
    run = _native._run

    def recording(p: _native._Problem, **kwargs: Any) -> tuple[int, Any]:
        b.runs.append(p.backend)
        return run(p, **kwargs)

    monkeypatch.setattr(_native, "_run", recording)
    return b


def _assert_native(caplog: pytest.LogCaptureFixture, backend: _Backend) -> None:
    """The compiled loop ran on the backend, no silent scipy fallback."""
    assert "instead of the compiled loop" not in caplog.text
    assert backend.runs
    assert set(backend.runs) == {backend.name}


@pytest.mark.parametrize("transform", [None, "log"])
@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_time_course_with_derived_target(
    caplog: pytest.LogCaptureFixture,
    transform: str | None,
    method: str,
    backend: _Backend,
) -> None:
    res = _fit(
        caplog,
        data=_data(),
        transform=transform,
        runner=KineticRunner(integrator=partial(Native, method=method)),  # type: ignore[arg-type]
    )
    _assert_native(caplog, backend)
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)
    # The reported loss is the fit's own loss function
    assert res.loss == pytest.approx(0.0, abs=1e-5)


def test_missing_constant_and_replicate_data(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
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
    _assert_native(caplog, backend)
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)


def test_matches_scipy_least_squares_on_noisy_data(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
    data = _data(["x", "y"])
    rng = np.random.default_rng(1)
    data += rng.normal(0, 0.01, data.shape)
    native = _fit(caplog, data=data, transform="log")
    _assert_native(caplog, backend)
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


def test_steady_state(caplog: pytest.LogCaptureFixture, backend: _Backend) -> None:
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
    _assert_native(caplog, backend)
    assert res.best_pars["kf"] == pytest.approx(2.0, rel=1e-5)
    assert res.best_pars["kr"] == pytest.approx(1.0, rel=1e-5)


def test_protocol_time_course(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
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
    _assert_native(caplog, backend)
    assert res.best_pars["k2"] == pytest.approx(2.0, rel=1e-6)


def test_ode_model_builder(caplog: pytest.LogCaptureFixture, backend: _Backend) -> None:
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
    _assert_native(caplog, backend)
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
    from mxlpy.integrators import Scipy  # noqa: PLC0415

    res = _fit(
        caplog,
        data=_data(),
        runner=KineticRunner(integrator=partial(Scipy, method="BDF")),  # type: ignore[arg-type]
    )
    assert "instead of the compiled loop" in caplog.text
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-4)


@pytest.mark.parametrize("method", ["CVODE_BDF", "CVODE_Adams"])
def test_cvode_fits_match_radau(
    caplog: pytest.LogCaptureFixture, backend: _Backend, method: str
) -> None:
    """The compiled CVODE (CVODES sensitivities) fits like Radau.

    Error: relative difference of each fitted parameter. lmder stops at one of
    two points 1.8e-6 apart on this problem, depending on the integration
    error: Radau itself does at rtol 1e-10 and 1e-12 (llvm), so the bound is
    lmder's stopping tolerance, not the solvers'.
    """
    kwargs = {"data": _noisy_data(), "loss_fn": fit.GaussianNll(0.02)}
    tol = {"rtol": 1e-10, "atol": 1e-12}
    radau = _fit(caplog, **kwargs, runner=_runner(method="Radau", **tol))
    got = _fit(caplog, **kwargs, runner=_runner(method=method, **tol))
    _assert_native(caplog, backend)
    for k, v in radau.best_pars.items():
        assert got.best_pars[k] == pytest.approx(v, rel=1e-5)


def test_sundials_fits_with_the_compiled_cvode() -> None:
    sundials = pytest.importorskip("mxlpy.integrators.int_sundials").Sundials
    runner = KineticRunner(integrator=partial(sundials, rtol=1e-9, atol=1e-11))  # type: ignore[arg-type]
    _, solver, rtol, atol = _native._solver_settings(runner)
    assert (solver, rtol, atol) == (_native.SOLVERS["CVODE_BDF"], 1e-9, 1e-11)
    adams = KineticRunner(integrator=partial(sundials, method="Adams"))  # type: ignore[arg-type]
    _, solver, rtol, atol = _native._solver_settings(adams)
    expected = (_native.SOLVERS["CVODE_Adams"], sundials.rtol, sundials.atol)
    assert (solver, rtol, atol) == expected


def test_steady_state_with_standard_scaling(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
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
    _assert_native(caplog, backend)
    assert res.best_pars["kf"] == pytest.approx(2.0, rel=1e-5)
    assert res.loss == pytest.approx(0.0, abs=1e-6)


def _abs_rate(x: float, k: float) -> float:
    return k * abs(x - 3.0)


def _max_rate(x: float, k: float) -> float:
    return max(k * x, 0.1)


@pytest.mark.parametrize("rate", [_abs_rate, _max_rate])
def test_abs_and_max_are_differentiated(
    caplog: pytest.LogCaptureFixture, rate: object, backend: _Backend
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
    _assert_native(caplog, backend)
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
    caplog: pytest.LogCaptureFixture, backend: _Backend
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
    _assert_native(caplog, backend)
    assert res.best_pars["k2"] == pytest.approx(2.0, rel=1e-6)


def _noisy_data() -> pd.DataFrame:
    data = _data(["x", "y"])
    rng = np.random.default_rng(1)
    return data + rng.normal(0, [0.01, 0.05], data.shape)


def test_gaussian_nll_per_observable_sigma(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
    data = _noisy_data()
    loss = fit.GaussianNll(pd.Series({"x": 0.01, "y": 0.05}))
    native = _fit(caplog, data=data, loss_fn=loss, transform="log")
    _assert_native(caplog, backend)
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


def _scipy_map(**kwargs: object) -> fit.Fit:
    """The reference: scipy's lm at a tight tolerance from the same start."""
    defaults: dict[str, object] = {
        "p0": P0,
        "data": _noisy_data(),
        "minimizer": fit.LeastSquaresMinimizer(method="lm", tol=1e-10),
    }
    return fit.time_course(_model(), **(defaults | kwargs)).unwrap_or_err()  # type: ignore[arg-type]


def _prior_case(case: str) -> dict[str, object]:
    from mxlpy.distributions import (  # noqa: PLC0415
        LogNormal,
        Normal,
        SoftBounds,
        Uniform,
    )
    from mxlpy.fit.penalties import _FixedPenalty  # noqa: PLC0415

    nll = fit.GaussianNll(0.02)
    cases: dict[str, dict[str, object]] = {
        "normal_linear": {"prior": {"k1": Normal(0.5, 0.1)}, "loss_fn": nll},
        "lognormal_log": {
            "prior": {"k1": LogNormal(np.log(0.4), 0.2)},
            "loss_fn": nll,
            "transform": "log",
        },
        # true k2 = 2 lies below the flat region: active at the optimum
        "softbounds_active": {
            "prior": {"k2": SoftBounds(3.0, 5.0, 0.1, log=True)},
            "loss_fn": nll,
            "transform": "log",
        },
        "uniform_inactive": {"prior": {"k1": Uniform(0.1, 2.0)}, "loss_fn": nll},
        # Python keeps the constant row of the fixed k2, the compiled loop doesn't
        "partly_fixed": {
            "penalty": _FixedPenalty(
                fit.PriorPenalty({"k1": Normal(0.5, 0.1), "k2": Normal(1.0, 0.5)}),
                {"k2": 2.5},
            ),
            "loss_fn": nll,
        },
        "weight": {
            "penalty": fit.PriorPenalty({"k1": Normal(0.6, 0.1)}, weight=3.0),
            "loss_fn": nll,
        },
        # squares factor 2 / n instead of 1
        "mean_squared": {
            "penalty": fit.PriorPenalty({"k1": Normal(0.6, 0.1)}, weight=1e-3),
            "loss_fn": fit.mean_squared,
        },
    }
    return cases[case]


@pytest.mark.parametrize(
    "case",
    [
        "normal_linear",
        "lognormal_log",
        "softbounds_active",
        "uniform_inactive",
        "partly_fixed",
        "weight",
        "mean_squared",
    ],
)
def test_priors_run_compiled_and_match_scipy(
    caplog: pytest.LogCaptureFixture, backend: _Backend, case: str
) -> None:
    kwargs = _prior_case(case)
    native = _fit(caplog, data=_noisy_data(), **kwargs)
    _assert_native(caplog, backend)
    scipy = _scipy_map(**kwargs)
    assert native.penalty > 0 or case == "uniform_inactive"
    objective = native.loss + native.penalty
    assert objective == pytest.approx(scipy.loss + scipy.penalty, rel=1e-6)
    for k in TRUE:
        assert native.best_pars[k] == pytest.approx(scipy.best_pars[k], rel=1e-5)


def test_map_inside_a_flat_prior_region(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
    from mxlpy.distributions import SoftBounds  # noqa: PLC0415

    kwargs: dict[str, object] = {
        "prior": {"k1": SoftBounds(0.2, 0.9, 0.05)},
        "loss_fn": fit.GaussianNll(0.02),
    }
    native = _fit(caplog, data=_noisy_data(), **kwargs)
    _assert_native(caplog, backend)
    scipy = _scipy_map(**kwargs)
    assert native.loss + native.penalty == pytest.approx(
        scipy.loss + scipy.penalty, rel=1e-6
    )
    assert 0.2 <= native.best_pars["k1"] <= 0.9


def test_binding_hard_box_ends_on_it_with_a_warning(
    caplog: pytest.LogCaptureFixture, backend: _Backend
) -> None:
    """True k1 = 0.5 lies above the box: every step out of it is rejected.

    No parity with scipy: Levenberg-Marquardt approaches the bound
    asymptotically, so where it stops depends on its step history.
    """
    from mxlpy.distributions import Uniform  # noqa: PLC0415

    res = _fit(
        caplog,
        data=_noisy_data(),
        p0={"k1": 0.3, "k2": 0.7},
        prior={"k1": Uniform(0.1, 0.4)},
        loss_fn=fit.GaussianNll(0.02),
    )
    _assert_native(caplog, backend)
    assert 0.1 <= res.best_pars["k1"] <= 0.4
    assert res.best_pars["k1"] == pytest.approx(0.4, rel=1e-5)
    assert "edge of the support of the prior of 'k1'" in caplog.text


# 0.34 and 0.152: exp, log10 and 10** of the bound land a ULP above it
@pytest.mark.parametrize("hi", [0.4, 0.34, 0.152])
@pytest.mark.parametrize("transform", [None, "log"])
def test_boundary_map_matches_scipy_with_bounds(
    caplog: pytest.LogCaptureFixture,
    backend: _Backend,
    transform: str | None,
    hi: float,
) -> None:
    """A MAP on a Uniform's bound: lmder_bc ends on it, like scipy's bounded trf.

    Against `least_squares(method="trf", bounds=...)` at a tight tolerance.
    Errors: relative, of the objective (1.8e-9 to 1.6e-8 measured: lmder's
    ftol 1.49e-8 bounds the relative reduction per step, not the distance to
    the optimum) and of each fitted parameter (k2 3.5e-5: the objective is
    flat along it to ftol).
    """
    from mxlpy.distributions import Uniform  # noqa: PLC0415

    data, nll = _noisy_data(), fit.GaussianNll(0.02)
    p0 = {"k1": 0.12, "k2": 0.7}
    native = _fit(
        caplog,
        data=data,
        p0=p0,
        prior={"k1": Uniform(0.1, hi)},
        loss_fn=nll,
        transform=transform,
    )
    _assert_native(caplog, backend)
    assert native.best_pars["k1"] == pytest.approx(hi, rel=1e-15)
    assert native.best_pars["k1"] <= hi
    scipy = fit.time_course(
        _model(),
        p0=p0,
        data=data,
        loss_fn=nll,
        bounds={"k1": (0.1, hi)},
        minimizer=fit.LeastSquaresMinimizer(method="trf", tol=1e-12),
    ).unwrap_or_err()
    assert native.loss + native.penalty == pytest.approx(scipy.loss, rel=1e-7)
    for k, v in scipy.best_pars.items():
        assert native.best_pars[k] == pytest.approx(v, rel=1e-4)


@pytest.mark.parametrize("transform", [None, "log"])
def test_start_outside_the_support_fails(
    caplog: pytest.LogCaptureFixture, backend: _Backend, transform: str | None
) -> None:
    from mxlpy.distributions import Uniform  # noqa: PLC0415

    with caplog.at_level(logging.WARNING):
        res = fit.time_course(
            _model(),
            p0=P0,
            data=_noisy_data(),
            prior={"k1": Uniform(0.1, 1.0)},  # p0 k1 = 1.5
            loss_fn=fit.GaussianNll(0.02),
            minimizer=NATIVE,
            transform=transform,  # type: ignore[arg-type]
        )
    assert isinstance(res.value, FitFailure)
    assert "p0 of 'k1' lies outside the support of its prior" in str(
        res.value.extra_info
    )
    assert "instead of the compiled loop" not in caplog.text
    assert not backend.runs  # rejected before the compiled loop


def test_edge_warning_is_relative_to_the_bound() -> None:
    box = _native._PriorRow("k", 0, 0, 1e-9, 1e-5, 0.0, 1.0)
    assert not box.at_edge(1e-7)  # mid-box on a log scale
    assert box.at_edge(1e-9 * (1 + 1e-7))
    assert box.at_edge(1e-5 * (1 - 1e-7))
    at_zero = _native._PriorRow("k", 0, 0, 0.0, 2.0, 0.0, 1.0)
    assert at_zero.at_edge(1e-6)
    assert not at_zero.at_edge(1e-3)
    assert not _native._PriorRow("k", 0, 0, 1.0, 2.0, 0.5, 1.0).at_edge(1.0)


@pytest.mark.parametrize("edge", ["lower", "upper"])
def test_start_on_a_box_edge_is_legal(
    caplog: pytest.LogCaptureFixture, backend: _Backend, edge: str
) -> None:
    """Also log-fitted, where exp(ln(theta)) can round out of the box."""
    from mxlpy.distributions import Uniform  # noqa: PLC0415

    lo, hi = 0.3, 0.7
    kwargs: dict[str, object] = {
        "p0": {"k1": lo if edge == "lower" else hi, "k2": 0.7},
        "prior": {"k1": Uniform(lo, hi)},
        "loss_fn": fit.GaussianNll(0.02),
    }
    res = _fit(caplog, data=_noisy_data(), transform="log", **kwargs)
    _assert_native(caplog, backend)
    # The box is inactive at the optimum (k1 = 0.5)
    scipy = _scipy_map(**kwargs)
    for k in TRUE:
        assert res.best_pars[k] == pytest.approx(scipy.best_pars[k], rel=1e-5)


def _laplace() -> dict[str, object]:
    from mxlpy.distributions import Laplace  # noqa: PLC0415

    return {"prior": {"k1": Laplace(0.5, 0.1)}}


def _beta() -> dict[str, object]:
    from mxlpy.distributions import Beta  # noqa: PLC0415

    # p0 inside its support (0, 1)
    return {"prior": {"k1": Beta(2.0, 3.0)}, "p0": {"k1": 0.4, "k2": 0.7}}


def _l1() -> dict[str, object]:
    return {"penalty": fit.L1Penalty(["k1"], weight=1e-3)}


@dataclasses.dataclass(frozen=True)
class _Ridge:
    """A custom Penalty with residuals: (k1 - k2)^2 / 2."""

    names: tuple[str, ...] = ("k1", "k2")

    def __call__(self, values: np.ndarray) -> float:
        return float(0.5 * (values[0] - values[1]) ** 2)

    def residuals(self, values: np.ndarray) -> np.ndarray:
        return np.array([values[0] - values[1]])


def _custom() -> dict[str, object]:
    return {"penalty": _Ridge()}


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (_laplace, "the prior of 'k1' (Laplace) can't be compiled"),
        (_beta, "the prior of 'k1' (Beta) can't be compiled"),
        (_l1, "the penalty L1Penalty can't be compiled"),
        (_custom, "the penalty _Ridge can't be compiled"),
    ],
)
def test_other_priors_and_penalties_fall_back_to_scipy(
    caplog: pytest.LogCaptureFixture, make: Any, reason: str
) -> None:
    kwargs = make() | {"loss_fn": fit.GaussianNll(0.02)}
    native = _fit(caplog, data=_noisy_data(), **kwargs)
    assert (
        f"Fitting with scipy instead of the compiled loop, as {reason}" in caplog.text
    )
    scipy = fit.time_course(
        _model(),
        **({"p0": P0, "data": _noisy_data()} | kwargs),  # type: ignore[arg-type]
        minimizer=fit.LeastSquaresMinimizer(method="lm"),
    ).unwrap_or_err()
    for k in TRUE:
        assert native.best_pars[k] == pytest.approx(scipy.best_pars[k], rel=1e-6)
    assert native.penalty == pytest.approx(scipy.penalty, rel=1e-6)


class _ChunkSpy:
    """Counts the chunks and frees of the backends' fit adapters."""

    def __init__(self) -> None:
        self.chunks = 0
        self.freed = 0

    def wrap(self, adapter: Any) -> Any:
        spy = self
        chunk, free = adapter.chunk, adapter.free

        def counting_chunk(maxfev: int) -> int:
            spy.chunks += 1
            return chunk(maxfev)

        def counting_free() -> None:
            spy.freed += 1
            free()

        adapter.chunk, adapter.free = counting_chunk, counting_free
        return adapter


def test_cancelled_token_stops_the_compiled_fit(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    spy = _ChunkSpy()
    adapter = _native._adapter
    token = parallel.CancelToken()

    def cancelling_adapter(b: str) -> Any:
        # Cancelled as the compiled fit starts: earlier stops the solve in _data()
        token.cancel()
        return spy.wrap(adapter(b))

    monkeypatch.setattr(_native, "_adapter", cancelling_adapter)
    with token, pytest.raises(parallel.Cancelled):
        _fit(caplog, data=_data())
    _assert_native(caplog, backend)
    # Stopped before the first chunk, and the compiled fit was freed
    assert (spy.chunks, spy.freed) == (0, 1)

    # The native lock was released (an RLock, so check from another thread)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(_native_lock_is_free).result()

    res = _fit(caplog, data=_data())
    _assert_native(caplog, backend)
    assert spy.chunks > 0
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)


class _CancelAfter(parallel.CancelToken):
    """Cancels itself at its `at`-th poll of `cancelled` (the compiled loop polls it)."""

    def __init__(self, at: int) -> None:
        super().__init__()
        self.at = at
        self.polls = 0

    @property
    def cancelled(self) -> bool:
        self.polls += 1
        if self.polls >= self.at:
            self.cancel()
        return cast(bool, parallel.CancelToken.cancelled.fget(self))  # type: ignore[attr-defined]


def test_cancel_inside_a_chunk_stops_within_one_evaluation(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    """The compiled loop polls the token after every evaluation, not per chunk of 100."""
    spy = _ChunkSpy()
    adapter = _native._adapter
    monkeypatch.setattr(_native, "_adapter", lambda b: spy.wrap(adapter(b)))
    # Poll 1 is mxn_fit_init's residual, so 8 is a few evaluations into chunk 1
    token = _CancelAfter(at=8)
    with token, pytest.raises(parallel.Cancelled):
        _fit(caplog, data=_data())
    _assert_native(caplog, backend)
    # Not one evaluation after the poll that cancelled, inside the first chunk
    assert token.polls == 8
    assert (spy.chunks, spy.freed) == (1, 1)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(_native_lock_is_free).result()

    # Unregistered after the fit: a later fit runs to the optimum
    res = _fit(caplog, data=_data())
    _assert_native(caplog, backend)
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)


def _native_lock_is_free() -> bool:
    if not _LOCK.acquire(blocking=False):
        return False
    _LOCK.release()
    return True


def _count_compiles(monkeypatch: pytest.MonkeyPatch, backend: str) -> list[object]:
    from mxlpy.integrators._native.compiled import backend_module  # noqa: PLC0415

    module = backend_module(backend)
    calls: list[object] = []
    original = module.compile_model

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "compile_model", counting)
    return calls


def test_second_fit_reuses_the_compiled_code(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    model, data = _model(), _data()
    with caplog.at_level(logging.WARNING):
        fit.time_course(model, p0=P0, data=data, minimizer=NATIVE).unwrap_or_err()
        calls = _count_compiles(monkeypatch, backend.name)
        res = fit.time_course(model, p0=P0, data=data, minimizer=NATIVE)
        # A copy of the model: shared by content, as parallel workers do
        fit.time_course(_model(), p0=P0, data=data, minimizer=NATIVE).unwrap_or_err()
    _assert_native(caplog, backend)
    assert calls == []
    for k, v in TRUE.items():
        assert res.unwrap_or_err().best_pars[k] == pytest.approx(v, rel=1e-6)


def test_fit_and_forward_sensitivities_share_the_sensitivity_system(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, backend: _Backend
) -> None:
    """The same fitted names in the same order are the same compiled code."""
    from mxlpy import forward_sensitivities  # noqa: PLC0415
    from mxlpy.integrators import int_native  # noqa: PLC0415

    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())
    model = _model()
    _fit(caplog, data=_data(["x", "y"]))
    _assert_native(caplog, backend)
    calls = _count_compiles(monkeypatch, backend.name)
    forward_sensitivities.time_course(
        model, T, list(P0), integrator=Native, method="forward"
    ).unwrap_or_err()
    assert calls == []
    keys = cast("list[tuple]", list(int_native._SHARED))
    assert [k[:3] for k in keys if k[0] == "native_forward"] == [
        ("native_forward", tuple(P0), 0)
    ]


def test_check_failures_are_retried_at_other_start_values(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, backend: _Backend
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
    # The scipy fallback would check Native's sensitivities of its own
    runner = KineticRunner(integrator=Scipy)
    fit_ = partial(fit.time_course, data=data, minimizer=NATIVE, runner=runner)
    with caplog.at_level(logging.WARNING):
        fit_(model, p0=P0).unwrap_or_err()
    assert "not finite at y0" in caplog.text
    # Same start values, same check: its failure is cached
    fit_(model, p0=P0).unwrap_or_err()
    assert len(calls) == 1
    caplog.clear()
    p0 = {k: v * 1.1 for k, v in P0.items()}
    with caplog.at_level(logging.WARNING):
        res = fit_(model, p0=p0)
    assert len(calls) == 2
    _assert_native(caplog, backend)
    for k, v in TRUE.items():
        assert res.unwrap_or_err().best_pars[k] == pytest.approx(v, rel=1e-6)


###############################################################################
# Backend selection, both backends' entry points, parity, traps
###############################################################################


def _runner(**kwargs: object) -> KineticRunner:
    return KineticRunner(integrator=partial(Native, **kwargs))  # type: ignore[arg-type]


def test_backend_follows_the_runners_native_integrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mxlpy.integrators import int_native  # noqa: PLC0415
    from mxlpy.integrators._native import backends  # noqa: PLC0415

    monkeypatch.setattr(backends, "problem", lambda _: None)
    monkeypatch.setattr(int_native, "_pick_backend", lambda: "picked")
    for name in ("llvm", "wasm"):
        assert _native._solver_settings(_runner(backend=name))[0] == name
    assert _native._solver_settings(_runner())[0] == "picked"
    # Other integrators take Native's order too, whatever their own keywords
    assert _native._solver_settings(KineticRunner())[0] == "picked"


def test_other_integrators_keep_their_method_and_tolerances() -> None:
    from mxlpy.integrators import Scipy  # noqa: PLC0415

    runner = KineticRunner(integrator=partial(Scipy, rtol=1e-10, atol=1e-12))  # type: ignore[arg-type]
    _, solver, rtol, atol = _native._solver_settings(runner)
    assert (solver, rtol, atol) == (_native.SOLVERS[Native.method], 1e-10, 1e-12)
    bdf = KineticRunner(integrator=partial(Scipy, method="BDF"))  # type: ignore[arg-type]
    with pytest.raises(NativeUnsupported, match="not 'BDF'"):
        _native._solver_settings(bdf)


def test_named_unusable_backend_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from mxlpy.integrators._native import backends  # noqa: PLC0415

    monkeypatch.setattr(backends, "problem", lambda b: f"{b} is broken")
    with pytest.raises(ImportError, match="Native's wasm backend can't be used"):
        _native._solver_settings(_runner(backend="wasm"))


def test_no_working_backend_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    from mxlpy.integrators import int_native  # noqa: PLC0415

    def broken() -> str:
        msg = "None of Native's installed backends can be used"
        raise ImportError(msg)

    monkeypatch.setattr(int_native, "_pick_backend", broken)
    with pytest.raises(NativeUnsupported, match="None of Native's"):
        _native._solver_settings(_runner())


_FIT_FUNCTIONS = [
    "mxn_fit_set_fns",
    "mxn_fit_set_cancel_fn",
    "mxn_fit_set_priors",
    "mxn_fit_init",
    "mxn_fit_chunk",
    "mxn_fit_residual_norm",
    "mxn_fit_params",
    "mxn_fit_free",
]


@pytest.mark.skipif(
    problem("llvm") is not None or problem("wasm") is not None,
    reason="needs both backends",
)
def test_both_backends_call_the_same_entry_points() -> None:
    """Catches one backend drifting when a signature changes."""
    import ctypes as ct  # noqa: PLC0415

    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    lib, rt = _native._library(), _runtime()
    for name in _FIT_FUNCTIONS:
        params = rt.solver[name].type(rt.store).params
        assert len(params) == len(getattr(lib, name).argtypes), name

    # The one argument list matches the ctypes signature kind by kind
    p = _native._Problem(
        backend="llvm", y0=np.ones(2), pars=np.ones(2), theta=[0], log=[0],
        target_kind=[0], target_index=[0], target_scale=[1.0], ovr_idx=[],
        exp_kind=0, seg_t_end=[1.0], seg_ovr=np.zeros(0), data_t=np.ones(1),
        data_y=np.ones(1), n_derived=0,
    )  # fmt: skip
    args = _native._init_args(p, solver=0, rtol=1e-8, atol=1e-8, ss_tol=1e-6)
    kinds = {
        ct.c_int: "i",
        ct.c_double: "d",
        ct.POINTER(ct.c_int): "ints",
        ct.POINTER(ct.c_double): "doubles",
    }
    assert [k for k, _ in args] == [kinds[t] for t in lib.mxn_fit_init.argtypes]
    priors = _native._prior_args(p)
    assert [k for k, _ in priors] == [kinds[t] for t in lib.mxn_fit_set_priors.argtypes]


def _residual_norm(p: _native._Problem, pars: np.ndarray, **settings: Any) -> float:
    """The compiled residual norm of `p` at `pars`, by p's backend."""
    q = dataclasses.replace(p, pars=pars)
    adapter = _native._adapter(q.backend)
    with _LOCK:
        adapter.set_fns([f.address for f in q.compiled] + [0] * (4 - len(q.compiled)))
        assert adapter.init(_native._init_args(q, **settings)) == 0
        try:
            return adapter.residual_norm()
        finally:
            adapter.free()


def _parity_case(case: str) -> tuple[KineticModelBuilder, dict[str, Any]]:
    """A fit with a derived target, on noisy data so the optimum isn't zero."""
    rng = np.random.default_rng(3)
    if case == "steady_state":
        model = (
            KineticModelBuilder()
            .add_parameters({"kf": 1.0, "kr": 0.5})
            .add_variables({"A": 1.0, "B": 0.0})
            .add_reaction(
                "vf",
                fns.mass_action_1s,
                args=["A", "kf"],
                stoichiometry={"A": -1, "B": 1},
            )
            .add_reaction(
                "vr",
                fns.mass_action_1s,
                args=["B", "kr"],
                stoichiometry={"A": 1, "B": -1},
            )
        )
        # More observables than parameters, so the noise leaves a residual
        data = pd.Series({"A": 1 / 3, "B": 2 / 3, "vf": 2 / 3, "vr": 2 / 3})
        data += rng.normal(0, 0.01, len(data))
        return model, {"p0": {"kf": 1.0, "kr": 2.0}, "data": data, "transform": "log"}
    if case == "protocol":
        protocol = make_protocol([(2.0, {"k1": 0.5}), (4.0, {"k1": 1.0})])
        data = (
            Simulator(_model())
            .simulate_protocol_time_course(protocol, T)
            .get_result()
            .unwrap_or_err()
            .get_combined()
            .reindex(T, method="nearest", tolerance=1e-9)
            .loc[:, ["x", "y", "v2"]]
        )
        data += rng.normal(0, 0.01, data.shape)
        return _model(), {"p0": {"k2": 0.7}, "data": data, "protocol": protocol}
    data = _data() + rng.normal(0, 0.01, (len(T), 3))
    return _model(), {"p0": P0, "data": data}


@pytest.mark.skipif(
    problem("llvm") is not None or problem("wasm") is not None,
    reason="needs both backends",
)
@pytest.mark.parametrize("case", ["time_course", "steady_state", "protocol"])
@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_llvm_and_wasm_fits_agree(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    method: str,
) -> None:
    runs: dict[str, tuple[_native._Problem, dict[str, Any]]] = {}
    run = _native._run

    def recording(p: _native._Problem, **kwargs: Any) -> tuple[int, Any]:
        runs[p.backend] = (p, kwargs)
        return run(p, **kwargs)

    monkeypatch.setattr(_native, "_run", recording)
    fits = {}
    for name in ("llvm", "wasm"):
        model, kwargs = _parity_case(case)
        entry = {
            "time_course": fit.time_course,
            "steady_state": fit.steady_state,
            "protocol": fit.protocol_time_course,
        }[case]
        with caplog.at_level(logging.WARNING):
            fits[name] = entry(
                model,  # type: ignore[arg-type]
                **kwargs,
                minimizer=NATIVE,
                runner=_runner(backend=name, method=method),
            ).unwrap_or_err()
        assert "instead of the compiled loop" not in caplog.text
    assert set(runs) == {"llvm", "wasm"}
    # Derived targets are what covers the compiled derived functions
    assert all(p.n_derived for p, _ in runs.values())

    llvm, wasm = fits["llvm"], fits["wasm"]
    assert wasm.loss == pytest.approx(llvm.loss, rel=1e-6)
    for k, v in llvm.best_pars.items():
        assert wasm.best_pars[k] == pytest.approx(v, rel=1e-5)
    # Both backends' residuals at the llvm optimum: integrator noise, not the path
    norms = []
    for p, kwargs in runs.values():
        pars = p.pars.copy()
        pars[p.theta] = [llvm.best_pars[k] for k in _parity_case(case)[1]["p0"]]
        settings = {k: v for k, v in kwargs.items() if k != "max_nfev"}
        norms.append(_residual_norm(p, pars, **settings))
    assert norms[0] > 0
    assert norms[1] == pytest.approx(norms[0], rel=1e-6)


def _wasm_values() -> np.ndarray:
    integrator = partial(Native, backend="wasm")
    res = Simulator(_model(), integrator=integrator).simulate_time_course(T)  # type: ignore[arg-type]
    return res.get_result().unwrap_or_err().variables.to_numpy()


@pytest.mark.skipif(problem("wasm") is not None, reason=_NEEDS["wasm"])
def test_wasm_trap_rebuilds_the_runtime(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    def wasm_fit() -> fit.Fit:
        with caplog.at_level(logging.WARNING):
            return fit.time_course(
                _model(),
                p0=P0,
                data=_data(),
                minimizer=NATIVE,
                runner=_runner(backend="wasm"),
            ).unwrap_or_err()

    values, before = _wasm_values(), wasm_fit()
    assert "instead of the compiled loop" not in caplog.text
    rt = _runtime()
    generation = rt.generation

    set_fns = _native._WasmFit.set_fns

    def out_of_range(self: _native._WasmFit, pointers: list[int]) -> None:
        # Table indices past its end: the first call_indirect traps
        bad = rt.table.size(rt.store) + 10
        set_fns(self, [bad if p else 0 for p in pointers])

    with monkeypatch.context() as m:
        m.setattr(_native._WasmFit, "set_fns", out_of_range)
        trapped = wasm_fit()
    # That fit fell back to scipy, on a fresh instance
    assert (
        "Fitting with scipy instead of the compiled loop, as the wasm backend trapped"
        in caplog.text
    )
    assert rt.generation == generation + 1
    for k, v in TRUE.items():
        assert trapped.best_pars[k] == pytest.approx(v, rel=1e-4)

    # The cached compiled code runs again in the new instance, unchanged
    caplog.clear()
    np.testing.assert_array_equal(_wasm_values(), values)
    after = wasm_fit()
    assert "instead of the compiled loop" not in caplog.text
    assert after.best_pars == before.best_pars
    assert rt.generation == generation + 1


@pytest.mark.skipif(problem("wasm") is not None, reason=_NEEDS["wasm"])
def test_wasm_trap_in_a_chunk_frees_nothing_into_the_new_instance(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    rt = _runtime()
    generation = rt.generation
    calls: list[str] = []
    call_wasm = _native.call_wasm  # pyright: ignore[reportPrivateImportUsage]

    def recording(runtime: Any, name: str, args: list[Any]) -> Any:
        calls.append(name)
        return call_wasm(runtime, name, args)

    chunk = _native._WasmFit.chunk

    def trapping_chunk(self: _native._WasmFit, maxfev: int) -> int:
        # Out-of-range table indices after init: lmder's first call_indirect traps
        bad = rt.table.size(rt.store) + 10
        self.set_fns([bad, bad, 0, 0])
        return chunk(self, maxfev)

    monkeypatch.setattr(_native, "call_wasm", recording)
    monkeypatch.setattr(_native._WasmFit, "chunk", trapping_chunk)
    with caplog.at_level(logging.WARNING):
        res = fit.time_course(
            _model(),
            p0=P0,
            data=_data(),
            minimizer=NATIVE,
            runner=_runner(backend="wasm"),
        ).unwrap_or_err()
    assert "as the wasm backend trapped" in caplog.text
    assert rt.generation == generation + 1
    # The trap came from the chunk, and the dead fit wasn't freed into the new instance
    assert calls[-1] == "mxn_fit_chunk"
    assert "mxn_fit_free" not in calls
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-4)


@pytest.mark.skipif(problem("wasm") is not None, reason=_NEEDS["wasm"])
def test_wasm_trap_in_the_compile_checks_falls_back(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wasmtime as wt  # noqa: PLC0415

    from mxlpy.integrators import int_native  # noqa: PLC0415
    from mxlpy.integrators._native import compiled  # noqa: PLC0415

    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())
    check = compiled.check_tangents
    calls: list[int] = []

    def trapping(*args: object, **kwargs: object) -> None:
        calls.append(1)
        if len(calls) == 1:
            msg = "wasm trap: unreachable"
            raise wt.Trap(msg)
        check(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(compiled, "check_tangents", trapping)

    def wasm_fit() -> fit.Fit:
        with caplog.at_level(logging.WARNING):
            return fit.time_course(
                _model(),
                p0=P0,
                data=_data(),
                minimizer=NATIVE,
                runner=_runner(backend="wasm"),
            ).unwrap_or_err()

    res = wasm_fit()
    assert "as the wasm backend trapped (wasm trap: unreachable)" in caplog.text
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-4)
    # Not cached as unsupported: the next fit checks again and runs compiled
    caplog.clear()
    res = wasm_fit()
    assert "instead of the compiled loop" not in caplog.text
    for k, v in TRUE.items():
        assert res.best_pars[k] == pytest.approx(v, rel=1e-6)
