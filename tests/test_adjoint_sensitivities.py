# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import functools
import logging
import math
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    KineticModelBuilder,
    OdeModelBuilder,
    Simulator,
    adjoint_sensitivities,
    fit,
    fns,
    forward_sensitivities,
    make_protocol,
)
from mxlpy.adjoint_sensitivities import _native as native_adjoint
from mxlpy.distributions import Normal
from mxlpy.forward_sensitivities._core import _Derivatives, _output_names
from mxlpy.integrators import FallbackIntegrator, Scipy
from mxlpy.runners import KineticRunner, OdeRunner
from mxlpy.symbolic import jacobian
from mxlpy.symbolic.jacobian import (
    all_parameter_values,
    compile_derivatives,
    compile_rhs,
    compile_vjp,
    constant_values,
)
from mxlpy.types import DerivativeMethod, Derived, InitialAssignment

T = [0.5, 1.0, 2.0, 4.0]
RTOL = 1e-5


def _chain() -> KineticModelBuilder:
    """x -> y -> ; x(t) = 2 exp(-k1 t)."""
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 0.5, "k2": 2.0})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["x", "k1"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _reversible() -> KineticModelBuilder:
    """A <-> B with A + B conserved."""
    return (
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


def _michaelis_menten(s: float, vmax: float, km: float) -> float:
    return vmax * s / (km + s)


def _stiff() -> KineticModelBuilder:
    """Fast equilibrium A <-> B (rates 1e4) feeding a slow saturable sink."""
    return (
        KineticModelBuilder()
        .add_parameters({"kf": 1e4, "kr": 2e4, "vmax": 1.0, "km": 0.5})
        .add_variables({"A": 1.0, "B": 0.0})
        .add_reaction(
            "vf", fns.mass_action_1s, args=["A", "kf"], stoichiometry={"A": -1, "B": 1}
        )
        .add_reaction(
            "vr", fns.mass_action_1s, args=["B", "kr"], stoichiometry={"A": 1, "B": -1}
        )
        .add_reaction(
            "sink", _michaelis_menten, args=["B", "vmax", "km"], stoichiometry={"B": -1}
        )
    )


def _cotangents(columns: list[str], times: list[float], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(size=(len(times), len(columns))), index=times, columns=columns
    )


def _compare(
    model: KineticModelBuilder | OdeModelBuilder,
    w: pd.DataFrame,
    wrt: list[str],
    **kwargs: Any,
) -> None:
    adj = adjoint_sensitivities.time_course(model, w, wrt, method="adjoint", **kwargs)
    fwd = adjoint_sensitivities.time_course(model, w, wrt, method="forward", **kwargs)
    a, f = adj.unwrap_or_err(), fwd.unwrap_or_err()
    assert a.method in ("discrete_adjoint", "continuous_adjoint")
    assert f.method == "forward"
    np.testing.assert_allclose(
        a.gradient, f.gradient, rtol=RTOL, atol=RTOL * np.abs(f.gradient).max()
    )
    pd.testing.assert_frame_equal(
        cast(pd.DataFrame, a.simulated),
        cast(pd.DataFrame, f.simulated),
        rtol=1e-5,
        atol=1e-8,
    )


###############################################################################
# Codegen
###############################################################################


@pytest.mark.parametrize("model_fn", [_chain, _reversible, _stiff])
def test_vjp_matches_dense_products(
    model_fn: Callable[[], KineticModelBuilder],
) -> None:
    model = model_fn()
    pars = model.get_parameter_names()
    outputs = _output_names(model)
    dense = _Derivatives(model, compile_derivatives(model, wrt=pars, outputs=outputs))
    vjp = compile_vjp(model, wrt=pars, outputs=outputs)
    values = all_parameter_values(model)
    p = np.array([values[k] for k in pars])
    c = constant_values(model, vjp.constant_names)

    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, len(model.get_variable_names()))
    lam, w = rng.normal(size=len(x)), rng.normal(size=len(outputs))
    jx, jp = dense.rhs(0.3, x)
    gx, gp = dense.outputs(0.3, x)
    x_bar, p_bar = vjp.fn(0.3, x, p, c, lam, w)
    np.testing.assert_allclose(x_bar, lam @ jx + w @ gx, atol=1e-12)
    np.testing.assert_allclose(p_bar, lam @ jp + w @ gp, atol=1e-12)


def test_compiled_rhs_matches_model() -> None:
    model = _stiff()
    rhs, constants = compile_rhs(model)
    values = all_parameter_values(model)
    p = np.array([values[k] for k in model.get_parameter_names()])
    x = np.array([0.7, 0.2])
    np.testing.assert_allclose(
        rhs(0.0, x, p, constant_values(model, constants)), model(0.0, x)
    )


def test_vjp_is_cached_per_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _chain()
    calls: list[tuple[Any, ...]] = []
    original = jacobian._compile_vjp

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(jacobian, "_compile_vjp", counting)
    compile_vjp(model, wrt=["k1"])
    model.update_parameter("k1", 3.0)
    compile_vjp(model, wrt=["k1"])
    assert len(calls) == 1
    compile_vjp(model, wrt=["k2"])
    assert len(calls) == 2


###############################################################################
# Time courses
###############################################################################


def test_time_course_matches_analytic() -> None:
    # x(t) = 2 exp(-k1 t), so d/dk1 sum_t x(t) = sum_t -2 t exp(-k1 t)
    w = pd.DataFrame({"x": np.ones(len(T))}, index=T)
    res = adjoint_sensitivities.time_course(
        _chain(), w, ["k1", "x"], method="adjoint"
    ).unwrap_or_err()
    t = np.array(T)
    assert cast(float, res.gradient["k1"]) == pytest.approx(
        np.sum(-2 * t * np.exp(-0.5 * t)), rel=1e-6
    )
    assert cast(float, res.gradient["x"]) == pytest.approx(
        np.sum(np.exp(-0.5 * t)), rel=1e-6
    )
    # λ(0) is the gradient w.r.t. the initial values
    assert res.adjoint is not None
    assert cast(float, res.adjoint.loc[0.0, "x"]) == pytest.approx(res.gradient["x"])


@pytest.mark.parametrize("model_fn", [_chain, _reversible])
def test_time_course_matches_forward(
    model_fn: Callable[[], KineticModelBuilder],
) -> None:
    model = model_fn()
    wrt = model.get_parameter_names() + model.get_variable_names()
    columns = model.get_variable_names() + _output_names(model)
    _compare(model, _cotangents(columns, T), wrt)


def test_stiff_model() -> None:
    model = _stiff()
    _compare(
        model,
        _cotangents(["A", "B", "sink"], [0.01, 0.5, 2.0]),
        ["kf", "kr", "vmax", "km"],
    )


def test_time_point_zero_and_scipy() -> None:
    w = _cotangents(["x", "y", "v2"], [0.0, *T])
    _compare(_chain(), w, ["k1", "k2", "x"], integrator=Scipy)


def test_initial_assignments_are_differentiated() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters(
            {"k": 1.0, "s": 2.0, "k2": InitialAssignment(fn=fns.mul, args=["k", "s"])}
        )
        .add_variables({"x": InitialAssignment(fn=fns.twice, args=["s"])})
        .add_reaction(
            "v", fns.mass_action_1s, args=["x", "k2"], stoichiometry={"x": -1}
        )
    )
    w = pd.DataFrame({"x": np.ones(len(T))}, index=T)
    res = adjoint_sensitivities.time_course(
        model, w, ["k", "s"], method="adjoint"
    ).unwrap_or_err()
    t = np.array(T)
    e = np.exp(-2.0 * t)
    assert cast(float, res.gradient["s"]) == pytest.approx(
        np.sum(2 * e - 4 * t * e), rel=1e-5
    )
    assert cast(float, res.gradient["k"]) == pytest.approx(np.sum(-8 * t * e), rel=1e-5)

    # An explicit y0 doesn't follow the assignment
    res = adjoint_sensitivities.time_course(
        model, w, ["s"], y0={"x": 4.0}, method="adjoint"
    ).unwrap_or_err()
    assert cast(float, res.gradient["s"]) == pytest.approx(np.sum(-4 * t * e), rel=1e-6)


def _decay(x: float, k: float) -> float:
    return -k * x


def test_ode_model_and_runner() -> None:
    model = (
        OdeModelBuilder()
        .add_parameter("k", 0.5)
        .add_diff_eq("x", 2.0, _decay, args=["x", "k"])
    )
    w = pd.DataFrame({"x": np.ones(len(T))}, index=T)
    pullback = (
        OdeRunner(derivatives="adjoint", integrator=FallbackIntegrator)
        .time_course_pullback(model, T, ["k"])
        .unwrap_or_err()
    )
    res = pullback(w).unwrap_or_err()
    assert res.method == "continuous_adjoint"
    t = np.array(T)
    assert cast(float, res.gradient["k"]) == pytest.approx(
        np.sum(-2 * t * np.exp(-0.5 * t)), rel=1e-6
    )


def test_auto_switches_at_the_threshold() -> None:
    model = _chain()
    w = _cotangents(["x"], T)
    python = FallbackIntegrator
    small = adjoint_sensitivities.time_course(
        model, w, ["k1"], integrator=python
    ).unwrap_or_err()
    assert small.method == "forward"
    assert not adjoint_sensitivities.uses_adjoint(model, 1, python)
    n = adjoint_sensitivities.ADJOINT_THRESHOLD // 2
    assert adjoint_sensitivities.uses_adjoint(model, n, python)
    # Native runs discrete adjoints for any size
    assert adjoint_sensitivities.uses_adjoint(model, 1)


def test_finite_difference_method() -> None:
    w = _cotangents(["x", "y"], T)
    fd = adjoint_sensitivities.time_course(
        _chain(), w, ["k1"], method="finite_difference"
    ).unwrap_or_err()
    adj = adjoint_sensitivities.time_course(
        _chain(), w, ["k1"], method="adjoint"
    ).unwrap_or_err()
    assert fd.method == "finite_difference"
    assert cast(float, fd.gradient["k1"]) == pytest.approx(adj.gradient["k1"], rel=1e-4)


def test_invalid_inputs() -> None:
    model = _chain()
    with pytest.raises(ValueError, match="ascending"):
        adjoint_sensitivities.time_course(model, _cotangents(["x"], [2.0, 1.0]), ["k1"])
    with pytest.raises(ValueError, match="ascending"):
        adjoint_sensitivities.time_course(
            model, _cotangents(["x"], [-1.0, 1.0]), ["k1"]
        )
    with pytest.raises(ValueError, match="Unknown columns"):
        adjoint_sensitivities.time_course(model, _cotangents(["nope"], T), ["k1"])
    with pytest.raises(ValueError, match="Unknown"):
        adjoint_sensitivities.time_course(model, _cotangents(["x"], T), ["nope"])


def _with_event() -> KineticModelBuilder:
    return _chain().add_event(
        "reset",
        fns.minus,
        trigger_args=["x", "k1"],
        assignments={"y": Derived(fn=fns.constant, args=["k2"])},
        direction="falling",
    )


def test_events(monkeypatch: pytest.MonkeyPatch) -> None:
    w = _cotangents(["x"], T)
    with pytest.raises(ValueError, match="events"):
        adjoint_sensitivities.time_course(
            _with_event(), w, ["k1"], method="adjoint", integrator=Scipy
        )
    # auto falls back, even where it would use adjoints
    monkeypatch.setattr(adjoint_sensitivities._core, "ADJOINT_THRESHOLD", 1)
    res = adjoint_sensitivities.time_course(
        _with_event(), w, ["k1"], integrator=Scipy
    ).unwrap_or_err()
    assert res.method == "finite_difference"
    # An explicit forward method raises instead of falling back
    with pytest.raises(ValueError, match="events"):
        adjoint_sensitivities.time_course(
            _with_event(), w, ["k1"], method="forward", integrator=Scipy
        )
    with pytest.raises(ValueError, match="events"):
        adjoint_sensitivities.steady_state_pullback(
            _with_event(), ["k1"], method="forward", integrator=Scipy
        )


def _unparsable(x: float, k: float) -> float:
    return k * math.fsum([x, 0.0])


def test_unparsable_model() -> None:
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variable("x", 1.0)
        .add_reaction("v", _unparsable, args=["x", "k"], stoichiometry={"x": -1})
    )
    w = _cotangents(["x"], T)
    with pytest.raises(ValueError, match="parse"):
        adjoint_sensitivities.time_course(model, w, ["k"], method="adjoint")


def test_model_is_unchanged() -> None:
    model = _chain()
    before = model.get_parameter_values() | model.get_initial_conditions()
    adjoint_sensitivities.time_course(
        model, _cotangents(["x"], T), ["k1", "x"], method="adjoint"
    ).unwrap_or_err()
    assert model.get_parameter_values() | model.get_initial_conditions() == before


def _native(**kwargs: Any) -> Any:
    native = pytest.importorskip("mxlpy.integrators.int_native")
    backend = kwargs.get("backend", "llvm")
    if native.problem(backend) is not None:
        pytest.skip(f"Native's {backend} backend isn't installed")
    return functools.partial(native.Native, rtol=1e-10, atol=1e-12, **kwargs)


def _empty_native_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start without code of other tests, which Native would use without sharing it.

    `_CACHE` is looked up first, and equal models of other tests hit it.
    """
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    for name in ("_CACHE", "_SHARED"):
        monkeypatch.setattr(int_native, name, type(getattr(int_native, name))())


@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_compiled_adjoint(method: str) -> None:
    integrator = _native(method=method)
    for model, w in [
        (_chain(), _cotangents(["x", "y", "v1"], T)),
        (_stiff(), _cotangents(["A", "B", "sink"], [0.01, 0.5, 2.0])),
    ]:
        wrt = model.get_parameter_names() + model.get_variable_names()
        adj = adjoint_sensitivities.time_course(
            model, w, wrt, method="continuous_adjoint", integrator=integrator
        ).unwrap_or_err()
        fwd = adjoint_sensitivities.time_course(
            model, w, wrt, method="forward"
        ).unwrap_or_err()
        assert adj.method == "continuous_adjoint"
        # Only λ(0) comes back from the compiled solve
        assert adj.adjoint is not None
        assert list(adj.adjoint.index) == [0.0]
        np.testing.assert_allclose(
            adj.gradient, fwd.gradient, rtol=1e-6, atol=1e-6 * fwd.gradient.abs().max()
        )
        np.testing.assert_allclose(adj.simulated, fwd.simulated, rtol=1e-6, atol=1e-9)


def test_compiled_adjoint_initial_assignments() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters(
            {"k": 1.0, "s": 2.0, "k2": InitialAssignment(fn=fns.mul, args=["k", "s"])}
        )
        .add_variables({"x": InitialAssignment(fn=fns.twice, args=["s"])})
        .add_reaction(
            "v", fns.mass_action_1s, args=["x", "k2"], stoichiometry={"x": -1}
        )
    )
    w = pd.DataFrame({"x": np.ones(len(T))}, index=T)
    res = adjoint_sensitivities.time_course(
        model, w, ["k", "s"], method="continuous_adjoint", integrator=_native()
    ).unwrap_or_err()
    t = np.array(T)
    e = np.exp(-2.0 * t)
    assert cast(float, res.gradient["s"]) == pytest.approx(
        np.sum(2 * e - 4 * t * e), rel=1e-5
    )
    assert cast(float, res.gradient["k"]) == pytest.approx(np.sum(-8 * t * e), rel=1e-5)


@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_compiled_adjoint_wasm(method: str) -> None:
    integrator = _native(backend="wasm", method=method)
    for protocol in (None, _PROTOCOL):
        model = _with_input()
        w = _cotangents(["x", "y", "v1"], T)
        wrt = ["k1", "k2", "x"]
        if protocol is None:
            adj = adjoint_sensitivities.time_course(
                model, w, wrt, method="continuous_adjoint", integrator=integrator
            ).unwrap_or_err()
            ref = adjoint_sensitivities.time_course(
                model, w, wrt, method="forward"
            ).unwrap_or_err()
        else:
            adj = adjoint_sensitivities.protocol_time_course(
                model,
                protocol,
                w,
                wrt,
                method="continuous_adjoint",
                integrator=integrator,
            ).unwrap_or_err()
            ref = adjoint_sensitivities.protocol_time_course(
                model, protocol, w, wrt, method="adjoint"
            ).unwrap_or_err()
        # Compiled: only λ(0)
        assert adj.adjoint is not None
        assert list(adj.adjoint.index) == [0.0]
        np.testing.assert_allclose(
            adj.gradient, ref.gradient, rtol=1e-6, atol=1e-6 * ref.gradient.abs().max()
        )


def test_native_always_uses_adjoints() -> None:
    for method in ("Radau", "LSODA", "CVODE_BDF", "CVODE_Adams"):
        integrator = _native(method=method)
        assert adjoint_sensitivities.uses_adjoint(_chain(), 1, integrator)
        res = adjoint_sensitivities.time_course(
            _chain(), _cotangents(["x"], T), ["k1"], integrator=integrator
        ).unwrap_or_err()
        assert res.method == "discrete_adjoint"


def test_fit_with_compiled_adjoint() -> None:
    integrator = _native()
    data = _data(_chain()).groupby(level=0).first()
    res = fit.time_course(
        _chain(),
        p0={"k1": 0.3, "k2": 3.0},
        data=data,
        minimizer=fit.LocalScipyMinimizer(method="L-BFGS-B"),
        runner=KineticRunner(integrator=integrator),
    ).unwrap_or_err()
    assert cast(float, res.best_pars["k1"]) == pytest.approx(0.5, rel=1e-3)
    assert cast(float, res.best_pars["k2"]) == pytest.approx(2.0, rel=1e-3)


###############################################################################
# Steady states
###############################################################################


def test_steady_state_with_conservation() -> None:
    model = _reversible()
    w = pd.Series({"A": 0.3, "B": -1.2, "vf": 0.7})
    wrt = ["kf", "kr", "A", "B"]
    adj = adjoint_sensitivities.steady_state(
        model, w, wrt, method="adjoint"
    ).unwrap_or_err()
    fwd = adjoint_sensitivities.steady_state(
        model, w, wrt, method="forward"
    ).unwrap_or_err()
    assert adj.method == "adjoint"
    np.testing.assert_allclose(adj.gradient, fwd.gradient, rtol=1e-6, atol=1e-9)
    pd.testing.assert_series_equal(
        cast(pd.Series, adj.simulated), cast(pd.Series, fwd.simulated)
    )
    # A* = (A0 + B0) kr / (kf + kr)
    assert cast(float, adj.gradient["A"]) == pytest.approx(
        0.3 * 1 / 3 - 1.2 * 2 / 3 + 0.7 * 1 / 3, rel=1e-6
    )


def test_steady_state_runner() -> None:
    model = _reversible()
    pullback = KineticRunner().steady_state_pullback(model, ["kf"], columns=["A"])
    res = pullback.unwrap_or_err()(pd.Series({"A": 1.0}))
    assert cast(float, res.unwrap_or_err().gradient["kf"]) == pytest.approx(
        -0.5 / 1.5**2, rel=1e-5
    )


###############################################################################
# Fitting
###############################################################################


def _data(model: KineticModelBuilder) -> pd.DataFrame:
    sim = Simulator(model).simulate_time_course(np.linspace(0, 5, 11))
    data = sim.get_result().unwrap_or_err().get_variables().loc[:, ["x", "y"]]
    # Replicates share time points
    return pd.concat([data, data.iloc[3:5] * 1.1]).sort_index()


@pytest.mark.parametrize(
    "loss_fn",
    [fit.rmse, fit.mean_squared, fit.GaussianNll(0.1)],
    ids=["rmse", "mean_squared", "gaussian_nll"],
)
def test_loss_gradient_matches_sensitivities(loss_fn: fit.LossFn) -> None:
    model = _chain()
    data = _data(model)
    p = {"k1": 0.6, "k2": 1.7, "x": 2.1}
    adj = fit.loss_gradient(
        model, data, p, loss_fn=loss_fn, runner=KineticRunner(derivatives="adjoint")
    )
    fwd = fit.loss_gradient(
        model, data, p, loss_fn=loss_fn, runner=KineticRunner(derivatives="forward")
    )
    np.testing.assert_allclose(adj, fwd, rtol=RTOL)
    assert list(adj.index) == list(p)


def test_loss_gradient_steady_state_and_penalty() -> None:
    model = _reversible()
    data = pd.Series({"A": 0.4, "B": 0.6})
    p = {"kf": 1.2, "kr": 0.4}
    prior = {"kf": Normal(1.0, 0.1)}
    adj = fit.loss_gradient(
        model, data, p, runner=KineticRunner(derivatives="adjoint"), prior=prior
    )
    fwd = fit.loss_gradient(
        model, data, p, runner=KineticRunner(derivatives="forward"), prior=prior
    )
    np.testing.assert_allclose(adj, fwd, rtol=1e-6)


def test_fit_with_adjoint_gradients() -> None:
    model = _chain()
    data = _data(_chain()).groupby(level=0).first()
    p0 = {"k1": 0.3, "k2": 3.0}
    results = {}
    for derivatives in ("adjoint", "forward"):
        res = fit.time_course(
            model,
            p0=p0,
            data=data,
            minimizer=fit.LocalScipyMinimizer(method="L-BFGS-B"),
            runner=KineticRunner(derivatives=derivatives),
        ).unwrap_or_err()
        results[derivatives] = res.best_pars
    assert results["adjoint"]["k1"] == pytest.approx(0.5, rel=1e-3)
    assert results["adjoint"]["k2"] == pytest.approx(results["forward"]["k2"], rel=1e-3)


def test_adjoint_failure_falls_back_to_sensitivities() -> None:
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variable("x", 1.0)
        .add_reaction("v", _unparsable, args=["x", "k"], stoichiometry={"x": -1})
    )
    data = pd.DataFrame({"x": np.exp(-0.8 * np.array(T))}, index=T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grad = fit.loss_gradient(
            model, data, {"k": 1.0}, runner=KineticRunner(derivatives="adjoint")
        )
    reference = fit.loss_gradient(
        model, data, {"k": 1.0}, runner=KineticRunner(derivatives="finite_difference")
    )
    assert cast(float, grad["k"]) == pytest.approx(reference["k"], rel=1e-4)


def test_forward_sensitivities_unchanged_by_adjoint_runner() -> None:
    sens = (
        KineticRunner(derivatives="adjoint")
        .time_course_sensitivities(_chain(), T, ["k1"])
        .unwrap_or_err()
    )
    ref = forward_sensitivities.time_course(_chain(), T, ["k1"]).unwrap_or_err()
    pd.testing.assert_frame_equal(sens.derivatives["k1"], ref.derivatives["k1"])


def test_adjoint_state_includes_the_jump_at_zero() -> None:
    w = pd.DataFrame({"x": [3.0, 1.0], "y": [0.0, 1.0]}, index=[0.0, 1.0])
    res = adjoint_sensitivities.time_course(
        _chain(), w, ["x", "k1"], method="adjoint"
    ).unwrap_or_err()
    assert res.adjoint is not None
    assert cast(float, res.adjoint.loc[0.0, "x"]) == pytest.approx(res.gradient["x"])


def test_only_initial_values() -> None:
    w = pd.DataFrame({"x": [2.0], "v1": [1.0]}, index=[0.0])
    res = adjoint_sensitivities.time_course(
        _chain(), w, ["x", "k1"], method="adjoint"
    ).unwrap_or_err()
    # v1 = k1 x at t = 0
    assert cast(float, res.gradient["x"]) == pytest.approx(2.0 + 0.5)
    assert cast(float, res.gradient["k1"]) == pytest.approx(2.0)


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "native"])
def test_small_cotangents_are_accurate(compiled: bool) -> None:  # noqa: FBT001
    # Close to an optimum the cotangents are tiny, λ must still be accurate
    kwargs = {"integrator": _native()} if compiled else {}
    w = _cotangents(["x", "y", "v1"], T) * 1e-8
    adj = adjoint_sensitivities.time_course(
        _chain(), w, ["k1", "k2", "x"], method="adjoint", **kwargs
    ).unwrap_or_err()
    fwd = adjoint_sensitivities.time_course(
        _chain(), w, ["k1", "k2", "x"], method="forward"
    ).unwrap_or_err()
    np.testing.assert_allclose(adj.gradient, fwd.gradient, rtol=1e-5)


def test_nan_cotangents_have_no_weight() -> None:
    w = _cotangents(["x", "y"], T)
    nan = w.copy()
    nan.iloc[1, 0] = np.nan
    zero = w.copy()
    zero.iloc[1, 0] = 0.0
    for method in ("adjoint", "forward"):
        a = adjoint_sensitivities.time_course(_chain(), nan, ["k1"], method=method)
        b = adjoint_sensitivities.time_course(_chain(), zero, ["k1"], method=method)
        assert cast(float, a.unwrap_or_err().gradient["k1"]) == pytest.approx(
            b.unwrap_or_err().gradient["k1"]
        )


def test_failed_native_compiles_are_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    integrator = _native()
    calls = []

    def failing(*args: Any, **_: Any) -> Any:
        calls.append(args)
        msg = "nope"
        raise native_adjoint.NativeUnsupported(msg)

    monkeypatch.setattr(native_adjoint, "_compile", failing)
    model = _chain()
    w = _cotangents(["x"], T)
    for _ in range(3):
        adjoint_sensitivities.time_course(
            model, w, ["k1"], method="adjoint", integrator=integrator
        ).unwrap_or_err()
    # Once for the discrete, once for the continuous adjoint, then cached
    assert len(calls) == 2


@pytest.mark.parametrize("backend", ["llvm", "wasm"])
def test_native_models_with_equal_content_share_the_code(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """A model's copy in a parallel worker reuses the code Native sends it."""
    from mxlpy.integrators._native import compiled  # noqa: PLC0415

    integrator = _native(backend=backend)
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    _empty_native_caches(monkeypatch)
    w = _cotangents(["x", "d"], T)

    def run() -> float:
        # A copy with another structure, the same content
        clone = _chain().add_derived("d", fns.mul, args=["x", "k2"])
        return cast(
            float,
            adjoint_sensitivities.time_course(
                clone, w, ["k1"], method="adjoint", integrator=integrator
            )
            .unwrap_or_err()
            .gradient["k1"],
        )

    expected = run()
    kinds = {k[0] for k, _ in int_native._export() or []}
    # Native's own model, the adjoint and the derived targets. Native's
    # Jacobian is only reused, never compiled for the adjoint.
    assert {"rhs", "native_adjoint", "native_derived"} <= kinds
    assert "jac" not in kinds
    calls: list[int] = []
    module = compiled.backend_module(backend)
    original = module.compile_model

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "compile_model", counting)
    assert run() == pytest.approx(expected, rel=1e-12)
    assert calls == []


@pytest.mark.parametrize("backend", ["llvm", "wasm"])
def test_native_adjoint_reuses_natives_model(backend: str) -> None:
    _native(backend=backend)
    from mxlpy.integrators import int_native  # noqa: PLC0415

    model = _chain().add_derived("d", fns.mul, args=["x", "k2"])
    y0 = np.array([2.0, 0.0])
    plain = int_native._compile(model, backend, 0.0, y0)
    with int_native._LOCK:
        c = native_adjoint._compile(model, ["k1"], ["x", "d"], backend)
    assert c.functions[0] is plain.compiled
    keys = cast("list[tuple]", list(int_native._SHARED))
    assert not any(k[-1] == "plain" for k in keys)


def test_discrete_adjoint_survives_natives_failed_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native caches a Jacobian failing at its own y0 as None."""
    from mxlpy.integrators._native.lower import content_key  # noqa: PLC0415

    integrator = _native()
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    _empty_native_caches(monkeypatch)
    model = _chain()
    int_native._store(int_native._SHARED, ("jac", "llvm", content_key(model)), None)
    w = _cotangents(["x"], T)
    adj = adjoint_sensitivities.time_course(
        model, w, ["k1"], method="discrete_adjoint", integrator=integrator
    ).unwrap_or_err()
    fwd = adjoint_sensitivities.time_course(
        _chain(), w, ["k1"], method="forward"
    ).unwrap_or_err()
    assert adj.method == "discrete_adjoint"
    np.testing.assert_allclose(adj.gradient, fwd.gradient, rtol=1e-5)
    keys = cast("list[tuple]", list(int_native._SHARED))
    assert any(k[0] == "native_discrete_jacobian" for k in keys)


def test_discrete_adjoint_reuses_natives_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    integrator = _native()
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    _empty_native_caches(monkeypatch)
    model = _chain()
    y0 = np.array(list(model.get_initial_conditions().values()), dtype=float)
    rhs = int_native._compile(model, "llvm", 0.0, y0)
    assert int_native._compile_jacobian(model, "llvm", 0.0, y0, rhs) is not None
    w = _cotangents(["x"], T)
    adj = adjoint_sensitivities.time_course(
        model, w, ["k1"], method="discrete_adjoint", integrator=integrator
    ).unwrap_or_err()
    assert adj.method == "discrete_adjoint"
    keys = cast("list[tuple]", list(int_native._SHARED))
    assert not any(k[0] == "native_discrete_jacobian" for k in keys)


def _kinked(x: float, y: float, k: float, k2: float) -> float:
    return k * max(x - 0.5, 0.0) + abs(y - 1.0) * k2


def _smaller(x: float, y: float, k: float) -> float:
    return min(x, y) * k


def test_max_abs_min_are_differentiated() -> None:
    model = (
        KineticModelBuilder()
        .add_parameters({"k": 0.8, "k2": 0.3, "k3": 1.5})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_derived("d", _smaller, args=["x", "y", "k3"])
        .add_reaction(
            "v1", _kinked, args=["x", "y", "k", "k2"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k3"], stoichiometry={"y": -1}
        )
    )
    w = _cotangents(["x", "y", "d", "v1"], T)
    wrt = ["k", "k2", "k3", "x"]
    # The kinks need tight tolerances for accurate finite differences
    tight = functools.partial(Scipy, rtol=1e-12, atol=1e-14, method="LSODA")
    fd = adjoint_sensitivities.time_course(
        model, w, wrt, method="finite_difference", displacement=1e-5, integrator=tight
    ).unwrap_or_err()
    for method in ("continuous_adjoint", "forward"):
        res = adjoint_sensitivities.time_course(
            model, w, wrt, method=method
        ).unwrap_or_err()
        assert res.method == method
        np.testing.assert_allclose(
            res.gradient, fd.gradient, rtol=1e-4, atol=1e-4 * fd.gradient.abs().max()
        )


###############################################################################
# Protocols
###############################################################################


def _with_input() -> KineticModelBuilder:
    return (
        _chain()
        .add_parameter("u", 0.0)
        .add_reaction("vin", fns.constant, args=["u"], stoichiometry={"x": 1})
    )


_PROTOCOL = make_protocol([(1.0, {"u": 0.5}), (1.5, {"u": 2.0}), (2.0, {"u": 0.0})])
# 1.0 is on a step boundary, 5.0 after the protocol's end (4.5)
_PROTOCOL_TIMES = [0.5, 1.0, 1.7, 2.5, 4.4, 5.0]


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "native"])
def test_protocol_matches_finite_differences(compiled: bool) -> None:  # noqa: FBT001
    kwargs: dict[str, Any] = {
        "integrator": _native() if compiled else FallbackIntegrator
    }
    model = _with_input()
    w = _cotangents(["x", "y", "v1"], _PROTOCOL_TIMES)
    wrt = ["k1", "k2", "x"]
    tight = functools.partial(Scipy, rtol=1e-12, atol=1e-14, method="LSODA")
    fd = adjoint_sensitivities.protocol_time_course(
        model,
        _PROTOCOL,
        w,
        wrt,
        method="finite_difference",
        integrator=tight,
        displacement=1e-5,
    ).unwrap_or_err()
    adj = adjoint_sensitivities.protocol_time_course(
        model, _PROTOCOL, w, wrt, method="adjoint", **kwargs
    ).unwrap_or_err()
    assert adj.method in ("discrete_adjoint", "continuous_adjoint")
    np.testing.assert_allclose(adj.gradient, fd.gradient, rtol=1e-6)
    # The time point after the protocol is ignored, as in the simulation
    assert list(adj.simulated.index) == _PROTOCOL_TIMES[:-1]
    np.testing.assert_allclose(adj.simulated, fd.simulated, rtol=1e-6, atol=1e-9)
    assert model.get_parameter_values()["u"] == 0.0


def test_protocol_invalid_inputs() -> None:
    model = _with_input()
    w = _cotangents(["x"], _PROTOCOL_TIMES)
    with pytest.raises(ValueError, match="protocol sets"):
        adjoint_sensitivities.protocol_time_course(model, _PROTOCOL, w, ["u"])


def _protocol_fd(model: KineticModelBuilder, w: pd.DataFrame, wrt: list[str]) -> Any:
    tight = functools.partial(Scipy, rtol=1e-12, atol=1e-14, method="LSODA")
    return adjoint_sensitivities.protocol_time_course(
        model, _PROTOCOL, w, wrt, method="finite_difference", integrator=tight
    ).unwrap_or_err()


@pytest.mark.parametrize("method", ["forward", "adjoint"])
def test_protocol_over_its_ops_matches_finite_differences(method: str) -> None:
    """Forward sensitivities and the generic adjoint run over the protocol's ops (#294)."""
    model = _with_input()
    w = _cotangents(["x", "y", "v1"], _PROTOCOL_TIMES)
    wrt = ["k1", "k2", "x"]
    tight = functools.partial(Scipy, rtol=1e-11, atol=1e-13)
    res = adjoint_sensitivities.protocol_time_course(
        model,
        _PROTOCOL,
        w,
        wrt,
        method=cast("DerivativeMethod", method),
        integrator=tight,
    ).unwrap_or_err()
    assert res.method == ("forward" if method == "forward" else "continuous_adjoint")
    assert list(res.simulated.index) == _PROTOCOL_TIMES[:-1]
    fd = _protocol_fd(model, w, wrt)
    np.testing.assert_allclose(res.gradient, fd.gradient, rtol=1e-5)


def test_protocol_assignments_depending_on_it() -> None:
    """Per-op pullbacks take each step's initial assignments (#294)."""
    model = _with_input().add_parameter(
        "k3", InitialAssignment(fn=fns.mul, args=["u", "k1"])
    )
    model.add_reaction(
        "v3", fns.mass_action_1s, args=["k3", "y"], stoichiometry={"y": -1}
    )
    w = _cotangents(["x", "y"], _PROTOCOL_TIMES)
    wrt = ["k1", "k2", "x"]
    tight = functools.partial(Scipy, rtol=1e-11, atol=1e-13)
    fd = _protocol_fd(model, w, wrt)
    methods: tuple[DerivativeMethod, ...] = ("adjoint", "forward")
    for method in methods:
        res = adjoint_sensitivities.protocol_time_course(
            model,
            _PROTOCOL,
            w,
            wrt,
            method=method,
            integrator=tight,
        ).unwrap_or_err()
        np.testing.assert_allclose(res.gradient, fd.gradient, rtol=1e-5, err_msg=method)


def test_protocol_auto_threshold() -> None:
    model = _with_input()
    n = adjoint_sensitivities.PROTOCOL_ADJOINT_THRESHOLD
    python = FallbackIntegrator
    assert adjoint_sensitivities.uses_adjoint(model, n, python, protocol=True)
    assert not adjoint_sensitivities.uses_adjoint(model, n - 1, python, protocol=True)


def test_protocol_loss_gradient() -> None:
    model = _with_input()
    data = (
        Simulator(model)
        .simulate_protocol_time_course(_PROTOCOL, np.linspace(0.5, 4.5, 9))
        .get_result()
        .unwrap_or_err()
        .get_variables()
        .loc[:, ["x", "y"]]
    )
    p = {"k1": 0.6, "k2": 1.7}
    adj = fit.loss_gradient(
        model,
        data,
        p,
        protocol=_PROTOCOL,
        runner=KineticRunner(derivatives="adjoint"),
    )
    fd = fit.loss_gradient(
        model,
        data,
        p,
        protocol=_PROTOCOL,
        runner=KineticRunner(derivatives="finite_difference"),
    )
    np.testing.assert_allclose(adj, fd, rtol=1e-4)


def test_protocol_outputs_use_each_steps_parameters() -> None:
    # vin depends on the protocol's u
    model = _with_input()
    w = _cotangents(["x", "vin"], _PROTOCOL_TIMES)
    sim = (
        Simulator(model)
        .simulate_protocol_time_course(_PROTOCOL, _PROTOCOL_TIMES[:-1])
        .get_result()
        .unwrap_or_err()
        .get_combined()
    )
    model.update_parameter("u", 0.0)
    expected = sim.loc[_PROTOCOL_TIMES[:-1], "vin"].to_numpy()
    results = {}
    for method in ("adjoint", "finite_difference"):
        res = adjoint_sensitivities.protocol_time_course(
            model, _PROTOCOL, w, ["k1", "k2"], method=method
        ).unwrap_or_err()
        np.testing.assert_allclose(res.simulated["vin"], expected, atol=1e-12)
        results[method] = res.gradient
    # d/dk2 is 0: x and vin don't depend on it
    np.testing.assert_allclose(
        results["adjoint"], results["finite_difference"], rtol=1e-4, atol=1e-5
    )


def test_protocol_without_time_points() -> None:
    w = _cotangents(["x"], [6.0, 7.0])
    with pytest.raises(ValueError, match="within the protocol"):
        adjoint_sensitivities.protocol_time_course(_with_input(), _PROTOCOL, w, ["k1"])


def test_protocol_with_nan_is_not_compiled() -> None:
    model = _with_input().add_parameter("k4", 1.0)
    protocol = make_protocol(
        [(1.0, {"u": 0.5, "k4": np.nan}), (2.0, {"u": 1.0, "k4": 2.0})]
    )
    w = _cotangents(["x"], [0.5, 1.5])
    with pytest.raises(native_adjoint.NativeUnsupported, match="NaN"):
        native_adjoint.vjp(
            model,
            w,
            ["k1"],
            x0=np.array([2.0, 0.0]),
            integrator=_native(),
            protocol=protocol,
        )


def _power(s: float, k: float, n: float) -> float:
    return k * s**n


def _power_model() -> KineticModelBuilder:
    """-> S -> with v = k S^n and S(0) = 0, where d S^n / d n has log(0)."""
    return (
        KineticModelBuilder()
        .add_parameters({"kin": 0.5, "k": 1.0, "n": 1.5})
        .add_variable("S", 0.0)
        .add_reaction("vin", fns.constant, args=["kin"], stoichiometry={"S": 1})
        .add_reaction("v", _power, args=["S", "k", "n"], stoichiometry={"S": -1})
    )


@pytest.mark.parametrize(
    ("method", "backend"),
    [
        ("continuous_adjoint", None),
        ("continuous_adjoint", "llvm"),
        ("continuous_adjoint", "wasm"),
        ("discrete_adjoint", "llvm"),
        ("discrete_adjoint", "wasm"),
    ],
)
def test_power_of_zero_state_has_finite_adjoint(
    method: str, backend: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    """d S^n / d n = S^n log(S) used to be 0 * -inf = NaN at S(0) = 0."""
    caplog.set_level(logging.DEBUG, logger="mxlpy")
    kwargs = {} if backend is None else {"integrator": _native(backend=backend)}
    w = _cotangents(["S", "v"], [0.0, *T])
    # S(0) = 0 can't be perturbed downwards: (-h) ** n is complex
    wrt = ["kin", "k", "n"]
    adj = adjoint_sensitivities.time_course(
        _power_model(),
        w,
        wrt,
        method=method,  # type: ignore[arg-type]
        **kwargs,
    ).unwrap_or_err()
    fd = adjoint_sensitivities.time_course(
        _power_model(),
        w,
        wrt,
        method="finite_difference",
        displacement=1e-5,
        integrator=functools.partial(Scipy, rtol=1e-12, atol=1e-14),
    ).unwrap_or_err()
    assert adj.method == method
    assert "Using the Python adjoint" not in caplog.text
    got, expected = adj.gradient.to_numpy(float), fd.gradient.to_numpy(float)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_protocol_finite_difference_fallbacks_warn_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mxlpy.forward_sensitivities._core as forward_core  # noqa: PLC0415

    monkeypatch.setattr(forward_core, "_WARNED", set())
    w = _cotangents(["x"], _PROTOCOL_TIMES)
    wrt = ["k1", "k2", "x"]
    caplog.clear()
    # auto would use forward sensitivities or adjoints, if not for the event
    events = _with_input().add_event(
        "reset",
        fns.minus,
        trigger_args=["x", "k1"],
        assignments={"y": Derived(fn=fns.constant, args=["k2"])},
        direction="falling",
    )
    with caplog.at_level(logging.WARNING):
        res = adjoint_sensitivities.protocol_time_course(
            events, _PROTOCOL, w, wrt, integrator=Scipy
        ).unwrap_or_err()
    assert res.method == "finite_difference"
    [record] = caplog.records
    assert "the model has events" in record.getMessage()
    caplog.clear()
    # a runner asked for forward sensitivities runs them over the protocol's ops
    runner = KineticRunner(derivatives="forward")
    with caplog.at_level(logging.WARNING):
        res = runner.protocol_time_course_pullback(
            _with_input(), _PROTOCOL, _PROTOCOL_TIMES, ["k1"], columns=["x"]
        ).unwrap_or_err()
    assert res.method == "forward"
    assert not caplog.records


def test_compiled_continuous_pullback_keeps_its_parameter_values() -> None:
    """Calling a pullback after the model changed still differentiates its own solve."""
    m = KineticModelBuilder()
    m.add_parameters({"k": 0.7})
    m.add_variables({"x": 2.0})
    m.add_reaction("v", lambda k, x: k * x, args=["k", "x"], stoichiometry={"x": -1})
    times = [1.0, 2.0]
    pullback = adjoint_sensitivities.time_course_pullback(
        m, times, ["k"], integrator=_native(), method="continuous_adjoint"
    ).unwrap_or_err()
    cotangents = pd.DataFrame({"x": [1.0, 1.0]}, index=times)
    before = pullback(cotangents).unwrap_or_err().gradient
    m.update_parameter("k", 3.0)
    after = pullback(cotangents).unwrap_or_err().gradient
    # d/dk sum 2 e^{-kt} = -sum 2 t e^{-kt}
    exact = -sum(2 * t * np.exp(-0.7 * t) for t in times)
    assert abs(cast(float, after["k"]) - cast(float, before["k"])) <= 1e-12 * abs(exact)
    assert abs(cast(float, before["k"]) - exact) <= 1e-5 * abs(exact)
    assert m.get_parameter_values()["k"] == 3.0


def test_continuous_adjoint_with_a_node_next_to_a_time_point() -> None:
    """A forward grid node within 1e-12 of a time point doesn't drop the point."""
    m = (
        KineticModelBuilder()
        .add_parameters({"k": 0.7})
        .add_variables({"x": 2.0})
        .add_reaction("v", fns.mass_action_1s, args=["k", "x"], stoichiometry={"x": -1})
    )
    # 4.4 - 2.5: the uniform forward nodes include 1.9000000000000001
    times = [4.4 - 2.5, 2.0]
    pullback = adjoint_sensitivities.time_course_pullback(
        m, times, ["k"], method="continuous_adjoint"
    ).unwrap_or_err()
    out = pullback(pd.DataFrame({"x": [1.0, 1.0]}, index=times)).unwrap_or_err()
    exact = -sum(2 * t * np.exp(-0.7 * t) for t in times)
    assert abs(cast(float, out.gradient["k"]) - exact) <= 1e-5 * abs(exact)
