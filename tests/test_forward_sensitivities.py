# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import copy
import functools
import logging
import math
import pickle

import numpy as np
import pandas as pd
import pytest

import mxlpy.forward_sensitivities._core
from mxlpy import (
    KineticModelBuilder,
    OdeModelBuilder,
    fns,
    forward_sensitivities,
)
from mxlpy.integrators import Scipy
from mxlpy.runners import KineticRunner, OdeRunner
from mxlpy.symbolic import jacobian_fn
from mxlpy.symbolic.jacobian import compile_derivatives
from mxlpy.types import Derived, InitialAssignment

T = np.array([0.5, 1.0, 2.0, 4.0])


def _chain() -> KineticModelBuilder:
    """x -> y -> ; x(t) = 2 exp(-k1 t)."""
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 0.5, "k2": 2.0})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction(
            "v1",
            fns.mass_action_1s,
            args=["x", "k1"],
            stoichiometry={"x": -1, "y": 1},
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )


def _y_dk2(
    t: np.ndarray, k1: float = 0.5, k2: float = 2.0, x0: float = 2.0
) -> np.ndarray:
    """d/dk2 of y(t) = x0 k1 / (k2 - k1) (exp(-k1 t) - exp(-k2 t))."""
    d = k2 - k1
    return (
        x0
        * k1
        * (-(np.exp(-k1 * t) - np.exp(-k2 * t)) / d**2 + t * np.exp(-k2 * t) / d)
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


def test_compile_derivatives_parameters_and_outputs() -> None:
    compiled = compile_derivatives(_chain(), wrt=["k1", "k2"], outputs=["v1", "v2"])
    values = compiled.fn(
        0.0, np.array([1.0, 0.5]), np.array([1.0, 2.0]), compiled.constants
    )
    entries = dict(
        zip(
            compiled.rhs_nonzero + [(-1 - o, k) for o, k in compiled.out_nonzero],
            values,
            strict=True,
        )
    )
    # columns: x, y, k1, k2
    assert entries[(0, 2)] == pytest.approx(-1.0)  # d(-k1 x)/dk1
    assert entries[(1, 3)] == pytest.approx(-0.5)  # d(k1 x - k2 y)/dk2
    assert entries[(-1, 2)] == pytest.approx(1.0)  # dv1/dk1 = x
    assert entries[(-2, 3)] == pytest.approx(0.5)  # dv2/dk2 = y


def test_compile_derivatives_rejects_unknown_wrt() -> None:
    with pytest.raises(ValueError, match="parameters"):
        compile_derivatives(_chain(), wrt=["x"])


@pytest.mark.parametrize("method", ["forward", "finite_difference"])
def test_time_course_matches_analytic(method: str) -> None:
    sens = forward_sensitivities.time_course(
        _chain(),
        T,
        ["k1", "k2", "x"],
        method=method,  # type: ignore[arg-type]
    ).unwrap_or_err()
    assert sens.method == method
    assert sens.wrt == ["k1", "k2", "x"]
    assert list(sens.simulated.columns) == ["x", "y", "v1", "v2"]
    np.testing.assert_allclose(sens.simulated.index, T)

    tol = 1e-6 if method == "forward" else 1e-5
    s = sens.derivatives
    np.testing.assert_allclose(s["k1"]["x"], -T * 2.0 * np.exp(-0.5 * T), atol=tol)
    np.testing.assert_allclose(s["x"]["x"], np.exp(-0.5 * T), atol=tol)
    np.testing.assert_allclose(s["k2"]["y"], _y_dk2(T), atol=tol)
    np.testing.assert_allclose(s["k2"]["x"], 0.0, atol=tol)
    # dv1/dk1 = x + k1 dx/dk1
    np.testing.assert_allclose(
        s["k1"]["v1"], sens.simulated["x"] + 0.5 * s["k1"]["x"], atol=tol
    )
    assert sens.to_array().shape == (len(T), 4, 3)


def test_time_course_outputs_subset() -> None:
    sens = forward_sensitivities.time_course(
        _chain(), T, ["k1"], outputs=["v2"]
    ).unwrap_or_err()
    assert list(sens.simulated.columns) == ["x", "y", "v2"]
    assert list(sens.derivatives["k1"].columns) == ["x", "y", "v2"]


def test_steady_state_with_conservation() -> None:
    model = _reversible()
    fw = forward_sensitivities.steady_state(model, ["kf", "kr", "A"]).unwrap_or_err()
    fd = forward_sensitivities.steady_state(
        model, ["kf", "kr", "A"], method="finite_difference"
    ).unwrap_or_err()
    # A* = kr / (kf + kr) * (A0 + B0)
    assert fw.derivatives["kf"]["A"].iloc[0] == pytest.approx(-0.5 / 1.5**2)
    assert fw.derivatives["kr"]["A"].iloc[0] == pytest.approx(1.0 / 1.5**2)
    assert fw.derivatives["A"]["A"].iloc[0] == pytest.approx(0.5 / 1.5)
    for k in fw.wrt:
        np.testing.assert_allclose(fw.derivatives[k], fd.derivatives[k], atol=1e-5)


def test_initial_assignments_are_differentiated() -> None:
    # x0 = 2 s, k2 = k s, x(t) = 2 s exp(-k s t)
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
    sens = forward_sensitivities.time_course(model, T, ["k", "s"]).unwrap_or_err()
    e = np.exp(-2.0 * T)
    np.testing.assert_allclose(sens.derivatives["s"]["x"], 2 * e - 4 * T * e, atol=1e-6)
    np.testing.assert_allclose(sens.derivatives["k"]["x"], -8 * T * e, atol=1e-6)


def test_rejects_derived_and_unknown_parameters() -> None:
    model = _chain().add_parameter("k3", InitialAssignment(fn=fns.twice, args=["k1"]))
    with pytest.raises(ValueError, match="derived"):
        forward_sensitivities.time_course(model, T, ["k3"])
    with pytest.raises(ValueError, match="Unknown"):
        forward_sensitivities.time_course(model, T, ["nope"])


def _unparsable(x: float, k: float) -> float:
    return k * math.fsum([x, 0.0])


def test_falls_back_to_finite_differences() -> None:
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variable("x", 1.0)
        .add_reaction("v", _unparsable, args=["x", "k"], stoichiometry={"x": -1})
    )
    sens = forward_sensitivities.time_course(model, T, ["k"]).unwrap_or_err()
    assert sens.method == "finite_difference"
    np.testing.assert_allclose(sens.derivatives["k"]["x"], -T * np.exp(-T), atol=1e-5)
    with pytest.raises(ValueError, match="parse"):
        forward_sensitivities.time_course(model, T, ["k"], method="forward")


def _total(d: pd.Series) -> float:
    return float(d.sum())


def test_data_constants_stay_symbolic() -> None:
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variable("x", 1.0)
        .add_data("d", pd.Series([0.5, 0.5]))
        .add_derived("tot", _total, args=["d"])
        .add_reaction(
            "v", fns.mass_action_2s, args=["x", "k", "tot"], stoichiometry={"x": -1}
        )
    )
    sens = forward_sensitivities.time_course(model, T, ["k"]).unwrap_or_err()
    assert sens.method == "forward"
    np.testing.assert_allclose(sens.derivatives["k"]["x"], -T * np.exp(-T), atol=1e-6)


def _decay(x: float, k: float) -> float:
    return -k * x


def test_ode_model_and_runners() -> None:
    model = (
        OdeModelBuilder()
        .add_parameter("k", 0.5)
        .add_diff_eq("x", 2.0, _decay, args=["x", "k"])
    )
    sens = OdeRunner().time_course_sensitivities(model, T, ["k"]).unwrap_or_err()
    assert sens.method == "forward"
    np.testing.assert_allclose(
        sens.derivatives["k"]["x"], -T * 2 * np.exp(-0.5 * T), atol=1e-6
    )

    # An explicitly given initial value doesn't follow the model
    sens = forward_sensitivities.time_course(
        model, T, ["k"], y0={"x": 3.0}, integrator=Scipy
    ).unwrap_or_err()
    np.testing.assert_allclose(
        sens.derivatives["k"]["x"], -T * 3 * np.exp(-0.5 * T), atol=1e-6
    )

    ss = (
        KineticRunner()
        .steady_state_sensitivities(_reversible(), ["kf"])
        .unwrap_or_err()
    )
    assert ss.derivatives["kf"]["A"].iloc[0] == pytest.approx(-0.5 / 1.5**2)


def test_runner_chooses_the_method() -> None:
    runner = KineticRunner(derivatives="finite_difference", displacement=1e-4)
    sens = runner.time_course_sensitivities(_chain(), T, ["k1"]).unwrap_or_err()
    assert sens.method == "finite_difference"
    np.testing.assert_allclose(
        sens.derivatives["k1"]["x"], -T * 2.0 * np.exp(-0.5 * T), atol=1e-5
    )


def _switch(clock: float, threshold: float, width: float) -> float:
    return 0.5 * (1 + np.tanh((clock - threshold) / (2 * width)))


def _switched_on() -> KineticModelBuilder:
    """x' = switch(t - threshold) of width 1e-3, so dx/dthreshold = -switch."""
    return (
        KineticModelBuilder()
        .add_parameters({"rate": 1.0, "threshold": 10.0, "width": 1e-3})
        .add_variables({"clock": 0.0, "x": 0.0})
        .add_reaction("tick", fns.constant, args=["rate"], stoichiometry={"clock": 1})
        .add_reaction(
            "on",
            _switch,
            args=["clock", "threshold", "width"],
            stoichiometry={"x": 1},
        )
    )


def test_finite_differences_need_steps_below_switch_widths() -> None:
    """The default step (1e-2 here) straddles the switch of width 1e-3 (#283)."""
    t = np.array([9.0, 10.005, 11.0])
    exact = (
        KineticRunner(derivatives="forward")
        .time_course_sensitivities(_switched_on(), t, ["threshold"])
        .unwrap_or_err()
        .derivatives["threshold"]["x"]
        .to_numpy()
    )
    np.testing.assert_allclose(
        exact, [0.0, -_switch(10.005, 10.0, 1e-3), -1.0], atol=1e-5
    )

    def fd(runner: KineticRunner) -> np.ndarray:
        return (
            runner.time_course_sensitivities(_switched_on(), t, ["threshold"])
            .unwrap_or_err()
            .derivatives["threshold"]["x"]
            .to_numpy()
        )

    default = fd(KineticRunner(derivatives="finite_difference"))
    assert abs(default[1] / exact[1] - 1) > 0.1
    small = fd(KineticRunner(derivatives="finite_difference", displacement=1e-5))
    np.testing.assert_allclose(small, exact, rtol=1e-3, atol=1e-6)


def test_sensitivities_leave_model_unchanged() -> None:
    model = _chain()
    before = model.get_parameter_values()
    forward_sensitivities.time_course(
        model, T, ["k1", "k2"], method="finite_difference"
    )
    assert model.get_parameter_values() == before


def test_readouts_are_differentiated() -> None:
    model = _chain().add_readout("total", fns.add, args=["x", "y"])
    sens = forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    assert sens.method == "forward"
    s = sens.derivatives["k1"]
    np.testing.assert_allclose(s["total"], s["x"] + s["y"], atol=1e-12)


def test_unknown_outputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown outputs"):
        forward_sensitivities.time_course(_chain(), T, ["k1"], outputs=["nope"])


def test_any_compile_error_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(mxlpy.forward_sensitivities._core, "compile_derivatives", fail)
    sens = forward_sensitivities.time_course(_chain(), T, ["k1"]).unwrap_or_err()
    assert sens.method == "finite_difference"
    with pytest.raises(RuntimeError, match="boom"):
        forward_sensitivities.time_course(_chain(), T, ["k1"], method="forward")


def test_partial_native_uses_finite_differences() -> None:
    native = pytest.importorskip("mxlpy.integrators.int_native")
    if native.problem("llvm") is not None and native.problem("wasm") is not None:
        pytest.skip("No native backend installed")
    integrator = functools.partial(native.Native, rtol=1e-10, atol=1e-10)
    sens = forward_sensitivities.time_course(
        _chain(), T, ["k1"], integrator=integrator
    ).unwrap_or_err()
    assert sens.method == "finite_difference"
    with pytest.raises(ValueError, match="Native"):
        forward_sensitivities.time_course(
            _chain(), T, ["k1"], integrator=integrator, method="forward"
        )


def test_events_use_finite_differences(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mxlpy.forward_sensitivities._core, "_WARNED", set())
    model = _chain().add_event(
        "reset",
        fns.minus,
        trigger_args=["x", "k1"],
        assignments={"y": Derived(fn=fns.constant, args=["k2"])},
        direction="falling",
    )
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            sens = forward_sensitivities.time_course(
                model, T, ["k1"], integrator=Scipy
            ).unwrap_or_err()
            assert sens.method == "finite_difference"
    warned = [r.getMessage() for r in caplog.records]
    assert warned == ["Using finite-difference sensitivities, as the model has events"]
    with pytest.raises(ValueError, match="events"):
        forward_sensitivities.time_course(
            model, T, ["k1"], integrator=Scipy, method="forward"
        )


def test_jacobian_refreshes_data_constants() -> None:
    model = (
        KineticModelBuilder()
        .add_variable("x", 1.0)
        .add_data("d", pd.Series([1.0, 2.0]))
        .add_derived("tot", _total, args=["d"])
        .add_reaction("v", fns.proportional, args=["x", "tot"], stoichiometry={"x": -1})
    )
    jac = jacobian_fn(model)
    assert jac(0.0, np.array([1.0]))[0, 0] == pytest.approx(-3.0)
    model.update_data("d", pd.Series([10.0, 20.0]))
    assert jac(0.0, np.array([1.0]))[0, 0] == pytest.approx(-30.0)


###############################################################################
# Caching of the generated code
###############################################################################


def _count_compiles(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = mxlpy.symbolic.jacobian._compile_derivatives

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mxlpy.symbolic.jacobian, "_compile_derivatives", counting)
    return calls


def test_compiled_derivatives_survive_value_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_compiles(monkeypatch)
    model = _chain()
    forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    model.update_parameter("k1", 0.7).update_variable("x", 3.0)
    sens = forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    assert len(calls) == 1
    # The reused code reads the new values: x(t) = 3 exp(-0.7 t)
    np.testing.assert_allclose(
        sens.derivatives["k1"]["x"], -T * 3.0 * np.exp(-0.7 * T), atol=1e-6
    )


def test_structural_changes_recompile(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_compiles(monkeypatch)
    model = _chain()
    forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    model.add_reaction(
        "v3", fns.mass_action_1s, args=["y", "k1"], stoichiometry={"y": -1}
    )
    forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    assert len(calls) == 2
    # Initial assignments are part of the structure
    model.add_parameter("k3", 1.0)
    model.update_parameter("k3", InitialAssignment(fn=fns.twice, args=["k1"]))
    forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    assert len(calls) == 3
    # Different wrt is a different compilation
    forward_sensitivities.time_course(model, T, ["k2"]).unwrap_or_err()
    assert len(calls) == 4


def test_copies_share_the_compilation_until_they_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _count_compiles(monkeypatch)
    model = _chain()
    forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    # Copies and pickled models (parallel workers) reuse the code
    for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        forward_sensitivities.time_course(clone, T, ["k1"]).unwrap_or_err()
    assert len(calls) == 1
    # A copy changing its structure gets its own, the original keeps its own
    clone = copy.deepcopy(model)
    clone.add_reaction(
        "v3", fns.mass_action_1s, args=["x", "k2"], stoichiometry={"x": -1}
    )
    forward_sensitivities.time_course(clone, T, ["k1"]).unwrap_or_err()
    sens = forward_sensitivities.time_course(model, T, ["k1"]).unwrap_or_err()
    assert len(calls) == 2
    np.testing.assert_allclose(
        sens.derivatives["k1"]["x"], -T * 2.0 * np.exp(-0.5 * T), atol=1e-6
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


def test_power_of_zero_state_has_finite_sensitivities() -> None:
    t = np.array([0.0, *T])
    fwd = forward_sensitivities.time_course(
        _power_model(), t, ["k", "n"], method="forward"
    ).unwrap_or_err()
    fd = forward_sensitivities.time_course(
        _power_model(),
        t,
        ["k", "n"],
        method="finite_difference",
        displacement=1e-5,
        integrator=functools.partial(Scipy, rtol=1e-12, atol=1e-14),
    ).unwrap_or_err()
    got, expected = fwd.to_array(), fd.to_array()
    assert np.isfinite(got).all()
    # relative to the largest sensitivity
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
    )


def test_parallel_finite_differences_are_identical() -> None:
    model = _chain()
    before = model.get_parameter_values()
    serial = forward_sensitivities.time_course(
        model, T, ["k1", "x", "k2"], method="finite_difference"
    ).unwrap_or_err()
    parallel = forward_sensitivities.time_course(
        model,
        T,
        ["k1", "x", "k2"],
        parallel=True,
        max_workers=2,
        method="finite_difference",
    ).unwrap_or_err()
    assert model.get_parameter_values() == before
    assert list(parallel.derivatives) == ["k1", "x", "k2"]
    for name, df in serial.derivatives.items():
        pd.testing.assert_frame_equal(parallel.derivatives[name], df, check_exact=True)

    serial = forward_sensitivities.steady_state(
        _reversible(), ["kf", "A"], method="finite_difference"
    ).unwrap_or_err()
    parallel = forward_sensitivities.steady_state(
        _reversible(),
        ["kf", "A"],
        parallel=True,
        max_workers=2,
        method="finite_difference",
    ).unwrap_or_err()
    for name, df in serial.derivatives.items():
        pd.testing.assert_frame_equal(parallel.derivatives[name], df, check_exact=True)


def test_runner_passes_parallel_to_finite_differences() -> None:
    runner = KineticRunner(
        derivatives="finite_difference", parallel=True, max_workers=2
    )
    sens = runner.time_course_sensitivities(_chain(), T, ["k1"]).unwrap_or_err()
    serial = KineticRunner(derivatives="finite_difference")
    expected = serial.time_course_sensitivities(_chain(), T, ["k1"]).unwrap_or_err()
    pd.testing.assert_frame_equal(
        sens.derivatives["k1"], expected.derivatives["k1"], check_exact=True
    )
