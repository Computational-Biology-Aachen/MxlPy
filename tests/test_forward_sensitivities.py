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


def _robertson() -> KineticModelBuilder:
    """Robertson's stiff chemical kinetics."""
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 0.04, "k2": 3e7, "k3": 1e4})
        .add_variables({"a": 1.0, "b": 0.0, "c": 0.0})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["a", "k1"], stoichiometry={"a": -1, "b": 1}
        )
        .add_reaction(
            "v2",
            fns.mass_action_2s,
            args=["b", "b", "k2"],
            stoichiometry={"b": -1, "c": 1},
        )
        .add_reaction(
            "v3",
            fns.mass_action_2s,
            args=["b", "c", "k3"],
            stoichiometry={"b": -1, "a": 1},
        )
    )


# model, wrt, time points, bound of the error at rtol 1e-8 (5-10x the largest
# measured over the CVODES paths, 2026-12-08: 2.0e-7, 1.1e-7, 2.1e-6)
_CVODES_PARITY = {
    "chain": (_chain, ["k1", "k2", "x"], T, 1e-6),
    "reversible": (_reversible, ["kf", "kr", "A"], T, 1e-6),
    "robertson": (_robertson, ["k1", "k2", "k3"], np.geomspace(1e-3, 1e3, 13), 1e-5),
}


@pytest.mark.parametrize(
    "path", ["sundials-bdf", "sundials-adams", "native-cvode-bdf", "native-cvode-adams"]
)
@pytest.mark.parametrize("model", list(_CVODES_PARITY))
def test_cvodes_sensitivities_match_a_tight_reference(model: str, path: str) -> None:
    """CVODES' sensitivities against the augmented system at rtol 1e-12.

    Error: max |S - S_ref| / (|S_ref| + atol / rtol) over time, states and
    directions, at rtol 1e-8, atol 1e-10.
    """
    if model == "robertson" and path.endswith("adams"):
        pytest.skip("Adams isn't for stiff models")
    if path.startswith("native"):
        _native(method="CVODE_BDF")  # skips without a backend
    integrator = _integrators().get(path)
    if integrator is None:
        pytest.skip("sundials4py isn't installed")
    build, wrt, time_points, bound = _CVODES_PARITY[model]
    rtol, atol = 1e-8, 1e-10
    got = forward_sensitivities.time_course(
        build(),
        time_points,
        wrt,
        integrator=functools.partial(integrator, rtol=rtol, atol=atol),  # type: ignore[arg-type]
    ).unwrap_or_err()
    ref = forward_sensitivities.time_course(
        build(),
        time_points,
        wrt,
        integrator=functools.partial(Scipy, method="Radau", rtol=1e-12, atol=1e-14),  # type: ignore[arg-type]
    ).unwrap_or_err()
    s, s_ref = got.to_array(), ref.to_array()
    error = (np.abs(s - s_ref) / (np.abs(s_ref) + atol / rtol)).max()
    assert error < bound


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


def _integrators() -> dict[str, object]:
    """The integrators of every forward-sensitivity path: CVODES (Python Sundials,
    Native CVODE) and the augmented system (Scipy)."""
    from mxlpy.integrators import Native  # noqa: PLC0415

    out: dict[str, object] = {
        "default": None,
        "scipy": Scipy,
        "native-cvode-bdf": functools.partial(Native, method="CVODE_BDF"),
        "native-cvode-adams": functools.partial(Native, method="CVODE_Adams"),
    }
    try:
        from mxlpy.integrators import Sundials  # noqa: PLC0415
    except ImportError:
        return out
    out["sundials-bdf"] = Sundials
    out["sundials-adams"] = functools.partial(Sundials, method="Adams")
    return out


@pytest.mark.parametrize(
    ("method", "integrator"),
    [*(("forward", k) for k in _integrators()), ("finite_difference", "default")],
)
def test_time_course_matches_analytic(method: str, integrator: str) -> None:
    sens = forward_sensitivities.time_course(
        _chain(),
        T,
        ["k1", "k2", "x"],
        method=method,  # type: ignore[arg-type]
        integrator=_integrators()[integrator],  # type: ignore[arg-type]
    ).unwrap_or_err()
    assert sens.method == method
    assert sens.wrt == ["k1", "k2", "x"]
    assert list(sens.simulated.columns) == ["x", "y", "v1", "v2"]
    np.testing.assert_allclose(sens.simulated.index, T)

    # finite differences amplify the solver's error by 1 / displacement
    tol = 1e-6 if method == "forward" else 1e-4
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


def test_time_course_without_wrt_simulates() -> None:
    sens = forward_sensitivities.time_course(
        _chain(), T, [], method="forward"
    ).unwrap_or_err()
    assert sens.wrt == []
    assert sens.to_array().shape == (len(T), 4, 0)
    np.testing.assert_allclose(sens.simulated["x"], 2.0 * np.exp(-0.5 * T), atol=1e-6)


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
        sens.derivatives["k1"]["x"], -T * 2.0 * np.exp(-0.5 * T), atol=1e-4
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


###############################################################################
# Native: compiled augmented system
###############################################################################


def _native(**kwargs: object) -> functools.partial:
    native = pytest.importorskip("mxlpy.integrators.int_native")
    backend = str(kwargs.get("backend", "llvm"))
    if native.problem(backend) is not None:
        pytest.skip(f"Native's {backend} backend isn't installed")
    return functools.partial(native.Native, rtol=1e-10, atol=1e-12, **kwargs)


def _assigned() -> KineticModelBuilder:
    """_chain with an assigned parameter and an assigned initial value."""
    return (
        _chain()
        .add_parameter("k3", InitialAssignment(fn=fns.mul, args=["k1", "k2"]))
        .add_reaction(
            "v3", fns.mass_action_1s, args=["x", "k3"], stoichiometry={"x": -1}
        )
        .update_variable("y", InitialAssignment(fn=fns.mul, args=["k1", "k2"]))
    )


_ASSIGNED_WRT = ["k1", "k2", "x"]


def _python_reference(
    model: KineticModelBuilder, time_points: np.ndarray
) -> forward_sensitivities.ForwardSensitivities:
    return forward_sensitivities.time_course(
        model,
        time_points,
        _ASSIGNED_WRT,
        integrator=functools.partial(Scipy, rtol=1e-10, atol=1e-12),
        method="forward",
    ).unwrap_or_err()


@pytest.mark.parametrize(
    ("backend", "method"),
    [
        ("llvm", "Radau"),
        ("llvm", "LSODA"),
        ("llvm", "CVODE_BDF"),
        ("wasm", "Radau"),
        ("wasm", "CVODE_Adams"),
    ],
)
def test_native_matches_the_python_augmented_path(backend: str, method: str) -> None:
    model = _assigned()
    integrator = _native(backend=backend, method=method)
    got = forward_sensitivities.time_course(
        model, T, _ASSIGNED_WRT, integrator=integrator, method="forward"
    ).unwrap_or_err()
    ref = _python_reference(model, T)
    assert got.method == "forward"
    pd.testing.assert_frame_equal(got.simulated, ref.simulated, rtol=1e-7)
    for k in _ASSIGNED_WRT:
        # reactions and derived values too
        assert list(got.derivatives[k].columns) == list(ref.derivatives[k].columns)
        np.testing.assert_allclose(
            got.derivatives[k].to_numpy(),
            ref.derivatives[k].to_numpy(),
            rtol=1e-6,
            atol=1e-9,
        )


def test_native_matches_finite_differences() -> None:
    model = _assigned()
    integrator = _native()
    got = forward_sensitivities.time_course(
        model, T, _ASSIGNED_WRT, integrator=integrator
    ).unwrap_or_err()
    fd = forward_sensitivities.time_course(
        model,
        T,
        _ASSIGNED_WRT,
        integrator=integrator,
        method="finite_difference",
        displacement=1e-5,
    ).unwrap_or_err()
    assert got.method == "forward"
    for k in _ASSIGNED_WRT:
        np.testing.assert_allclose(
            got.derivatives[k].to_numpy(),
            fd.derivatives[k].to_numpy(),
            rtol=1e-5,
            atol=1e-7,
        )


def test_native_time_points() -> None:
    integrator = _native()
    time_points = np.array([0.0, 1.0, 2.0])
    got = forward_sensitivities.time_course(
        _assigned(), time_points, _ASSIGNED_WRT, integrator=integrator
    ).unwrap_or_err()
    ref = _python_reference(_assigned(), time_points)
    assert list(got.simulated.index) == list(time_points)
    np.testing.assert_allclose(
        got.derivatives["k1"].to_numpy(),
        ref.derivatives["k1"].to_numpy(),
        rtol=1e-6,
        atol=1e-9,
    )
    # Only t = 0: the initial sensitivities, y(0) = k1 k2
    got = forward_sensitivities.time_course(
        _assigned(), [0.0], _ASSIGNED_WRT, integrator=integrator
    ).unwrap_or_err()
    assert list(got.simulated.index) == [0.0]
    assert got.derivatives["k1"].loc[0.0, "y"] == pytest.approx(2.0, rel=1e-6)
    assert got.derivatives["x"].loc[0.0, "x"] == 1.0
    assert got.derivatives["k2"].loc[0.0, "x"] == 0.0


def test_native_explicit_y0_and_initial_values_only() -> None:
    integrator = _native()
    y0 = {"x": 1.5, "y": 0.25}
    got = forward_sensitivities.time_course(
        _chain(), T, ["x", "y"], y0=y0, integrator=integrator
    ).unwrap_or_err()
    # x(t) = x0 exp(-k1 t)
    np.testing.assert_allclose(got.derivatives["x"]["x"], np.exp(-0.5 * T), rtol=1e-8)
    np.testing.assert_allclose(got.derivatives["y"]["x"], 0.0, atol=1e-12)
    np.testing.assert_allclose(got.simulated["x"], 1.5 * np.exp(-0.5 * T), rtol=1e-8)


def test_native_integration_failure_is_a_result() -> None:
    res = forward_sensitivities.time_course(
        _chain(), T, ["k1"], integrator=_native(nmax=1), method="forward"
    )
    assert isinstance(res.value, Exception)


def test_native_compiles_once_per_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    from mxlpy.integrators._native import compiled  # noqa: PLC0415

    integrator = _native()
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())
    calls: list[int] = []
    original = compiled._compile_augmented

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(compiled, "_compile_augmented", counting)
    model = _chain()
    forward_sensitivities.time_course(model, T, ["k1"], integrator=integrator)
    model.update_parameter("k1", 0.7).update_variable("x", 3.0)
    sens = forward_sensitivities.time_course(
        model, T, ["k1"], integrator=integrator
    ).unwrap_or_err()
    assert len(calls) == 1
    np.testing.assert_allclose(
        sens.derivatives["k1"]["x"], -T * 3.0 * np.exp(-0.7 * T), rtol=1e-7
    )


def test_native_compile_failures_fall_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mxlpy.integrators._native import compiled  # noqa: PLC0415

    integrator = _native()
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())
    calls: list[int] = []

    def fail(*_: object, **__: object) -> None:
        calls.append(1)
        msg = "boom"
        raise compiled.NativeUnsupported(msg)

    monkeypatch.setattr(compiled, "_compile_augmented", fail)
    monkeypatch.setattr(mxlpy.forward_sensitivities._core, "_WARNED", set())
    model = _chain()
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            sens = forward_sensitivities.time_course(
                model, T, ["k1"], integrator=integrator
            ).unwrap_or_err()
            assert sens.method == "finite_difference"
    # Failures are cached, and warned about once
    assert len(calls) == 1
    assert [r.getMessage() for r in caplog.records] == [
        "Using finite-difference sensitivities, as Native can't compile them (boom)"
    ]
    with pytest.raises(ValueError, match="boom"):
        forward_sensitivities.time_course(
            model, T, ["k1"], integrator=integrator, method="forward"
        )


@pytest.mark.parametrize("backend", ["llvm", "wasm"])
def test_native_models_with_equal_content_share_the_code(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """A model's copy in a parallel worker reuses the code Native sends it."""
    from mxlpy.integrators._native import compiled  # noqa: PLC0415

    integrator = _native(backend=backend)
    int_native = pytest.importorskip("mxlpy.integrators.int_native")
    monkeypatch.setattr(int_native, "_SHARED", type(int_native._SHARED)())

    def run() -> forward_sensitivities.ForwardSensitivities:
        # A new model each time: another structure, the same content
        return forward_sensitivities.time_course(
            _chain(), T, ["k1"], integrator=integrator, method="forward"
        ).unwrap_or_err()

    expected = run()
    assert any(k[0] == "native_forward" for k, _ in int_native._export() or [])
    calls: list[int] = []
    original = compiled._compile_augmented

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(compiled, "_compile_augmented", counting)
    sens = run()
    assert calls == []
    np.testing.assert_allclose(sens.derivatives["k1"], expected.derivatives["k1"])

    # Shared code failing its check is compiled again (and checked by the original)
    check = compiled.check_tangents

    def failing(*_: object, **__: object) -> None:
        monkeypatch.setattr(compiled, "check_tangents", check)
        msg = "disagrees"
        raise compiled.NativeUnsupported(msg)

    monkeypatch.setattr(compiled, "check_tangents", failing)
    sens = run()
    assert calls == [1]
    np.testing.assert_allclose(sens.derivatives["k1"], expected.derivatives["k1"])


def test_native_steady_state() -> None:
    integrator = _native()
    got = forward_sensitivities.steady_state(
        _reversible(), ["kf", "kr", "A"], integrator=integrator, method="forward"
    ).unwrap_or_err()
    ref = forward_sensitivities.steady_state(
        _reversible(), ["kf", "kr", "A"], method="forward"
    ).unwrap_or_err()
    assert got.method == "forward"
    for k in ("kf", "kr", "A"):
        np.testing.assert_allclose(
            got.derivatives[k].to_numpy(),
            ref.derivatives[k].to_numpy(),
            rtol=1e-6,
            atol=1e-9,
        )


def test_events_on_scipy_use_finite_differences(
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
    [msg] = warned
    assert "the model has events, which need the Native integrator" in msg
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


def test_native_radau_cap_uses_finite_differences(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mxlpy.forward_sensitivities import _native as native_forward  # noqa: PLC0415

    # _chain with ["k1", "k2"]: 2 states x (1 + 2 directions) = 6
    monkeypatch.setattr(native_forward, "RADAU_MAX_SIZE", 5)
    monkeypatch.setattr(mxlpy.forward_sensitivities._core, "_WARNED", set())

    def run(method: str, solver: str) -> str:
        return (
            forward_sensitivities.time_course(
                _chain(),
                T,
                ["k1", "k2"],
                integrator=_native(method=solver),
                method=method,  # type: ignore[arg-type]
            )
            .unwrap_or_err()
            .method
        )

    with caplog.at_level(logging.WARNING):
        assert run("auto", "Radau") == "finite_difference"
    # A performance choice, not a failure: no warning
    assert caplog.records == []
    assert run("forward", "Radau") == "forward"
    assert run("auto", "LSODA") == "forward"
    monkeypatch.setattr(native_forward, "RADAU_MAX_SIZE", 6)
    assert run("auto", "Radau") == "forward"


def test_native_starts_at_the_integrators_t0() -> None:
    times = np.array([1.0, 2.0, 4.0])
    got = forward_sensitivities.time_course(
        _chain(), times, ["k1", "x"], integrator=_native(t0=1.0)
    ).unwrap_or_err()
    ref = forward_sensitivities.time_course(
        _chain(),
        times,
        ["k1", "x"],
        integrator=functools.partial(Scipy, rtol=1e-10, atol=1e-12, t0=1.0),
        method="forward",
    ).unwrap_or_err()
    assert got.method == "forward"
    # x(t) = 2 exp(-k1 (t - 1))
    np.testing.assert_allclose(got.simulated["x"], 2 * np.exp(-0.5 * (times - 1)))
    for k in ("k1", "x"):
        np.testing.assert_allclose(
            got.derivatives[k].to_numpy(),
            ref.derivatives[k].to_numpy(),
            rtol=1e-6,
            atol=1e-9,
        )


def test_native_options_are_checked_like_for_simulations() -> None:
    with pytest.raises(ValueError, match="reuse_jacobian"):
        forward_sensitivities.time_course(
            _chain(),
            T,
            ["k1"],
            integrator=_native(method="LSODA", reuse_jacobian=True),
            method="forward",
        )


def test_native_radau_cap_applies_to_response_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mxlpy import mca  # noqa: PLC0415
    from mxlpy.forward_sensitivities import _native as native_forward  # noqa: PLC0415

    runner = KineticRunner(integrator=_native())
    model = _chain()

    def forward() -> pd.DataFrame | None:
        return mca._forward_response_coefficients(
            model, ["k1", "k2"], runner, normalized=False, time_points=T
        )

    assert forward() is not None
    monkeypatch.setattr(native_forward, "RADAU_MAX_SIZE", 5)
    # The caller computes finite differences in parallel instead
    assert forward() is None


def test_diffrax_steady_states_use_forward_sensitivities() -> None:
    pytest.importorskip("diffrax")
    diffrax = pytest.importorskip("mxlpy.integrators.int_diffrax")
    got = forward_sensitivities.steady_state(
        _reversible(), ["kf", "A"], integrator=diffrax.Diffrax, method="forward"
    ).unwrap_or_err()
    ref = forward_sensitivities.steady_state(
        _reversible(), ["kf", "A"], method="forward"
    ).unwrap_or_err()
    for k in ("kf", "A"):
        np.testing.assert_allclose(
            got.derivatives[k].to_numpy(),
            ref.derivatives[k].to_numpy(),
            rtol=1e-5,
            atol=1e-8,
        )
    # Time courses still need finite differences with Diffrax
    with pytest.raises(ValueError, match="Diffrax"):
        forward_sensitivities.time_course(
            _reversible(), T, ["kf"], integrator=diffrax.Diffrax, method="forward"
        )
