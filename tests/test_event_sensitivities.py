# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Forward sensitivities and compiled fits of models with events.

The jumps themselves are tested by mxl-solvers' vectors
(tests/analysis/test_op_tree_conformance.py); here the public functions against
finite differences of the simulations, and what they refuse.
"""

from __future__ import annotations

import logging
import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    Derived,
    InitialAssignment,
    KineticModelBuilder,
    Simulator,
    adjoint_sensitivities,
    fit,
    forward_sensitivities,
)
from mxlpy.adjoint_sensitivities._native_tree import NativeTree
from mxlpy.adjoint_sensitivities._tree import scenario_pullback
from mxlpy.analysis import _native_tree
from mxlpy.analysis._integrator import Fallbacks, NativeOrScipy
from mxlpy.analysis._spec import Scenario
from mxlpy.fit import _native
from mxlpy.fit._problem import setup_problem
from mxlpy.integrators import Native, Scipy
from mxlpy.integrators._native.backends import problem
from mxlpy.runners import KineticRunner
from mxlpy.types import FitFailure

BACKENDS = [b for b in ("llvm", "wasm") if problem(b) is None]
pytestmark = pytest.mark.skipif(not BACKENDS, reason="no Native backend")

TIMES = [0.0, 1.0, 2.0, 4.0, 6.0, 9.0]
WRT = ["k", "dose", "t_dose", "threshold", "wait", "x"]
NATIVE = fit.LeastSquaresMinimizer(method="lm", backend="native")


def _minus(a: float, b: float) -> float:
    return a - b


def _plus(a: float, b: float) -> float:
    return a + b


def _times(a: float, b: float) -> float:
    return a * b


def _same(a: float) -> float:
    return a


def _twice(a: float) -> float:
    return 2 * a


def _excess(x: float, d: float) -> float:
    return max(x - d, 0.0)


def _slower(k: float, x: float) -> float:
    return 0.5 * k + 0.1 * x


def _step(x: float, threshold: float) -> float:
    return math.copysign(1.0, x - threshold)


def _model(*, delayed: bool = True) -> KineticModelBuilder:
    """Decay; a dose at `t_dose`; below `threshold` k falls (`wait * x` later)."""
    m = KineticModelBuilder()
    m.add_parameters(
        {"k": 0.5, "dose": 3.0, "t_dose": 1.5, "threshold": 0.7, "wait": 0.4}
    )
    m.add_variables({"x": 2.0, "y": 0.0})
    m.add_reaction("v", _times, args=["k", "x"], stoichiometry={"x": -1, "y": 1})
    m.add_event(
        "dosing",
        _minus,
        trigger_args=["time", "t_dose"],
        assignments={"x": Derived(fn=_plus, args=["x", "dose"])},
    )
    m.add_event(
        "slowing",
        _minus,
        trigger_args=["x", "threshold"],
        assignments={"k": Derived(fn=_slower, args=["k", "x"])},
        direction="falling",
        delay=Derived(fn=_times, args=["wait", "x"]) if delayed else 0.0,
    )
    return m


def _tight(backend: str, **kwargs: Any) -> Any:
    return partial(Native, backend=backend, rtol=1e-10, atol=1e-10, **kwargs)


def _assert_equal(got: Any, want: Any, rtol: float) -> None:
    """Relative to each column's largest derivative."""
    for k in want.derivatives:
        a, b = got.derivatives[k], want.derivatives[k]
        assert list(a.columns) == list(b.columns)
        atol = rtol * np.abs(b.to_numpy()).max(axis=0) + 1e-9
        assert (np.abs(a.to_numpy() - b.to_numpy()) <= atol).all(), k


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_time_course_equals_finite_differences(backend: str, method: str) -> None:
    run = partial(
        forward_sensitivities.time_course,
        _model(),
        TIMES,
        WRT,
        integrator=_tight(backend, method=method),
    )
    got = run(method="forward").unwrap_or_err()
    want = run(method="finite_difference", displacement=1e-4).unwrap_or_err()
    assert got.method == "forward"
    np.testing.assert_allclose(got.simulated, want.simulated, rtol=1e-7, atol=1e-9)
    # the reaction reads the k in force
    _assert_equal(got, want, 1e-4)


def test_model_keeps_its_parameters() -> None:
    m = _model()
    before = m.get_parameter_values()
    forward_sensitivities.time_course(
        m, TIMES, WRT, method="forward", integrator=_tight(BACKENDS[0])
    ).unwrap_or_err()
    assert m.get_parameter_values() == before


def test_initial_values_given() -> None:
    run = partial(
        forward_sensitivities.time_course,
        _model(),
        TIMES,
        ["k", "x"],
        y0={"x": 1.0, "y": 0.5},
        integrator=_tight(BACKENDS[0]),
        outputs=[],
    )
    got = run(method="forward").unwrap_or_err()
    want = run(method="finite_difference", displacement=1e-4).unwrap_or_err()
    assert list(got.simulated.columns) == ["x", "y"]
    _assert_equal(got, want, 1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_steady_state_equals_finite_differences(backend: str) -> None:
    """The dose changes the conserved total on the way."""
    run = partial(
        forward_sensitivities.steady_state,
        _model(delayed=False),
        ["dose", "t_dose", "x"],
        integrator=_tight(backend),
        tolerance=1e-9,
    )
    got = run(method="forward").unwrap_or_err()
    want = run(method="finite_difference", displacement=1e-4).unwrap_or_err()
    assert got.derivatives["dose"]["y"].iloc[0] == pytest.approx(1.0, rel=1e-6)
    for k in want.derivatives:
        np.testing.assert_allclose(
            got.derivatives[k], want.derivatives[k], rtol=1e-5, atol=1e-5
        )


def _protocol() -> pd.DataFrame:
    return pd.DataFrame(
        {"dose": [3.0, 2.0]}, index=pd.to_timedelta([1.0, 9.0], unit="s")
    )


def test_protocol_equals_finite_differences() -> None:
    """Events carry on over the steps: one is still waiting at the switch."""
    m = _model()
    m.update_parameter("threshold", 1.25)
    cotangents = pd.DataFrame(
        {"x": [1.0, -2.0, 0.5], "y": [0.3, 1.0, 2.0]}, index=[1.0, 2.5, 7.0]
    )
    run = partial(
        adjoint_sensitivities.protocol_time_course,
        m,
        _protocol(),
        cotangents,
        ["k", "t_dose", "threshold", "wait", "x"],
        integrator=_tight(BACKENDS[0]),
    )
    want = run(method="finite_difference", displacement=1e-4).unwrap_or_err()
    adjoint = run(method="auto").unwrap_or_err()
    assert adjoint.method == "discrete_adjoint"
    for got in (adjoint, run(method="forward").unwrap_or_err()):
        np.testing.assert_allclose(got.gradient, want.gradient, rtol=1e-4, atol=1e-6)


def test_step_triggers_use_finite_differences(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native doesn't compile a step in the state; Scipy runs the model instead."""
    monkeypatch.setattr(forward_sensitivities._core, "_WARNED", set())
    m = _model()
    m.add_event(
        "steps",
        _step,
        trigger_args=["x", "threshold"],
        assignments={"y": Derived(fn=_times, args=["y", "k"])},
    )
    run = partial(
        forward_sensitivities.time_course,
        m,
        TIMES,
        ["k"],
        integrator=partial(
            NativeOrScipy,
            method="Radau",
            rtol=1e-8,
            atol=1e-8,
            fallbacks=Fallbacks(),
        ),
    )
    with caplog.at_level(logging.WARNING):
        res = run().unwrap_or_err()
    assert res.method == "finite_difference"
    assert "finite" in caplog.text
    with pytest.raises(ValueError, match="can't compile sign"):
        run(method="forward")


def _touching(x: float, time: float, a: float) -> float:
    return x - time + (time - a) ** 3


def test_grazing_fails() -> None:
    """The trigger crosses zero without a slope: the event's time has no derivative."""
    m = KineticModelBuilder()
    m.add_parameters({"rate": 1.0, "a": 2.0})
    m.add_variables({"x": 0.0, "y": 0.0})
    m.add_reaction("up", _same, args=["rate"], stoichiometry={"x": 1})
    m.add_event(
        "late",
        _touching,
        trigger_args=["x", "time", "a"],
        assignments={"y": Derived(fn=_plus, args=["y", "a"])},
    )
    res = forward_sensitivities.time_course(
        m, [3.0], ["a"], method="forward", integrator=_tight(BACKENDS[0])
    )
    assert "no derivative" in str(res.value)


def _data(m: KineticModelBuilder, times: list[float], **pars: float) -> pd.DataFrame:
    true = _model()
    true.update_parameters(pars)
    sim = Simulator(true, integrator=_tight(BACKENDS[0]))
    assert set(m.get_variable_names()) == set(true.get_variable_names())
    return (
        sim.simulate_time_course(times)
        .get_result()
        .unwrap_or_err()
        .get_variables(include_derived_variables=False)
        .loc[times]
    )


FIT_TIMES = [0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 9.0]


@pytest.fixture
def compiled(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The fits that ran in the compiled op tree."""
    fits: list[Any] = []
    original = _native._run_tree

    def run(fit_: Any, *args: Any, **kwargs: Any) -> Any:
        fits.append(fit_)
        return original(fit_, *args, **kwargs)

    monkeypatch.setattr(_native, "_run_tree", run)
    return fits


def _fit_scenario(
    m: KineticModelBuilder,
    s: Scenario,
    data: pd.DataFrame,
    p0: dict[str, float],
    runner: KineticRunner,
) -> dict[str, float]:
    problem_ = setup_problem(
        m, {"a": fit.Condition(data, scenario=s)}, p0,
        loss_fn=fit.mean_squared, minimizer=NATIVE, y0=None, protocol=None,
        runner=runner, bounds=None, prior=None, penalty=None, transform=None,
        postprocess_fn=None, standard_scale=False,
    )  # fmt: skip
    best = problem_.fit(problem_.model, {}, p0)
    assert best is not None
    return best[1]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scenario", [True, False])
def test_compiled_fit_recovers_a_dose_time(
    backend: str, *, scenario: bool, compiled: list[Any]
) -> None:
    true = {"t_dose": 1.5, "wait": 0.4, "k": 0.5}
    data: Any = _data(_model(), FIT_TIMES, **true)
    p0 = {"t_dose": 1.2, "wait": 0.6, "k": 0.45}
    runner = KineticRunner(integrator=_tight(backend))
    if scenario:
        s = Scenario(name="a", simulate={"kind": "timeCourse", "tEval": FIT_TIMES})
        pars = _fit_scenario(_model(), s, data, p0, runner)
    else:
        res = fit.time_course(
            _model(), p0=p0, data=data, minimizer=NATIVE, runner=runner
        )
        pars = res.unwrap_or_err().best_pars
    assert not compiled[0].hosts  # in C, not a host experiment
    for k, v in true.items():
        assert pars[k] == pytest.approx(v, rel=1e-5)


def test_compiled_fits_of_plain_kinds(compiled: list[Any]) -> None:
    """A protocol and a steady state run as scenarios in the op tree."""
    runner = KineticRunner(integrator=_tight(BACKENDS[0]), tolerance=1e-9)
    m = _model()
    sim = Simulator(m, integrator=_tight(BACKENDS[0]))
    data = (
        sim.simulate_protocol_time_course(_protocol(), FIT_TIMES)
        .get_result()
        .unwrap_or_err()
        .get_variables(include_derived_variables=False)
    )
    data = data[~data.index.duplicated(keep="last")].loc[FIT_TIMES]
    res = fit.protocol_time_course(
        m,
        p0={"t_dose": 1.3, "k": 0.45},
        data=data,
        protocol=_protocol(),
        minimizer=NATIVE,
        runner=runner,
    ).unwrap_or_err()
    assert res.best_pars["t_dose"] == pytest.approx(1.5, rel=1e-5)
    res = fit.steady_state(
        _model(delayed=False),
        p0={"dose": 2.0},
        data=pd.Series({"y": 5.0}),
        minimizer=NATIVE,
        runner=runner,
    ).unwrap_or_err()
    assert res.best_pars["dose"] == pytest.approx(3.0, rel=1e-5)
    assert [len(f.hosts) for f in compiled] == [0, 0]


def _levels(*, events: bool) -> KineticModelBuilder:
    """dx/dt = r; an event raises q by 4 at 0.5."""
    m = KineticModelBuilder()
    m.add_parameters({"q": 1.0, "r": 0.0, "z": 2.0, "up": 4.0, "t1": 0.5})
    m.add_variables({"x": 0.0})
    m.add_reaction("v", _same, args=["r"], stoichiometry={"x": 1})
    if events:
        m.add_event(
            "raise",
            _minus,
            trigger_args=["time", "t1"],
            assignments={"q": Derived(fn=_plus, args=["q", "up"])},
        )
    return m


def _second_step(name: str) -> Scenario:
    """`r` is 0, then the parameter `name`."""
    return Scenario(
        name="a",
        simulate={
            "kind": "protocol",
            "tEval": [1.0, 1.5, 2.0],
            "steps": [
                {"duration": 1.0, "set": {"r": 0.0}},
                {
                    "duration": 1.0,
                    "set": {"r": {"type": "Name", "value": f"param.{name}"}},
                },
            ],
        },
    )


def test_set_reads_what_events_assigned() -> None:
    """An expression reads the parameters in force, in C as in Python."""
    s = _second_step("q")
    for integrator, method in (
        (_tight(BACKENDS[0]), "finite_difference"),
        (partial(Scipy, rtol=1e-9, atol=1e-9), "finite_difference"),
        (_tight(BACKENDS[0]), "discrete_adjoint"),
    ):
        got = scenario_pullback(
            _levels(events=True), {"a": s}, {"a": None}, ["q", "up"],
            integrator=integrator, method=method,
        ).unwrap_or_err()  # fmt: skip
        x = got.simulated["a"]["x"]
        np.testing.assert_allclose(x, [0.0, 2.5, 5.0], atol=1e-7)
        grad = got({"a": pd.DataFrame({"x": [1.0]}, index=[2.0])}).unwrap_or_err()
        np.testing.assert_allclose(grad.gradient, [1.0, 1.0], rtol=1e-6)


@pytest.mark.parametrize("events", [True, False])
def test_compiled_fit_of_a_level_set_by_expression(
    *, events: bool, compiled: list[Any]
) -> None:
    data = pd.DataFrame({"x": [0.0, 1.9, 3.8]}, index=[1.0, 1.5, 2.0])
    pars = _fit_scenario(
        _levels(events=events),
        _second_step("z"),
        data,
        {"z": 2.0},
        KineticRunner(integrator=_tight(BACKENDS[0])),
    )
    assert pars["z"] == pytest.approx(3.8, rel=1e-6)
    assert not compiled[0].hosts


def _tied(t1: float, t2: float) -> KineticModelBuilder:
    # the order of adding to x and setting it matters: tied they have no derivative
    m = KineticModelBuilder()
    m.add_parameters({"k": 0.3, "a": 2.0, "t1": t1, "t2": t2})
    m.add_variables({"x": 1.0})
    m.add_reaction("v", _times, args=["k", "x"], stoichiometry={"x": -1})
    m.add_event(
        "add",
        _minus,
        trigger_args=["time", "t1"],
        assignments={"x": Derived(fn=_plus, args=["x", "a"])},
    )
    m.add_event(
        "set",
        _minus,
        trigger_args=["time", "t2"],
        assignments={"x": Derived(fn=_plus, args=["a", "k"])},
    )
    return m


@pytest.mark.parametrize("backend", BACKENDS)
def test_compiled_fit_fails_where_events_have_no_derivative(backend: str) -> None:
    """A tied start isn't a converged fit, though its values can be simulated."""
    times = [0.5, 1.0, 1.4, 2.0, 2.4, 2.8, 4.0]
    data = (
        Simulator(_tied(1.2, 2.6), integrator=_tight(backend))
        .simulate_time_course(times)
        .get_result()
        .unwrap_or_err()
        .get_variables()
        .loc[times]
    )
    run = partial(
        fit.time_course,
        _tied(1.5, 1.5),
        data=data,
        minimizer=NATIVE,
        runner=KineticRunner(integrator=_tight(backend)),
    )
    res = run(p0={"t1": 1.5, "t2": 1.5})
    assert isinstance(res.value, FitFailure)
    assert "no derivative" in str(res.value.extra_info)
    got = run(p0={"t1": 1.25, "t2": 2.55}).unwrap_or_err()
    assert got.best_pars["t1"] == pytest.approx(1.2, rel=1e-5)
    assert got.best_pars["t2"] == pytest.approx(2.6, rel=1e-5)


def test_scenario_pullback_refuses_forward_sensitivities() -> None:
    s = Scenario(name="a", simulate={"kind": "timeCourse", "tEval": TIMES})
    with pytest.raises(ValueError, match="don't support models with events"):
        scenario_pullback(
            _model(),
            {"a": s},
            {"a": None},
            ["k"],
            integrator=_tight(BACKENDS[0]),
            method="forward",
        )


def test_other_integrators_use_finite_differences() -> None:
    res = forward_sensitivities.time_course(
        _model(), TIMES, ["k"], integrator=Scipy
    ).unwrap_or_err()
    assert res.method == "finite_difference"


def test_statuses_are_named() -> None:
    assert "no derivative" in _native_tree._STATUS[-113]
    assert "move differently" in _native_tree._STATUS[-114]


# Adjoints ####################################################################


def _weights(columns: list[str], times: list[float]) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.uniform(-1, 1, (len(times), len(columns))), index=times, columns=columns
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["Radau", "LSODA", "CVODE_BDF"])
@pytest.mark.parametrize("max_tape_bytes", [1e9, 2e5], ids=["held", "recomputed"])
def test_adjoint_equals_forward(
    backend: str, method: str, max_tape_bytes: float
) -> None:
    """A dose and a delayed change of k; `v` reads the k in force."""
    w = _weights(["x", "y", "v"], TIMES)
    run = partial(
        adjoint_sensitivities.time_course,
        _model(),
        w,
        WRT,
        integrator=_tight(backend, method=method, max_tape_bytes=max_tape_bytes),
    )
    got = run().unwrap_or_err()
    want = run(method="forward").unwrap_or_err()
    assert got.method == "discrete_adjoint"
    np.testing.assert_allclose(got.simulated, want.simulated, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(got.gradient, want.gradient, rtol=1e-6, atol=1e-8)


def test_adjoint_of_scenarios_equals_finite_differences() -> None:
    """`from` children, `pre` runs and stages start their events afresh."""
    grid = {"kind": "timeCourse", "tEval": [0.0, 1.0, 2.0, 4.0]}
    base = Scenario(name="base", simulate=grid)
    protocol = {
        "kind": "protocol",
        "tEval": [0.5, 2.0, 4.0],
        "steps": [
            {"duration": 1, "set": {"dose": 1.0}},
            {"duration": 3, "set": {"threshold": 1.0}},
        ],
    }
    scenarios = {
        "base": base,
        "child": Scenario(name="child", from_=base, simulate=grid),
        "steps": Scenario(name="steps", simulate=protocol),
        "pre": Scenario(
            name="pre",
            pre=({"kind": "timeCourse", "tEval": [0.0, 2.0]},),
            simulate=grid,
        ),
    }
    run = partial(
        scenario_pullback,
        _model(),
        scenarios,
        dict.fromkeys(scenarios),
        WRT,
        integrator=_tight(BACKENDS[0]),
    )
    got = run().unwrap_or_err()
    want = run(method="finite_difference", displacement=1e-4).unwrap_or_err()
    assert got.method == "discrete_adjoint"
    rng = np.random.default_rng(2)
    cotangents = {}
    for name, frame in want.simulated.items():
        np.testing.assert_allclose(got.simulated[name], frame, rtol=1e-7, atol=1e-9)
        cotangents[name] = frame * 0 + rng.uniform(-1, 1, frame.shape)
    for name in scenarios:
        a = got({name: cotangents[name]}).unwrap_or_err().gradient
        b = want({name: cotangents[name]}).unwrap_or_err().gradient
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5, err_msg=name)


def test_adjoint_of_steady_states() -> None:
    m = _model(delayed=False)
    run = partial(
        adjoint_sensitivities.steady_state_pullback,
        m,
        ["dose", "x"],
        integrator=_tight(BACKENDS[0]),
        tolerance=1e-9,
    )
    # the dose fires on the way
    res = run(method="adjoint")
    assert "on the way to the steady state" in str(res.value)
    pullback = run().unwrap_or_err()
    assert pullback.method == "forward"
    grad = pullback(pd.Series({"y": 1.0})).unwrap_or_err().gradient
    np.testing.assert_allclose(grad, [1.0, 1.0], rtol=1e-6)
    # too late, and never below the threshold
    m.update_parameters({"t_dose": 1e9, "threshold": -1.0})
    pullback = run(method="adjoint").unwrap_or_err()
    assert pullback.method == "discrete_adjoint"
    grad = pullback(pd.Series({"y": 1.0})).unwrap_or_err().gradient
    np.testing.assert_allclose(grad, [0.0, 1.0], rtol=1e-6, atol=1e-9)


def test_adjoints_need_native() -> None:
    w = _weights(["x"], TIMES)
    for method, integrator in (
        ("continuous_adjoint", _tight(BACKENDS[0])),
        ("adjoint", Scipy),
    ):
        with pytest.raises(ValueError, match="only have discrete adjoints"):
            adjoint_sensitivities.time_course(
                _model(), w, ["k"], method=method, integrator=integrator
            )


def _gradients(
    m: KineticModelBuilder, s: Scenario, wrt: list[str], columns: list[str]
) -> tuple[pd.Series, pd.Series]:
    """Discrete adjoint and finite differences of the sum of all outputs."""
    out = []
    for method in ("discrete_adjoint", "finite_difference"):
        got = scenario_pullback(
            m, {"a": s}, {"a": None}, wrt, columns=columns,
            integrator=_tight(BACKENDS[0]), method=method,
        ).unwrap_or_err()  # fmt: skip
        assert got.method == method
        out.append(got({"a": got.simulated["a"] * 0 + 1.0}).unwrap_or_err().gradient)
    return out[0], out[1]


GRID = {"kind": "timeCourse", "tEval": [0.5, 2.0, 4.0]}
LEVEL = {"type": "Name", "value": "param.dose"}


@pytest.mark.parametrize("events", [True, False])
@pytest.mark.parametrize("parameters", [{}, {"k": 0.8}, {"k": LEVEL}])
@pytest.mark.parametrize("edits", [(), ({"addParameter": "new", "value": 1.0},)])
def test_adjoint_of_assigned_parameters(
    *, events: bool, parameters: dict[str, Any], edits: tuple[Any, ...]
) -> None:
    """The rate is an initial assignment's: it follows k, also an edited model's."""
    m = KineticModelBuilder()
    m.add_parameters({"k": 0.5, "dose": 0.4, "t1": 1.0})
    m.add_parameter("k2", InitialAssignment(fn=_twice, args=["k"]))
    m.add_variables({"x": 1.0})
    m.add_reaction("v", _times, args=["k2", "x"], stoichiometry={"x": -1})
    if events:
        m.add_event(
            "dosing",
            _minus,
            trigger_args=["time", "t1"],
            assignments={"x": Derived(fn=_plus, args=["x", "dose"])},
        )
    s = Scenario(name="a", edits=edits, parameters=parameters, simulate=GRID)
    got, want = _gradients(m, s, ["k", "dose", "x"], ["x"])
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)
    assert want.abs().max() > 0.1


def test_adjoint_of_a_clamped_variables_initial_value() -> None:
    """The value a variable is clamped to isn't its initial value."""
    clamp = {"clampVariable": "x", "to": 1.2}
    for s in (
        Scenario(name="a", edits=(clamp,), simulate=GRID),
        Scenario(
            name="a", stages=({"simulate": GRID}, {"edits": [clamp], "simulate": GRID})
        ),
    ):
        got, want = _gradients(_model(), s, ["x", "y", "k"], ["y"])
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


def test_protocol_sets_what_a_derived_parameter_reads() -> None:
    m = KineticModelBuilder()
    m.add_parameters({"k": 0.5, "dose": 1.0, "t1": 1.0})
    m.add_derived("k2", _twice, args=["k"])
    m.add_variables({"x": 1.0})
    m.add_reaction("v", _times, args=["k2", "x"], stoichiometry={"x": -1})
    m.add_event(
        "dosing",
        _minus,
        trigger_args=["time", "t1"],
        assignments={"x": Derived(fn=_plus, args=["x", "dose"])},
    )
    run = partial(
        adjoint_sensitivities.protocol_time_course,
        m,
        pd.DataFrame({"k": [0.5, 0.2]}, index=pd.to_timedelta([1.5, 3.0], unit="s")),
        pd.DataFrame({"x": [1.0, 0.5]}, index=[1.2, 3.0]),
        ["dose", "x"],
        integrator=_tight(BACKENDS[0]),
    )
    want = run(method="finite_difference").unwrap_or_err()
    for method in ("adjoint", "forward"):
        got = run(method=method).unwrap_or_err()
        np.testing.assert_allclose(got.gradient, want.gradient, rtol=1e-5)


def test_ties_only_matter_for_what_is_asked() -> None:
    """Two fixed doses at one time have a derivative w.r.t. everything else."""
    m = _tied(1.5, 1.5)
    run = partial(
        adjoint_sensitivities.time_course,
        m,
        pd.DataFrame({"x": [1.0, 0.5]}, index=[1.0, 3.0]),
        integrator=_tight(BACKENDS[0]),
    )
    got = run(["k", "a"], method="adjoint").unwrap_or_err()
    want = run(["k", "a"], method="finite_difference").unwrap_or_err()
    np.testing.assert_allclose(got.gradient, want.gradient, rtol=1e-4)
    assert "move differently" in str(run(["k", "t1"], method="adjoint").value)


def test_an_assignment_can_have_a_kink_at_the_start() -> None:
    m = KineticModelBuilder()
    m.add_parameters({"k": 0.5, "d": 2.0, "t1": 1.0})
    m.add_variables({"x": 2.0})
    m.add_reaction("v", _times, args=["k", "x"], stoichiometry={"x": -1})
    m.add_event(
        "drop",
        _minus,
        trigger_args=["time", "t1"],
        assignments={"x": Derived(fn=_excess, args=["x", "d"])},
    )
    for method in ("adjoint", "forward"):
        got = adjoint_sensitivities.time_course(
            m,
            pd.DataFrame({"x": [1.0]}, index=[0.5]),
            ["k"],
            integrator=_tight(BACKENDS[0]),
            method=method,
        ).unwrap_or_err()
        np.testing.assert_allclose(got.gradient, [-math.exp(-0.25)], rtol=1e-6)


def test_loss_gradients_use_the_adjoint(monkeypatch: pytest.MonkeyPatch) -> None:
    vjps: list[NativeTree] = []
    original = NativeTree.vjp

    def vjp(self: NativeTree, cotangents: Any) -> Any:
        vjps.append(self)
        return original(self, cotangents)

    monkeypatch.setattr(NativeTree, "vjp", vjp)
    data = _data(_model(), FIT_TIMES)
    p0 = {"t_dose": 1.2, "wait": 0.6, "k": 0.45}
    got, want = (
        fit.loss_gradient(
            _model(),
            data,
            p0,
            runner=KineticRunner(
                integrator=_tight(BACKENDS[0]), derivatives=derivatives
            ),
        )
        for derivatives in ("discrete_adjoint", "forward")
    )
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert len(vjps) == 1
