# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The default integrator of `analysis.execute`: Native, with Scipy taking over."""

from __future__ import annotations

import logging
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import Derived, Model, Simulator, analysis
from mxlpy.analysis import _integrator, _native_tree
from mxlpy.analysis._integrator import (
    Fallbacks,
    NativeOrScipy,
    default_integrator,
    native_available,
    radau5_tolerances,
)
from mxlpy.analysis._ops import ScenarioFailed
from mxlpy.integrators import Scipy

pytestmark = pytest.mark.skipif(not native_available(), reason="needs a Native backend")

TIMES = [0.0, 0.5, 1.0, 2.0, 5.0]
TOL = 1e-8


def _model() -> Model:
    m = Model()
    m.add_parameters({"k_in": 1.0, "k_out": 0.5, "k_y": 0.3, "s_in": 1.0})
    m.add_variables({"x": 0.0, "y": 0.0})
    m.add_reaction(
        "v_in", lambda k, s: k * s, args=["k_in", "s_in"], stoichiometry={"x": 1}
    )
    m.add_reaction(
        "v_xy",
        lambda k, x: k * x,
        args=["k_out", "x"],
        stoichiometry={"x": -1, "y": 1},
    )
    m.add_reaction(
        "v_y", lambda k, y: k * y, args=["k_y", "y"], stoichiometry={"y": -1}
    )
    return m


def _analysis(scenarios: dict[str, Any], **extra: Any) -> analysis.Analysis:
    [a] = analysis.from_file(
        {
            "kind": "analysis",
            "analyses": [{"id": "a", "scenarios": scenarios, **extra}],
        }
    )
    return a


SCENARIOS: dict[str, Any] = {
    "dark": {"pre": [{"kind": "steadyState"}]},
    "light": {
        "from": "dark",
        "parameters": {"s_in": 3.0},
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
    },
    "high": {"parameters": {"s_in": 2.0}, "simulate": {"kind": "steadyState"}},
    "protocol": {
        "simulate": {
            "kind": "protocol",
            "steps": [
                {"duration": 1.0, "set": {"s_in": 2.0}},
                {"duration": 2.0, "set": {"s_in": 0.5}},
            ],
        }
    },
}
EXTRA: dict[str, Any] = {
    "mca": {
        "eps": {
            "type": "variableElasticities",
            "at": "steadyState",
            "wrt": ["x"],
            "outputs": ["v_xy"],
        }
    },
    "stability": {"stab": {}},
}


def _rel(a: Any, b: Any) -> float:
    """max |a - b| / max |b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / np.abs(b).max())


def _scipy() -> Any:
    return partial(Scipy, method="Radau", rtol=TOL, atol=TOL)


def _assert_equal_results(res: Any, ref: Any, rtol: float) -> dict[str, float]:
    errors = {}
    for name, df in ref.scenarios.items():
        pd.testing.assert_index_equal(res.scenarios[name].columns, df.columns)
        np.testing.assert_allclose(res.scenarios[name].index, df.index)
        errors[name] = _rel(res.scenarios[name], df)
    for name, df in ref.tables.items():
        errors[name] = _rel(res.tables[name], df)
    assert max(errors.values()) < rtol, errors
    return errors


def _calls(monkeypatch: pytest.MonkeyPatch, cls: type, name: str) -> list[int]:
    calls: list[int] = []
    original = getattr(cls, name)

    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, name, counted)
    return calls


# Choice ######################################################################


@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_native_for_radau_and_lsoda(method: str) -> None:
    s = analysis.Scenario(name="s", method=method, rtol=1e-6, atol=1e-7)
    chosen: Any = default_integrator(s, Fallbacks())
    assert chosen.func is NativeOrScipy
    assert chosen.keywords["method"] == method
    assert (chosen.keywords["rtol"], chosen.keywords["atol"]) == (1e-6, 1e-7)


@pytest.mark.parametrize("method", ["BDF", "RK45", "RK23", "DOP853"])
def test_scipy_for_other_methods(method: str) -> None:
    s = analysis.Scenario(name="s", method=method, rtol=1e-6, atol=1e-7)
    chosen: Any = default_integrator(s, Fallbacks())
    assert chosen.func is Scipy
    assert chosen.keywords == {"method": method, "rtol": 1e-6, "atol": 1e-7}


@pytest.mark.parametrize(
    ("method", "rtol", "native"),
    [
        ("Radau", 1e-10, True),
        ("Radau", 1e-11, False),
        ("Radau", 1e-12, False),
        ("LSODA", 1e-12, True),
    ],
)
def test_scipy_for_radau_tolerances_radau5_rejects(
    method: str, rtol: float, *, native: bool
) -> None:
    """RADAU5 rejects rtol <= 1e-15, i.e. file tolerances below ~1e-11 once mapped."""
    s = analysis.Scenario(name="s", method=method, rtol=rtol, atol=rtol)
    chosen: Any = default_integrator(s, Fallbacks())
    assert (chosen.func is NativeOrScipy) is native
    if not native:
        assert chosen.keywords == {"method": method, "rtol": rtol, "atol": rtol}


def test_scipy_without_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_integrator, "native_available", lambda: False)
    chosen: Any = default_integrator(analysis.Scenario(name="s"), Fallbacks())
    assert chosen.func is Scipy
    assert chosen.keywords["method"] == "Radau"


def test_default_runs_on_native(monkeypatch: pytest.MonkeyPatch) -> None:
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    native = _calls(monkeypatch, Native, "_solve")
    scipy = _calls(monkeypatch, Scipy, "__post_init__")
    analysis.execute(_model(), _analysis(SCENARIOS, **EXTRA))
    assert native
    assert not scipy


@pytest.mark.parametrize(("rtol", "atol"), [(1e-8, 1e-8), (1e-6, 1e-8), (1e-4, 1e-9)])
def test_radau5_tolerances_undo_its_rescaling(rtol: float, atol: float) -> None:
    r, a = radau5_tolerances(rtol, atol)
    # what RADAU5 makes of them (mxl-solvers radau5.c)
    inner = 0.1 * r ** (2 / 3)
    assert inner == pytest.approx(rtol, rel=1e-12)
    assert inner * a / r == pytest.approx(atol, rel=1e-12)


@pytest.mark.parametrize("method", ["Radau", "LSODA"])
def test_tolerances_of_both_integrators(
    monkeypatch: pytest.MonkeyPatch, method: Any
) -> None:
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    integrator = NativeOrScipy(
        _model(), (1.0, 0.5), method=method, rtol=1e-6, atol=1e-8, fallbacks=Fallbacks()
    )
    native = integrator.integrator
    assert isinstance(native, Native)
    expected = radau5_tolerances(1e-6, 1e-8) if method == "Radau" else (1e-6, 1e-8)
    assert (native.rtol, native.atol) == expected

    monkeypatch.setattr(Native, "_solve", lambda *_, **__: None)
    integrator.integrate(t_end=1.0).unwrap_or_err()
    scipy = integrator.integrator
    assert isinstance(scipy, Scipy)
    assert (scipy.method, scipy.rtol, scipy.atol) == (method, 1e-6, 1e-8)


# Equality ####################################################################


def test_native_default_agrees_with_scipy() -> None:
    a = _analysis(SCENARIOS, **EXTRA)
    res = analysis.execute(_model(), a)
    ref = analysis.execute(_model(), a, integrator=_scipy())
    # max |native - scipy| / max |scipy| per scenario / table, all columns
    _assert_equal_results(res, ref, rtol=1e-6)


# Fallback ####################################################################


def _python_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every tree on the Python executor.

    These tests fake failures inside Native's Python integrator (`__post_init__`,
    `_solve`), which the C op-tree executor doesn't call; its own fallback (a
    failed node re-runs in Python) is tested in test_op_tree_conformance.py.
    """
    monkeypatch.setattr(_native_tree, "run", lambda _ex, roots, _out, _failed: roots)


def test_compile_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _python_executor(monkeypatch)
    from mxlpy.integrators.int_native import Native, NativeLoweringError  # noqa: PLC0415

    attempts = []

    def fail(*_: Any) -> None:
        attempts.append(1)
        msg = "not lowerable"
        raise NativeLoweringError(msg)

    monkeypatch.setattr(Native, "__post_init__", fail)
    a = _analysis(SCENARIOS, **EXTRA)
    with caplog.at_level(logging.DEBUG, logger=_integrator.__name__):
        res = analysis.execute(_model(), a)
    ref = analysis.execute(_model(), a, integrator=_scipy())
    errors = _assert_equal_results(res, ref, rtol=1e-12)
    assert max(errors.values()) == 0.0
    # one structure: compiled once, logged once
    assert len(attempts) == 1
    assert len([r for r in caplog.records if "compile" in r.message]) == 1


@pytest.mark.parametrize("failure", ["result", "error"])
def test_solve_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    _python_executor(monkeypatch)
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    def fail(*_: Any, **__: Any) -> None:
        if failure == "error":
            msg = "solver blew up"
            raise RuntimeError(msg)

    monkeypatch.setattr(Native, "_solve", fail)
    a = _analysis(SCENARIOS | {"strict": SCENARIOS["high"]}, **EXTRA)
    with caplog.at_level(logging.DEBUG, logger=_integrator.__name__):
        res = analysis.execute(_model(), a)
    ref = analysis.execute(_model(), a, integrator=_scipy())
    errors = _assert_equal_results(res, ref, rtol=1e-12)
    assert max(errors.values()) == 0.0
    assert len([r for r in caplog.records if "failed a solve" in r.message]) == 1


def test_failed_point_needs_scipy_to_fail_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _python_executor(monkeypatch)
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    monkeypatch.setattr(Native, "_solve", lambda *_, **__: None)
    m = _model()
    m.add_parameter("broken", 0.0)
    # inf / nan rates with broken = 1, which Scipy fails on as well
    m.update_reaction(
        "v_y",
        lambda k, y, b: k * y / (1.0 - b),
        args=["k_y", "y", "broken"],
    )
    failing = {
        "parameters": {"broken": 1.0},
        "simulate": {"kind": "timeCourse", "tEval": TIMES},
    }
    a = _analysis({"bad": failing | {"allowFailure": True}, "ok": SCENARIOS["high"]})
    res = analysis.execute(m, a)
    assert res.scenarios["bad"].isna().all().all()
    assert not res.scenarios["ok"].isna().any().any()
    with pytest.raises(ScenarioFailed, match="bad"):
        analysis.execute(m, _analysis({"bad": failing}))


def test_scipy_retries_from_the_state_the_solve_started_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    m = _model()
    y0 = (1.0, 0.5)
    integrator = NativeOrScipy(
        m, y0, None, method="Radau", rtol=TOL, atol=TOL, fallbacks=Fallbacks()
    )
    first = integrator.integrate(t_end=1.0).unwrap_or_err()
    assert isinstance(integrator.integrator, Native)
    monkeypatch.setattr(Native, "_solve", lambda *_, **__: None)
    second = integrator.integrate_time_course(
        time_points=[1.0, 2.0, 3.0]
    ).unwrap_or_err()
    assert isinstance(integrator.integrator, Scipy)
    end_of_first = np.asarray(first.values)[-1]
    second_y = np.asarray(second.values)
    np.testing.assert_array_equal(second.time, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(second_y[0], end_of_first)

    scipy = Scipy(m, tuple(end_of_first), method="Radau", rtol=TOL, atol=TOL)
    scipy.t0 = 1.0
    expected = scipy.integrate_time_course(time_points=[1.0, 2.0, 3.0])
    np.testing.assert_array_equal(second_y, expected.unwrap_or_err().values)

    # reset returns to the initial state, as Native's does
    integrator.reset()
    assert integrator.integrator.y0 == y0  # type: ignore[attr-defined]
    assert integrator.integrator.t0 == 0.0  # type: ignore[attr-defined]


def test_scipy_takes_over_the_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fallback in the middle of a simulation fires no event twice and drops none."""
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    m = _model()
    m.add_event(
        "bolus",
        _late,
        trigger_args=["time"],
        assignments={"x": Derived(fn=_more, args=["x"])},
        delay=1.0,
        once=True,
    )

    def run(integrator: Any, *, fail: bool) -> pd.DataFrame:
        sim = Simulator(m, integrator=integrator).simulate(1.0, steps=4)
        with monkeypatch.context() as patch:
            if fail:
                patch.setattr(Native, "_solve", lambda *_, **__: None)
            sim.simulate(3.0, steps=4)
        assert isinstance(sim.integrator, Scipy) or isinstance(
            sim.integrator.integrator,  # type: ignore[attr-defined]
            Scipy if fail else Native,
        )
        return sim.get_result().unwrap_or_err().get_variables()

    default = partial(
        NativeOrScipy, method="Radau", rtol=TOL, atol=TOL, fallbacks=Fallbacks()
    )
    want = run(partial(Scipy, method="Radau", rtol=TOL, atol=TOL), fail=False)
    for fail in (False, True):
        got = run(default, fail=fail)
        # max |got - Scipy| / |Scipy|; the bolus triggers at 0.5 and executes at 1.5
        np.testing.assert_allclose(got.index, want.index, rtol=1e-12)
        np.testing.assert_allclose(got, want, rtol=1e-6)


def _late(time: float) -> float:
    return time - 0.5


def _more(x: float) -> float:
    return x + 1.0


# Explicit integrators ########################################################


def test_explicit_integrator_has_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _python_executor(monkeypatch)
    from mxlpy.integrators.int_native import Native  # noqa: PLC0415

    def never(*_: Any, **__: Any) -> None:
        msg = "the default integrator was used"
        raise AssertionError(msg)

    monkeypatch.setattr(NativeOrScipy, "__init__", never)
    a = _analysis(SCENARIOS, **EXTRA)
    analysis.execute(_model(), a, integrator=_scipy())

    monkeypatch.setattr(Native, "_solve", lambda *_, **__: None)
    with pytest.raises(ScenarioFailed, match="high"):
        analysis.execute(
            _model(),
            _analysis({"high": SCENARIOS["high"]}),
            integrator=partial(Native, method="Radau"),  # type: ignore[arg-type]
        )
