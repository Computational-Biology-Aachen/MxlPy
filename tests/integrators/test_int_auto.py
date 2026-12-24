# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The default integrator: Native where it compiles the model, else the fallback."""

from __future__ import annotations

import math
from functools import partial
from typing import cast

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    Derived,
    Model,
    Simulator,
    adjoint_sensitivities,
    fit,
    fns,
    forward_sensitivities,
    mc,
    mca,
    scan,
)
from mxlpy.integrators import (
    Auto,
    DefaultIntegrator,
    FallbackIntegrator,
    Scipy,
    int_auto,
    resolve_integrator,
)
from mxlpy.integrators.int_native import Native
from mxlpy.runners import KineticRunner, precompile
from mxlpy.types import IntegrationFailure

_TIMES = np.linspace(0.0, 2.0, 5)


def _opaque(s: float, k: float) -> float:
    """Mass action that can't be lowered: `np.interp` has no symbolic form."""
    return k * float(np.interp(s, [0.0, 10.0], [0.0, 10.0]))


def _model(fn: object = fns.mass_action_1s) -> Model:
    return (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", fn, args=["x", "k"], stoichiometry={"x": -1})  # type: ignore[arg-type]
    )


def _past(time: float, at: float) -> bool:
    return time >= at


def _one() -> float:
    return 1.0


def _with_event(fn: object) -> Model:
    model = _model(fn).add_parameter("at", 1.0)
    return model.add_event(
        "refill",
        _past,
        trigger_args=["time", "at"],
        assignments={"x": Derived(fn=_one, args=[])},
    )


@pytest.fixture(params=["lowerable", "opaque"])
def fn(request: pytest.FixtureRequest) -> object:
    return fns.mass_action_1s if request.param == "lowerable" else _opaque


def _inner(model: Model) -> object:
    sim = Simulator(model)
    assert isinstance(sim.integrator, Auto)
    return sim.integrator.integrator


def _x(sim: Simulator) -> pd.Series:
    return cast(pd.Series, sim.get_result().unwrap_or_err().variables["x"])


def test_is_the_default() -> None:
    assert DefaultIntegrator is Auto


def test_native_for_lowerable_models() -> None:
    inner = _inner(_model())
    assert isinstance(inner, Native)
    assert inner.method == "CVODE_BDF"


def test_fallback_for_opaque_models() -> None:
    assert isinstance(_inner(_model(_opaque)), FallbackIntegrator)


def test_fallback_without_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_backend() -> str:
        raise ImportError

    monkeypatch.setattr("mxlpy.integrators.int_native._pick_backend", no_backend)
    model = _model().add_parameter("unused", 1.0)
    assert isinstance(_inner(model), FallbackIntegrator)
    monkeypatch.undo()
    # not remembered as the model's fault
    assert isinstance(_inner(model), Native)


def test_scipy_for_opaque_models_with_events() -> None:
    model = _with_event(_opaque)
    assert isinstance(_inner(model), Scipy)
    assert Simulator(model).simulate(2.0).get_result().value is not None


def test_events_on_native() -> None:
    assert isinstance(_inner(_with_event(fns.mass_action_1s)), Native)


def test_solves_like_scipy(fn: object) -> None:
    got = _x(Simulator(_model(fn)).simulate_time_course(_TIMES))
    want = _x(Simulator(_model(fn), integrator=Scipy).simulate_time_course(_TIMES))
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_tolerances_reach_the_solver() -> None:
    sim = Simulator(_model(), integrator=partial(Auto, rtol=1e-5))
    assert sim.integrator.integrator.rtol == 1e-5  # type: ignore[attr-defined]
    sim.integrator.atol = 1e-4  # type: ignore[attr-defined]
    assert sim.integrator.integrator.atol == 1e-4  # type: ignore[attr-defined]


def test_failed_solve_is_not_retried() -> None:
    res = Simulator(_model(), integrator=Auto)
    res.integrator.integrator.nmax = 1  # type: ignore[attr-defined]
    assert isinstance(res.simulate(100.0).get_result().value, IntegrationFailure)
    assert isinstance(res.integrator.integrator, Native)  # type: ignore[attr-defined]


def test_model_made_opaque_after_construction() -> None:
    model = _model()
    sim = Simulator(model).simulate(1.0)
    model.update_reaction("v", fn=_opaque)
    sim.simulate(2.0)
    assert isinstance(sim.integrator.integrator, Scipy)  # type: ignore[attr-defined]
    assert _x(sim).iloc[-1] == pytest.approx(math.exp(-2), rel=1e-5)


def test_uncompilable_is_remembered(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(_opaque)
    Simulator(model)
    monkeypatch.setattr(int_auto, "_UNCOMPILABLE_SIZE", 0)

    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Native was tried again")

    monkeypatch.setattr("mxlpy.integrators.int_native.Native", fail)
    assert isinstance(_inner(model), FallbackIntegrator)


def test_resolve() -> None:
    assert resolve_integrator(Scipy, _model()) is Scipy
    resolved = resolve_integrator(partial(Auto, rtol=1e-6), _model())
    assert resolved.func is Native  # type: ignore[attr-defined]
    assert resolved.keywords == {"method": "CVODE_BDF", "rtol": 1e-6}  # type: ignore[attr-defined]
    mixed = resolve_integrator(Auto, _model(), _model(_opaque))
    assert mixed.func is FallbackIntegrator  # type: ignore[attr-defined]


def test_precompile(fn: object) -> None:
    precompile(KineticRunner(), _model(fn))


def test_scan_and_mc(fn: object) -> None:
    values = pd.DataFrame({"k": [0.5, 1.0]})
    for res in (
        scan.time_course(_model(fn), to_scan=values, time_points=_TIMES),
        mc.time_course(_model(fn), mc_to_scan=values, time_points=_TIMES),
    ):
        final = cast(pd.DataFrame, res.variables["x"].unstack(0)).iloc[-1]
        np.testing.assert_allclose(final, np.exp(-2 * values["k"]), rtol=1e-5)


@pytest.mark.parametrize("method", ["auto", "forward", "discrete_adjoint"])
def test_sensitivities(fn: object, method: str) -> None:
    if fn is _opaque:
        pytest.skip("opaque rate functions have no symbolic derivatives")
    cotangents = pd.DataFrame({"x": np.ones(len(_TIMES))}, index=_TIMES)
    res = adjoint_sensitivities.time_course(
        _model(fn),
        cotangents,
        ["k"],
        method=method,  # type: ignore[arg-type]
    ).unwrap_or_err()
    want = (-_TIMES * np.exp(-_TIMES)).sum()
    assert cast(float, res.gradient["k"]) == pytest.approx(want, rel=1e-4)


def test_finite_difference_sensitivities_of_opaque_models() -> None:
    res = forward_sensitivities.time_course(
        _model(_opaque), _TIMES, ["k"], method="finite_difference"
    ).unwrap_or_err()
    np.testing.assert_allclose(
        res.derivatives["k"]["x"], -_TIMES * np.exp(-_TIMES), rtol=1e-4, atol=1e-6
    )


def test_fit(fn: object) -> None:
    data = pd.DataFrame({"x": np.exp(-2 * _TIMES)}, index=_TIMES)
    res = fit.time_course(
        _model(fn), p0={"k": 1.0}, data=data, minimizer=fit.LocalScipyMinimizer()
    ).unwrap_or_err()
    assert res.best_pars["k"] == pytest.approx(2.0, rel=1e-4)


def test_response_coefficients(fn: object) -> None:
    res = mca.response_coefficients(_model(fn), to_scan=["k"], disable_tqdm=True)
    assert np.isfinite(res.variables.to_numpy()).all()
