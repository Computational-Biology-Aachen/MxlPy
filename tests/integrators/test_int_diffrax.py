# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Scipy, Simulator, fns, make_protocol

pytest.importorskip("diffrax")

import jax
from diffrax import PIDController

from mxlpy.integrators.int_diffrax import Diffrax, _compile

# Kvaerno5's dense output between steps limits the accuracy at saved time
# points to ~3e-6 at the default rtol = atol = 1e-8
RTOL = 5e-6


def get_model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k_in": 1.0, "k_out": 0.5})
        .add_variables({"x": 0.0})
        .add_reaction("v_in", fns.constant, args=["k_in"], stoichiometry={"x": 1})
        .add_reaction(
            "v_out", fns.mass_action_1s, args=["x", "k_out"], stoichiometry={"x": -1}
        )
    )


PROTOCOL = make_protocol([(1, {"k_in": 1.0}), (2, {"k_in": 2.0}), (1, {"k_in": 0.0})])


def test_diffrax_integrate() -> None:
    res = Diffrax(get_model(), (0.0,)).integrate(t_end=1.0, steps=4).unwrap_or_err()
    np.testing.assert_allclose(res.time, np.linspace(0, 1, 5))
    np.testing.assert_allclose(
        np.asarray(res.values)[:, 0], 2 * (1 - np.exp(-0.5 * res.time)), rtol=RTOL
    )


def test_diffrax_integrate_continues() -> None:
    integrator = Diffrax(get_model(), (0.0,))
    integrator.integrate(t_end=1.0, steps=4)
    res = integrator.integrate(t_end=2.0, steps=4).unwrap_or_err()
    np.testing.assert_allclose(res.time, np.linspace(1, 2, 5))
    np.testing.assert_allclose(
        np.asarray(res.values)[:, 0], 2 * (1 - np.exp(-0.5 * res.time)), rtol=RTOL
    )


def test_diffrax_reset() -> None:
    integrator = Diffrax(get_model(), (0.0,))
    integrator.integrate(t_end=1.0, steps=4)
    integrator.reset()
    assert integrator.t0 == 0
    assert integrator.y0 == (0.0,)


def test_diffrax_simulate_protocol() -> None:
    expected = (
        Simulator(get_model(), integrator=Scipy)
        .simulate_protocol(PROTOCOL, time_points_per_step=5)
        .get_result()
        .unwrap_or_err()
        .variables
    )
    variables = (
        Simulator(get_model(), integrator=Diffrax)
        .simulate_protocol(PROTOCOL, time_points_per_step=5)
        .get_result()
        .unwrap_or_err()
        .variables
    )
    pd.testing.assert_index_equal(variables.index, expected.index)
    np.testing.assert_allclose(variables.to_numpy(), expected.to_numpy(), rtol=RTOL)


def test_diffrax_simulate_protocol_time_course() -> None:
    time_points = np.array([0.0, 0.5, 1.5, 3.0, 3.5, 4.0])
    expected = (
        Simulator(get_model(), integrator=Scipy)
        .simulate_protocol_time_course(PROTOCOL, time_points=time_points)
        .get_result()
        .unwrap_or_err()
        .variables
    )
    variables = (
        Simulator(get_model(), integrator=Diffrax)
        .simulate_protocol_time_course(PROTOCOL, time_points=time_points)
        .get_result()
        .unwrap_or_err()
        .variables
    )
    pd.testing.assert_index_equal(variables.index, expected.index)
    np.testing.assert_allclose(variables.to_numpy(), expected.to_numpy(), rtol=RTOL)


def test_diffrax_steady_state_after_protocol() -> None:
    def steady_state(integrator: type) -> pd.DataFrame:
        return (
            Simulator(get_model(), integrator=integrator)
            .simulate_protocol(PROTOCOL)
            .simulate_to_steady_state()
            .get_result()
            .unwrap_or_err()
            .variables
        )

    np.testing.assert_allclose(
        steady_state(Diffrax).iloc[-1], steady_state(Scipy).iloc[-1], atol=1e-6
    )


def _guarded_mass_action(x: float, k: float) -> float:
    # Valid at runtime, but the codegen can't parse try statements
    try:
        return k * x
    except ZeroDivisionError:
        return 0.0


def _halving_mass_action(x: float, k: float) -> float:
    # The codegen silently drops the loop, compiling this to k * x
    for _ in range(2):
        x = x / 2
    return k * x


def test_diffrax_falls_back_for_models_codegen_miscompiles() -> None:
    def simulate(integrator: type) -> pd.DataFrame:
        model = (
            get_model()
            .update_variable("x", 3.0)
            .update_reaction("v_out", fn=_halving_mass_action)
        )
        return (
            Simulator(model, integrator=integrator)
            .simulate(t_end=2.0, steps=4)
            .get_result()
            .unwrap_or_err()
            .variables
        )

    model = get_model().update_reaction("v_out", fn=_halving_mass_action)
    integrator = Diffrax(model, (3.0,))
    assert (
        _compile(model, integrator.solver, integrator.stepsize_controller, 0.0, (3.0,))
        is None
    )
    np.testing.assert_allclose(
        simulate(Diffrax).to_numpy(), simulate(Scipy).to_numpy(), rtol=RTOL
    )


def test_diffrax_solves_in_float64() -> None:
    res = (
        Diffrax(
            get_model(),
            (0.0,),
            stepsize_controller=PIDController(rtol=1e-12, atol=1e-12),
        )
        .integrate(t_end=5.0, steps=10)
        .unwrap_or_err()
    )
    expected = 2 * (1 - np.exp(-0.5 * res.time[1:]))
    rel_err = np.abs(np.asarray(res.values)[1:, 0] / expected - 1)
    # Out of reach for float32, whose machine epsilon is 1.2e-7
    assert rel_err.max() < 1e-9
    assert not jax.config.jax_enable_x64


def test_diffrax_protocol_does_not_retrace() -> None:
    model = get_model()
    integrator = Diffrax(model, (0.0,))
    compiled = _compile(
        model, integrator.solver, integrator.stepsize_controller, 0.0, (0.0,)
    )
    assert compiled is not None
    # A number of time points no other test uses, as the trace is shared
    n_traces = compiled.solve._cache_size()  # type: ignore[attr-defined]
    for _ in range(2):
        Simulator(get_model(), integrator=Diffrax).simulate_protocol(
            PROTOCOL, time_points_per_step=7
        )
    assert compiled.solve._cache_size() == n_traces + 1  # type: ignore[attr-defined]


def test_diffrax_parameter_update_is_honoured() -> None:
    def simulate(integrator: type) -> pd.DataFrame:
        sim = Simulator(get_model(), integrator=integrator).simulate(t_end=2.0, steps=4)
        return (
            sim.update_parameter("k_out", 2.0)
            .simulate(t_end=4.0, steps=4)
            .get_result()
            .unwrap_or_err()
            .variables
        )

    np.testing.assert_allclose(
        simulate(Diffrax).to_numpy(), simulate(Scipy).to_numpy(), rtol=RTOL
    )


def test_diffrax_falls_back_for_models_codegen_rejects() -> None:
    model = get_model().update_reaction("v_out", fn=_guarded_mass_action)
    integrator = Diffrax(model, (0.0,))
    assert (
        _compile(model, integrator.solver, integrator.stepsize_controller, 0.0, (0.0,))
        is None
    )

    res = integrator.integrate(t_end=1.0, steps=4).unwrap_or_err()
    np.testing.assert_allclose(
        np.asarray(res.values)[:, 0], 2 * (1 - np.exp(-0.5 * res.time)), rtol=RTOL
    )
    assert not jax.config.jax_enable_x64


def test_diffrax_plain_callable_rhs() -> None:
    res = (
        Diffrax(lambda _, y: tuple(-i for i in y), (1.0,))
        .integrate(t_end=1.0, steps=4)
        .unwrap_or_err()
    )
    np.testing.assert_allclose(
        np.asarray(res.values)[:, 0], np.exp(-res.time), rtol=RTOL
    )
