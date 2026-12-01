# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import math
from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    InitialAssignment,
    KineticModelBuilder,
    Scipy,
    Simulator,
    fns,
    make_protocol,
)

pytest.importorskip("diffrax")

import jax
from diffrax import PIDController

from mxlpy.integrators import int_diffrax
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


def _final_state(model: KineticModelBuilder, integrator: type) -> np.ndarray:
    return (
        Simulator(model, integrator=integrator)
        .simulate(t_end=2.0, steps=2)
        .get_result()
        .unwrap_or_err()
        .variables.to_numpy()[-1]
    )


def _exp_mechanism(base: float, term: float) -> float:
    return base * math.exp(term)


def _hidden_state_model(seed: int) -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k1": 1.0, "k2": 0.5})
        .add_variables({"S": 1.0, "P": 0.5})
        .add_reaction(
            "v1", fns.mass_action_1s, args=["S", "k1"], stoichiometry={"S": -1, "P": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["P", "k2"], stoichiometry={"P": -1}
        )
        .add_hidden_states(
            "aug",
            n_hidden=2,
            layers=(4,),
            targets=["v1"],
            mechanism=_exp_mechanism,
            activation="softplus",
            init_scale=0.5,
            seed=seed,
        )
    )


def test_diffrax_weights_are_runtime_arguments() -> None:
    # Same structure, so all three share one compiled solve
    updated = _hidden_state_model(3)
    name, value = next(iter(updated.get_weight_values().items()))
    updated.update_addressable({name: value + 2.0})
    for model in (_hidden_state_model(3), _hidden_state_model(4), updated):
        np.testing.assert_allclose(
            _final_state(model, Diffrax), _final_state(model, Scipy), rtol=RTOL
        )


def _assigned_model(k: float) -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_variables({"x": 1.0})
        .add_parameters({"k": k, "k2": InitialAssignment(fn=fns.twice, args=["k"])})
        .add_reaction(
            "v", fns.mass_action_1s, args=["x", "k2"], stoichiometry={"x": -1}
        )
    )


def test_diffrax_initial_assignment_parameters() -> None:
    for model in (
        _assigned_model(1.0),
        _assigned_model(1.0).update_parameter("k", 1.5),
    ):
        np.testing.assert_allclose(
            _final_state(model, Diffrax), _final_state(model, Scipy), rtol=RTOL
        )


def _saturating(s: float, vmax: float, km: float) -> float:
    # The codegen rewrites this, so it only agrees with the model up to rounding
    return vmax * (s / km) / (1 + s / km)


def test_diffrax_accepts_steady_state_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(int_diffrax, "_CACHE", OrderedDict())
    k0, k1, km, k2 = 0.5, 3.0, 0.7, 1.3
    y0 = (k0 * km / (k1 - k0), k0 / k2)
    model = (
        KineticModelBuilder()
        .add_parameters({"k0": k0, "k1": k1, "km": km, "k2": k2})
        .add_variables({"x": y0[0], "y": y0[1]})
        .add_reaction("v0", fns.constant, args=["k0"], stoichiometry={"x": 1})
        .add_reaction(
            "v1", _saturating, args=["x", "k1", "km"], stoichiometry={"x": -1, "y": 1}
        )
        .add_reaction(
            "v2", fns.mass_action_1s, args=["y", "k2"], stoichiometry={"y": -1}
        )
    )
    integrator = Diffrax(model, y0)
    assert (
        _compile(model, integrator.solver, integrator.stepsize_controller, 0.0, y0)
        is not None
    )
