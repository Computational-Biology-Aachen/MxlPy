# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

import numpy as np
import pandas as pd
import pytest

from mxlpy import KineticModelBuilder, Scipy, Simulator, fns, make_protocol

pytest.importorskip("diffrax")

from mxlpy.integrators.int_diffrax import Diffrax

# Diffrax runs in JAX's default float32
# Diffrax names its jacobian field `jac`, IntegratorProtocol `jacobian`
RTOL = 1e-5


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
        Simulator(get_model(), integrator=Diffrax)  # pyright: ignore[reportArgumentType]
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
        Simulator(get_model(), integrator=Diffrax)  # pyright: ignore[reportArgumentType]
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
