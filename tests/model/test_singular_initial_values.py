# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""A derived value that is singular at the initial state doesn't break the model."""

from __future__ import annotations

import math

import pytest

from mxlpy import KineticModelBuilder, Simulator
from mxlpy.symbolic.jacobian import all_parameter_values


def _inverse(x: float) -> float:
    return 1 / x


def _decay(k: float, x: float) -> float:
    return k * x


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variable("x", 0.0)
        .add_derived("inv", _inverse, args=["x"])
        .add_reaction("v", _decay, args=["k", "x"], stoichiometry={"x": -1})
    )


def test_cache_divides_by_zero_as_ieee() -> None:
    assert all_parameter_values(_model()) == {"k": 1.0}


@pytest.mark.parametrize("integrator", ["scipy", "native"])
def test_outputs_of_a_singular_initial_state(integrator: str) -> None:
    """Singular only at the model's own initial value, not along the run."""
    kwargs = {}
    if integrator == "native":
        kwargs["integrator"] = pytest.importorskip("mxlpy.integrators").Native
    sim = Simulator(_model(), y0={"x": 1.0}, **kwargs)
    res = sim.simulate(1.0).get_result().unwrap_or_err()
    inv = res.get_combined()["inv"]
    assert inv.iloc[0] == pytest.approx(1.0)
    assert inv.iloc[-1] == pytest.approx(math.e, rel=1e-4)
