# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Tests for the solver-native event system."""

from __future__ import annotations

import math
import sys
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mxlpy import (
    Derived,
    Event,
    Model,
    Scipy,
    Simulator,
    fit,
    forward_sensitivities,
    make_protocol,
)
from mxlpy._kinetic_builder import ArityMismatchError
from mxlpy.integrators._native.backends import problem
from mxlpy.integrators.abstract import MockIntegrator
from mxlpy.runners import KineticRunner
from mxlpy.simulation import _align_time
from mxlpy.types import InitialAssignment, NoSteadyState

# What the tests simulate with: every integrator that runs events, with the same rules
INTEGRATOR: Any = Scipy


def _native(backend: str) -> Any:
    from mxlpy.integrators import Native  # noqa: PLC0415

    return partial(Native, backend=backend, method="LSODA")


@pytest.fixture(autouse=True, params=["scipy", "llvm", "wasm"])
def _integrator(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.param != "scipy":
        if (reason := problem(request.param)) is not None:
            pytest.skip(reason)
        monkeypatch.setattr(sys.modules[__name__], "INTEGRATOR", _native(request.param))


# ---------------------------------------------------------------------------
# Helper rate functions (no lambdas per codebase convention)
# ---------------------------------------------------------------------------


def trigger_at_t5(t: float) -> float:
    return t - 5.0


def trigger_a_crosses_half(a: float) -> float:
    return a - 0.5


def trigger_falling(a: float) -> float:
    return a - 0.5


def set_zero() -> float:
    return 0.0


def set_two() -> float:
    return 2.0


def bump_a(a: float) -> float:
    return a + 1.0


def decay(x: float, k: float) -> float:
    return k * x


def constant_rate(k: float) -> float:
    return k


# ---------------------------------------------------------------------------
# Tests: Model.add_event / get_event_names
# ---------------------------------------------------------------------------


def test_get_event_names_empty() -> None:
    model = Model()
    assert model.get_event_names() == []


def test_add_event_returns_self() -> None:
    model = Model().add_parameter("k1", 0.1)
    result = model.add_event(
        "ev",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"k1": Derived(fn=set_zero, args=[])},
    )
    assert result is model


def test_get_event_names() -> None:
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_parameter("k1", 0.1)
        .add_parameter("k2", 0.1)
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k1": Derived(fn=set_zero, args=[])},
        )
        .add_event(
            "switch",
            trigger_a_crosses_half,
            trigger_args=["x"],
            assignments={"k2": Derived(fn=set_two, args=[])},
        )
    )
    assert model.get_event_names() == ["dose", "switch"]


def test_add_event_duplicate_name_raises() -> None:
    model = (
        Model()
        .add_parameter("k1", 0.1)
        .add_event(
            "ev",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k1": Derived(fn=set_zero, args=[])},
        )
    )
    with pytest.raises((KeyError, NameError)):
        model.add_event(
            "ev",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k1": Derived(fn=set_zero, args=[])},
        )


# ---------------------------------------------------------------------------
# Tests: Event evaluation helpers
# ---------------------------------------------------------------------------


def test_event_evaluate_trigger() -> None:
    event = Event(
        trigger_fn=trigger_at_t5,
        trigger_args=["time"],
        assignments={},
    )
    assert event.evaluate_trigger({"time": 3.0}) == pytest.approx(-2.0)
    assert event.evaluate_trigger({"time": 7.0}) == pytest.approx(2.0)


def test_event_apply_assignments_static() -> None:
    event = Event(
        trigger_fn=trigger_at_t5,
        trigger_args=["time"],
        assignments={"k1": Derived(fn=set_zero, args=[])},
    )
    result = event.apply_assignments({"time": 5.0, "k1": 1.0})
    assert result == {"k1": 0.0}


def test_event_apply_assignments_dynamic() -> None:
    event = Event(
        trigger_fn=trigger_a_crosses_half,
        trigger_args=["A"],
        assignments={"A": Derived(fn=bump_a, args=["A"])},
    )
    result = event.apply_assignments({"A": 0.5})
    assert result == {"A": pytest.approx(1.5)}


def test_event_apply_assignments_chains_through_earlier_targets() -> None:
    """A later assignment must see an earlier one's newly computed value.

    This matches the order the integrator applies tied/simultaneous
    assignments in during a real simulation (see integrators/_events.py).
    """

    def echo(v: float) -> float:
        return v

    event = Event(
        trigger_fn=trigger_a_crosses_half,
        trigger_args=["A"],
        assignments={
            "a": Derived(fn=set_two, args=[]),
            "b": Derived(fn=echo, args=["a"]),
        },
    )
    result = event.apply_assignments({"A": 0.5, "a": 0.0})
    assert result == {"a": pytest.approx(2.0), "b": pytest.approx(2.0)}


# ---------------------------------------------------------------------------
# Tests: Simulation with events
# ---------------------------------------------------------------------------


def _decay_model_with_dose() -> Model:
    """Decaying species x; at t=5 reset x to 2."""
    return (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
        )
    )


def test_time_triggered_event_resets_variable() -> None:
    """x decays, then at t=5 it is reset to 2."""
    model = _decay_model_with_dose()
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    variables = result.get_variables()
    x = variables["x"]

    # Before event: x < 1.0 (decaying from 1)
    x_before = x[x.index < 5].iloc[-1]
    assert x_before < 1.0

    # After event: x jumps to 2, then decays again
    x_after = x[x.index > 5].iloc[0]
    assert x_after == pytest.approx(2.0, abs=0.05)

    # At t=10: x < 2 (decayed from reset)
    x_end = x.iloc[-1]
    assert x_end < 2.0


def test_parameter_assignment_event() -> None:
    """At t=5, set parameter k to 0 so decay stops."""

    def set_k_zero() -> float:
        return 0.0

    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.5)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "freeze",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k": Derived(fn=set_k_zero, args=[])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=20).get_result().unwrap_or_err()

    variables = result.get_variables()
    x = variables["x"]

    # After t=5, k=0 so x should be roughly constant
    x_at_6 = float(x[x.index >= 6].iloc[0])
    x_at_15 = float(x[x.index >= 15].iloc[0])
    assert abs(x_at_15 - x_at_6) < 0.01


def test_direction_rising_only() -> None:
    """Rising-only event fires when A goes from below 0.5 to above, not the reverse."""

    def oscillate(x: float, omega: float) -> float:
        return omega * (1.0 - x)

    def trigger_x(x: float) -> float:
        return x - 0.5

    counter: list[float] = []

    def record_time(t: float) -> float:
        counter.append(t)
        return 0.0  # no-op assignment value

    model = (
        Model()
        .add_variable("x", 0.0)
        .add_parameter("omega", 2.0)
        .add_reaction("v", oscillate, args=["x", "omega"], stoichiometry={"x": 1})
        .add_event(
            "rising_cross",
            trigger_x,
            trigger_args=["x"],
            assignments={"omega": Derived(fn=set_two, args=[])},
            direction="rising",
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=5).get_result().unwrap_or_err()
    variables = result.get_variables()

    # x approaches 1 from 0; crosses 0.5 from below exactly once
    x = variables["x"]
    # After crossing, omega is reset to 2 (unchanged), but no error should occur
    assert float(x.iloc[-1]) > 0.4


def test_once_fires_once() -> None:
    """A `once` event fires at most once."""

    def trigger_growing(x: float) -> float:
        return x - 0.3

    def grow(x: float, k: float) -> float:
        return k * x

    def set_small() -> float:
        return 0.01

    model = (
        Model()
        .add_variable("x", 0.1)
        .add_parameter("k", 1.0)
        .add_reaction("v", grow, args=["x", "k"], stoichiometry={"x": 1})
        .add_event(
            "once",
            trigger_growing,
            trigger_args=["x"],
            # Reset to small positive so growth can resume; x=0 stays at 0.
            assignments={"x": Derived(fn=set_small, args=[])},
            once=True,
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()
    variables = result.get_variables()
    x = variables["x"]

    # After first reset (x→0.01), x grows again and will pass 0.3 again.
    # Because once=True the event does NOT fire a second time,
    # so x keeps growing past 0.3 and should be >> 0.3 at t=10.
    assert float(x.iloc[-1]) > 0.3


def test_old_persistent_kwarg_raises() -> None:
    """The removed `persistent=` kwarg fails loudly instead of changing meaning."""
    with pytest.raises(TypeError):
        Model().add_variable("x", 0.0).add_event(
            "e",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
            persistent=False,  # type: ignore[call-arg]
        )
    with pytest.raises(TypeError):
        Event(
            trigger_fn=trigger_at_t5,
            trigger_args=["time"],
            assignments={},
            persistent=False,  # type: ignore[call-arg]
        )


def test_non_scipy_integrator_with_events_raises() -> None:
    """Events require Scipy; other integrators raise NotImplementedError.

    Uses MockIntegrator directly (rather than DefaultIntegrator) so this test
    exercises the guard regardless of whether Assimulo is installed - relying
    on DefaultIntegrator left this guard with zero coverage in CI, since
    DefaultIntegrator falls back to Scipy there.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "ev",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
        )
    )
    with pytest.raises(NotImplementedError, match="Scipy"):
        Simulator(model, integrator=MockIntegrator)


def test_non_scipy_integrator_events_added_after_construction_raises() -> None:
    """The events-require-Scipy guard must also catch events added post-construction.

    Simulator._initialise_integrator() only runs at construction/reset time,
    but the model is a live reference the caller can keep mutating - so the
    guard must be re-checked at every simulate*() entry point too, not just
    once up front.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
    )
    sim = Simulator(model, integrator=MockIntegrator)

    model.add_event(
        "ev",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=set_two, args=[])},
    )

    with pytest.raises(NotImplementedError, match="Scipy"):
        sim.simulate(t_end=10)
    with pytest.raises(NotImplementedError, match="Scipy"):
        sim.simulate_time_course([1.0, 2.0])
    with pytest.raises(NotImplementedError, match="Scipy"):
        sim.simulate_to_steady_state()


# ---------------------------------------------------------------------------
# Regression tests for review findings
# ---------------------------------------------------------------------------


def echo_k(k: float) -> float:
    return k


def test_event_sees_live_parameter_after_update_parameter() -> None:
    """update_parameter() before simulate() must not leave events on a stale snapshot."""
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "capture",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=echo_k, args=["k"])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    sim.update_parameter("k", 42.0)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    x = result.get_variables()["x"]
    x_at_event = x[x.index >= 5].iloc[0]
    assert x_at_event == pytest.approx(42.0)


def const_rate(k: float) -> float:
    return k


def test_simulate_to_steady_state_applies_events() -> None:
    """A shutoff event mid-search must be applied, not silently ignored."""
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", const_rate, args=["k"], stoichiometry={"x": 1})
        .add_event(
            "shutoff",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k": Derived(fn=set_zero, args=[])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate_to_steady_state(tolerance=1e-6).get_result().unwrap_or_err()

    x = result.get_variables()["x"]
    assert float(x.iloc[-1]) == pytest.approx(5.0, abs=1e-3)


def grow(k: float) -> float:
    return k


def trigger_half(v: float) -> float:
    return v - 0.5


def jump_high() -> float:
    return 99.0


def mark_hit() -> float:
    return 1.0


def test_tied_events_both_apply() -> None:
    """Two events crossing zero at the same instant must both fire, not just the first."""
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_variable("y", 0.0)
        .add_variable("hit_b", 0.0)
        .add_parameter("k", 0.1)
        .add_reaction("vx", grow, args=["k"], stoichiometry={"x": 1})
        .add_reaction("vy", grow, args=["k"], stoichiometry={"y": 1})
        .add_event(
            "ev_a_jump",
            trigger_half,
            trigger_args=["x"],
            assignments={"x": Derived(fn=jump_high, args=[])},
        )
        .add_event(
            "ev_b_marks",
            trigger_half,
            trigger_args=["y"],
            assignments={"hit_b": Derived(fn=mark_hit, args=[])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    hit_b = result.get_variables()["hit_b"]
    assert float(hit_b.iloc[-1]) == pytest.approx(1.0)


def trigger_five(v: float) -> float:
    return v - 5.0


def test_tied_event_does_not_fire_candidate_in_wrong_direction() -> None:
    """A same-instant near-zero trigger must not force-fire a wrong-direction event.

    x(t) = t grows through 5 (a rising crossing). y(t) starts at 10 and
    decays through 5 at the same instant (a falling crossing). ev_b is
    declared direction="rising", so even though its trigger is tied with
    ev_a's at t=5, it must not fire - the actual crossing there is falling.
    """
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_variable("y", 10.0)
        .add_variable("hit_b", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction("vx", grow, args=["k"], stoichiometry={"x": 1})
        .add_reaction("vy", grow, args=["k"], stoichiometry={"y": -1})
        .add_event(
            "ev_a_jump",
            trigger_five,
            trigger_args=["x"],
            assignments={"x": Derived(fn=jump_high, args=[])},
        )
        .add_event(
            "ev_b_marks",
            trigger_five,
            trigger_args=["y"],
            assignments={"hit_b": Derived(fn=mark_hit, args=[])},
            direction="rising",
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    hit_b = result.get_variables()["hit_b"]
    assert float(hit_b.iloc[-1]) == pytest.approx(0.0)


def set_ten() -> float:
    return 10.0


def echo_shared(shared: float) -> float:
    return shared


def test_tied_events_apply_in_declaration_order() -> None:
    """Simultaneous events without priorities run in declaration order, whichever is located first.

    "second" reads what "first" assigns, so it must run after it.
    """
    model = (
        Model()
        .add_variable("shared", 0.0)
        .add_variable("result", 0.0)
        .add_event(
            "first",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"shared": Derived(fn=set_ten, args=[])},
        )
        .add_event(
            "second",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"result": Derived(fn=echo_shared, args=["shared"])},
            # With the default values_at="trigger" it would read the
            # trigger-time `shared` whatever the order (SBML semantics).
            values_at="execution",
        )
    )
    x = (
        Simulator(model, integrator=INTEGRATOR)
        .simulate(10)
        .get_result()
        .unwrap_or_err()
    )
    assert float(x.get_variables()["result"].iloc[-1]) == 10.0


def test_get_raw_events() -> None:
    model = (
        Model()
        .add_parameter("k1", 0.1)
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k1": Derived(fn=set_zero, args=[])},
        )
    )
    raw = model.get_raw_events()
    assert list(raw) == ["dose"]
    assert isinstance(raw["dose"], Event)


def test_remove_event() -> None:
    model = (
        Model()
        .add_parameter("k1", 0.1)
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k1": Derived(fn=set_zero, args=[])},
        )
    )
    model.remove_event("dose")
    assert model.get_event_names() == []

    # Name is freed for reuse after removal.
    model.add_event(
        "dose",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"k1": Derived(fn=set_zero, args=[])},
    )
    assert model.get_event_names() == ["dose"]


def test_remove_event_missing_raises() -> None:
    model = Model()
    with pytest.raises(KeyError):
        model.remove_event("missing")


def test_add_event_unknown_assignment_target_raises() -> None:
    """An assignment target that isn't a raw variable or parameter must be
    rejected at add_event() time, not surface as a mid-simulation KeyError
    from update_parameter()/update_variable().
    """
    model = Model().add_variable("x", 1.0).add_parameter("k", 0.1)
    with pytest.raises(KeyError, match="k2"):
        model.add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"k2": Derived(fn=set_zero, args=[])},
        )
    # The rejected event must not have been partially registered.
    assert model.get_event_names() == []


def test_add_events_batch() -> None:
    model = Model().add_variable("x", 1.0).add_parameter("k", 0.1)
    model.add_events(
        {
            "dose": Event(
                trigger_fn=trigger_at_t5,
                trigger_args=["time"],
                assignments={"x": Derived(fn=set_two, args=[])},
            ),
            "shutoff": Event(
                trigger_fn=trigger_at_t5,
                trigger_args=["time"],
                assignments={"k": Derived(fn=set_zero, args=[])},
            ),
        }
    )
    assert set(model.get_event_names()) == {"dose", "shutoff"}


def test_remove_events_batch() -> None:
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
        )
        .add_event(
            "shutoff",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
        )
    )
    model.remove_events(["dose", "shutoff"])
    assert model.get_event_names() == []


# ---------------------------------------------------------------------------
# Regression tests: events referencing derived (non-raw) quantities
# ---------------------------------------------------------------------------


def double_k(k: float) -> float:
    return 2 * k


def echo_k2(k2: float) -> float:
    return k2


def test_event_assignment_can_reference_derived_parameter() -> None:
    """Assignments must resolve the full arg namespace, not just base params/vars."""
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_derived("k2", double_k, args=["k"])
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=echo_k2, args=["k2"])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    x = result.get_variables()["x"]
    x_at_event = x[x.index >= 5].iloc[0]
    assert x_at_event == pytest.approx(0.2)


def ratio(x: float, k: float) -> float:
    return x / k


def trigger_ratio_above_5(r: float) -> float:
    return r - 5.0


def set_half() -> float:
    return 0.5


def test_event_trigger_can_reference_dynamic_derived_variable() -> None:
    """Triggers must see derived variables that depend on state, not just raw vars."""
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_derived("r", ratio, args=["x", "k"])
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "trip",
            trigger_ratio_above_5,
            trigger_args=["r"],
            assignments={"x": Derived(fn=set_half, args=[])},
            once=True,
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    x = result.get_variables()["x"]
    # r = x/k crosses 5 (i.e. x crosses 0.5) on the way down from x=1;
    # the event then resets x to 0.5.
    assert float(x.iloc[-1]) < 0.5


# ---------------------------------------------------------------------------
# Regression tests: repeating-event refiring and cross-call one-shot suppression
# ---------------------------------------------------------------------------


def cos_2t(t: float) -> float:
    return math.cos(2 * t)


def trigger_x_zero(x: float) -> float:
    return x


def increment(count: float) -> float:
    return count + 1.0


def test_repeating_event_refires_as_sole_active_event() -> None:
    """A repeating event must keep refiring even when it is the only event.

    x(t) = sin(2t)/2 has rising zero-crossings at t = 0, pi, 2*pi, 3*pi, ...
    Over [0, 10] that is 3 rising crossings after t=0 (~3.14, ~6.28, ~9.42).
    """
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_variable("fire_count", 0.0)
        .add_reaction("vx", cos_2t, args=["time"], stoichiometry={"x": 1})
        .add_event(
            "cross",
            trigger_x_zero,
            trigger_args=["x"],
            assignments={"fire_count": Derived(fn=increment, args=["fire_count"])},
            direction="rising",
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    fire_count = result.get_variables()["fire_count"]
    assert float(fire_count.iloc[-1]) >= 3


def test_once_stays_fired_across_simulate_calls() -> None:
    """A one-shot event fired in one simulate() call must stay fired in the next."""

    def trigger_growing(x: float) -> float:
        return x - 0.3

    def grow(x: float, k: float) -> float:
        return k * x

    def set_small() -> float:
        return 0.01

    def make_model() -> Model:
        return (
            Model()
            .add_variable("x", 0.1)
            .add_parameter("k", 1.0)
            .add_reaction("v", grow, args=["x", "k"], stoichiometry={"x": 1})
            .add_event(
                "once",
                trigger_growing,
                trigger_args=["x"],
                assignments={"x": Derived(fn=set_small, args=[])},
                once=True,
            )
        )

    single_call = Simulator(make_model(), integrator=INTEGRATOR)
    single_result = single_call.simulate(t_end=10).get_result().unwrap_or_err()
    x_single = float(single_result.get_variables()["x"].iloc[-1])

    split_calls = Simulator(make_model(), integrator=INTEGRATOR)
    split_calls.simulate(t_end=2).simulate(t_end=10)
    split_result = split_calls.get_result().unwrap_or_err()
    x_split = float(split_result.get_variables()["x"].iloc[-1])

    # The event must fire exactly once regardless of how the simulation is
    # chunked into simulate() calls, so both runs must land on the same
    # trajectory.
    assert x_split == pytest.approx(x_single, rel=1e-4)


def test_once_stays_fired_into_steady_state_call() -> None:
    """A one-shot event fired during simulate() must stay fired for a later
    simulate_to_steady_state() call on the same Simulator.

    integrate_to_steady_state() resets the integrator's y0/t0 back to their
    original values before searching, but that internal reset must not also
    un-fire `once` events - that guarantee is Simulator-lifetime
    state, only meant to be cleared by an explicit reset() call.
    """

    def trigger_below_half(x: float) -> float:
        return x - 0.5

    def set_zero() -> float:
        return 0.0

    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "once",
            trigger_below_half,
            trigger_args=["x"],
            assignments={"k": Derived(fn=set_zero, args=[])},
            direction="falling",
            once=True,
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    sim.simulate(t_end=2)

    assert "once" in sim.integrator.event_state.fired  # type: ignore[attr-defined]

    sim.simulate_to_steady_state(tolerance=1e-3)

    # The event must still be fired after the steady-state call - it must
    # not have been silently re-armed by integrate_to_steady_state()'s
    # internal reset().
    assert "once" in sim.integrator.event_state.fired  # type: ignore[attr-defined]


def test_requested_point_inside_post_event_buffer_window_is_kept() -> None:
    """A requested output point landing inside the tiny post-event suppression
    buffer window must appear in the results, not be silently dropped.

    After "capture" fires at t=5 (once=False, the default), the
    segment-restart loop takes a short buffer sub-step of size
    ~1e-6 * t_event before re-arming the event. A time point requested just
    inside that window used to be neither part of the buffer sub-step's
    (previously unrecorded) trajectory nor part of the next full segment,
    since t_current had already advanced past it.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.0)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "capture",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    inside_buffer_window = 5.000001
    result = (
        sim.simulate_time_course([1.0, 3.0, inside_buffer_window, 7.0, 10.0])
        .get_result()
        .unwrap_or_err()
    )

    x = result.get_variables()["x"]
    assert inside_buffer_window in x.index
    assert float(x[inside_buffer_window]) == pytest.approx(2.0)


def test_update_variable_preserves_fired_names_across_calls() -> None:
    """update_variable()/update_variables() rebuild the integrator to pick up
    the new y0, but that rebuild must not be treated as a reset: a
    once=True event that already fired must stay fired afterwards.
    """

    def trigger_growing(x: float) -> float:
        return x - 0.3

    def grow(x: float, k: float) -> float:
        return k * x

    def set_small() -> float:
        return 0.01

    model = (
        Model()
        .add_variable("x", 0.1)
        .add_variable("y", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", grow, args=["x", "k"], stoichiometry={"x": 1})
        .add_event(
            "once",
            trigger_growing,
            trigger_args=["x"],
            assignments={"x": Derived(fn=set_small, args=[])},
            once=True,
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    sim.simulate(t_end=2)
    # Unrelated mid-simulation state tweak - must not resurrect the event.
    sim.update_variable("y", 5.0)
    result = sim.simulate(t_end=10).get_result().unwrap_or_err()

    x = result.get_variables()["x"]
    # If the event refired, x would be reset back down near 0.01 a second
    # time instead of growing unboundedly past 0.3 again.
    assert float(x.iloc[-1]) > 0.3


def test_rename_event_updates_registry() -> None:
    """Renaming an event itself must move its entry in the event registry,
    not just its id, otherwise get_event_names() goes stale and the freed
    old name can silently collide with a later add_event().
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
        )
    )
    model.rename("dose", "drug_dose")

    assert model.get_event_names() == ["drug_dose"]
    raw = model.get_raw_events()
    assert "drug_dose" in raw
    assert "dose" not in raw


def test_rename_referenced_name_updates_event_args() -> None:
    """Renaming a variable referenced by an event's trigger/assignment must
    update the event's trigger_args and assignment target, not leave it
    pointing at the now-nonexistent old name.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "dose",
            trigger_x_zero,
            trigger_args=["x"],
            assignments={"x": Derived(fn=set_two, args=[])},
        )
    )
    model.rename("x", "conc")

    event = model.get_raw_events()["dose"]
    assert event.trigger_args == ["conc"]
    assert set(event.assignments) == {"conc"}

    # Must actually be simulatable afterwards, not just internally consistent.
    sim = Simulator(model, integrator=INTEGRATOR)
    result = sim.simulate(t_end=1).get_result().unwrap_or_err()
    assert "conc" in result.get_variables().columns


def test_get_unused_parameters_excludes_event_only_parameter() -> None:
    """A parameter only referenced from an event's trigger/assignment must
    not be reported as unused - it is load-bearing for the event.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("threshold", 0.5)
        .add_parameter("truly_unused", 1.0)
        .add_event(
            "dose",
            trigger_a_crosses_half,
            trigger_args=["x"],
            assignments={"x": Derived(fn=bump_a, args=["threshold"])},
        )
    )
    assert model.get_unused_parameters() == {"truly_unused"}


def test_add_event_trigger_arity_mismatch_raises() -> None:
    """A trigger_fn/trigger_args arity mismatch must raise ArityMismatchError
    eagerly (like every other model component), not a bare TypeError deep
    inside solve_ivp the first time the event is actually evaluated.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_event(
            "bad",
            trigger_at_t5,
            trigger_args=[],  # trigger_at_t5 expects one arg
            assignments={"x": Derived(fn=set_two, args=[])},
        )
    )
    with pytest.raises(ArityMismatchError):
        Simulator(model, integrator=INTEGRATOR)


def test_add_event_assignment_arity_mismatch_raises() -> None:
    """An assignment Derived's fn/args arity mismatch must also raise
    ArityMismatchError eagerly, not silently at simulation time.
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_event(
            "bad",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=bump_a, args=[])},  # bump_a needs "a"
        )
    )
    with pytest.raises(ArityMismatchError):
        Simulator(model, integrator=INTEGRATOR)


# ---------------------------------------------------------------------------
# Tests: delayed events
# ---------------------------------------------------------------------------
# Base model: x(t) = t (dx/dt = k = 1), y and c constant unless assigned.


def echo_time(t: float) -> float:
    return t


def add_ten(x: float) -> float:
    return x + 10.0


def set_one() -> float:
    return 1.0


def echo_x(x: float) -> float:
    return x


def trigger_t2_and_t4(t: float) -> float:
    # Crosses zero at t=2 (falling) and t=4 (rising).
    return (t - 2.0) * (t - 4.0)


def _ramp_model() -> Model:
    return (
        Model()
        .add_variable("x", 0.0)
        .add_variable("y", 0.0)
        .add_variable("c", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", constant_rate, args=["k"], stoichiometry={"x": 1})
    )


def _ramp_with_delayed_reset(delay: float = 2.0) -> Model:
    """At t=5, reset x to 0 after `delay`."""
    return _ramp_model().add_event(
        "reset",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=set_zero, args=[])},
        delay=delay,
    )


def _rows_near(series: Any, t: float, atol: float = 1e-8) -> np.ndarray:
    return series[np.isclose(series.index, t, rtol=0.0, atol=atol)].to_numpy()


def _sim_x(model: Model, **kwargs: Any) -> Any:
    sim = Simulator(model, integrator=INTEGRATOR)
    if "time_points" in kwargs:
        sim.simulate_time_course(kwargs["time_points"])
    else:
        sim.simulate(t_end=kwargs.get("t_end", 10))
    return sim.get_result().unwrap_or_err().get_variables()


def test_delayed_variable_reset_fires_at_trigger_plus_delay() -> None:
    x = _sim_x(_ramp_with_delayed_reset())["x"]
    # No jump (and no extra row) at the trigger time.
    assert len(_rows_near(x, 5.0)) <= 1
    assert float(x[x.index < 7].iloc[-1]) < 7.0 + 1e-6
    assert float(x[x.index < 7 - 1e-6].iloc[-1]) > 6.0
    # The fire time gets the post-assignment row.
    assert _rows_near(x, 7.0)[-1] == 0.0
    assert float(x.iloc[-1]) == pytest.approx(3.0, rel=1e-6)


def test_delayed_parameter_assignment() -> None:
    model = _ramp_model().add_event(
        "stop",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"k": Derived(fn=set_zero, args=[])},
        delay=2.0,
    )
    x = _sim_x(model)["x"]
    assert float(x.iloc[-1]) == pytest.approx(7.0, rel=1e-6)


def test_delayed_assignment_uses_trigger_time_values() -> None:
    model = _ramp_model().add_event(
        "bump",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=add_ten, args=["x"])},
        delay=2.0,
    )
    x = _sim_x(model)["x"]
    # Trigger-time x=5 -> 15 at t=7 (fire-time state would give 17).
    assert _rows_near(x, 7.0)[-1] == pytest.approx(15.0, rel=1e-6)
    assert float(x.iloc[-1]) == pytest.approx(18.0, rel=1e-6)


def test_retrigger_while_pending_stacks_executions() -> None:
    model = _ramp_model().add_event(
        "mark",
        trigger_t2_and_t4,
        trigger_args=["time"],
        assignments={"c": Derived(fn=echo_time, args=["time"])},
        delay=3.0,
    )
    c = _sim_x(model, t_end=8)["c"]
    assert float(c[c.index < 5 - 1e-6].iloc[-1]) == 0.0
    assert _rows_near(c, 5.0)[-1] == pytest.approx(2.0, rel=1e-6)
    assert float(c[(c.index > 5.1) & (c.index < 6.9)].iloc[0]) == pytest.approx(
        2.0, rel=1e-6
    )
    assert _rows_near(c, 7.0)[-1] == pytest.approx(4.0, rel=1e-6)
    assert float(c.iloc[-1]) == pytest.approx(4.0, rel=1e-6)


def test_fire_once_delayed_event_is_consumed_at_trigger_time() -> None:
    model = _ramp_model().add_event(
        "mark",
        trigger_t2_and_t4,
        trigger_args=["time"],
        assignments={"c": Derived(fn=echo_time, args=["time"])},
        delay=3.0,
        once=True,
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    sim.simulate(t_end=3)
    integrator = sim.integrator
    assert "mark" in integrator.event_state.fired
    assert len(integrator.event_state.pending) == 1
    sim.simulate(t_end=8)
    assert integrator.event_state.pending == []
    c = sim.get_result().unwrap_or_err().get_variables()["c"]
    # Only the t=2 trigger executes (at t=5); the crossing at t=4 queues nothing.
    assert float(c.iloc[-1]) == pytest.approx(2.0, rel=1e-6)


def test_pending_execution_carries_across_simulate_calls() -> None:
    sim = Simulator(_ramp_with_delayed_reset(), integrator=INTEGRATOR)
    sim.simulate(t_end=6)
    integrator = sim.integrator
    assert [p.fire for p in integrator.event_state.pending] == [pytest.approx(7.0)]
    sim.simulate(t_end=10)
    x = sim.get_result().unwrap_or_err().get_variables()["x"]
    rows = _rows_near(x, 7.0)
    assert rows[-1] == 0.0
    assert float(x.iloc[-1]) == pytest.approx(3.0, rel=1e-6)


def test_reset_clears_pending_executions() -> None:
    sim = Simulator(_ramp_with_delayed_reset(), integrator=INTEGRATOR)
    sim.simulate(t_end=6)
    integrator = sim.integrator
    assert len(integrator.event_state.pending) == 1
    integrator.reset()
    assert integrator.event_state.pending == []


def test_update_variable_keeps_pending_executions() -> None:
    sim = Simulator(_ramp_with_delayed_reset(), integrator=INTEGRATOR)
    sim.simulate(t_end=6)
    sim.update_variable("y", 1.0)
    integrator = sim.integrator
    assert len(integrator.event_state.pending) == 1
    sim.simulate(t_end=10)
    x = sim.get_result().unwrap_or_err().get_variables()["x"]
    assert float(x.iloc[-1]) == pytest.approx(3.0, rel=1e-6)


def test_delayed_fire_between_output_points() -> None:
    x = _sim_x(_ramp_with_delayed_reset(), time_points=[0.0, 6.5, 7.5, 10.0])["x"]
    assert float(x[7.5]) == pytest.approx(0.5, rel=1e-6)
    assert float(x[10.0]) == pytest.approx(3.0, rel=1e-6)


def test_delayed_fire_at_requested_output_point() -> None:
    x = _sim_x(_ramp_with_delayed_reset(), time_points=[0.0, 7.0, 10.0])["x"]
    rows = _rows_near(x, 7.0)
    assert len(rows) >= 1
    assert rows[-1] == 0.0
    assert float(x.iloc[-1]) == pytest.approx(3.0, rel=1e-6)


@pytest.mark.parametrize("delay", [5.0, 5.0 - 5e-13])
def test_delayed_fire_at_t_end(delay: float) -> None:
    sim = Simulator(_ramp_with_delayed_reset(delay), integrator=INTEGRATOR)
    sim.simulate(t_end=10)
    x = sim.get_result().unwrap_or_err().get_variables()["x"]
    integrator = sim.integrator
    assert integrator.event_state.pending == []
    # the ramp (slope 1) goes on for the 5e-13 after the reset
    assert float(x.iloc[-1]) == pytest.approx(0.0, abs=1e-12)


def test_pending_times_closer_than_eps_both_fire_in_order() -> None:
    model = (
        _ramp_model()
        .add_event(
            "first",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={
                "x": Derived(fn=set_one, args=[]),
                "y": Derived(fn=set_one, args=[]),
            },
            delay=2.0,
        )
        .add_event(
            "second",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
            delay=2.0 + 1e-12,
        )
    )
    v = _sim_x(model)
    assert float(v["y"].iloc[-1]) == 1.0
    # "second" fires last, so x restarts from 2 at t~7.
    assert float(v["x"].iloc[-1]) == pytest.approx(5.0, rel=1e-6)


def test_delay_below_restart_eps_fires_at_restart_time() -> None:
    x = _sim_x(_ramp_with_delayed_reset(1e-13))["x"]
    assert float(x.iloc[-1]) == pytest.approx(5.0, rel=1e-6)


def test_pending_time_inside_buffer_window() -> None:
    model = (
        _ramp_model()
        .add_event(
            "mark",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"y": Derived(fn=set_one, args=[])},
        )
        .add_event(
            "reset",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
            delay=1e-7,
        )
    )
    v = _sim_x(model)
    assert float(v["y"].iloc[-1]) == 1.0
    assert float(v["x"].iloc[-1]) == pytest.approx(5.0, rel=1e-6)


def test_root_tied_with_pending_sees_post_pending_state() -> None:
    def trigger_at_t7(t: float) -> float:
        return t - 7.0

    model = _ramp_with_delayed_reset().add_event(  # x -> 0 at t=7
        "copy",
        trigger_at_t7,
        trigger_args=["time"],
        assignments={"y": Derived(fn=echo_x, args=["x"])},
    )
    v = _sim_x(model)
    # Pending reset is applied first, so the root's assignment sees x=0.
    assert float(v["y"].iloc[-1]) == 0.0
    assert float(v["x"].iloc[-1]) == pytest.approx(3.0, rel=1e-6)


@pytest.mark.parametrize("delay", [-1.0, math.nan, math.inf])
def test_invalid_delay_raises(delay: float) -> None:
    with pytest.raises(ValueError, match="delay"):
        Event(
            trigger_fn=trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
            delay=delay,
        )
    model = Model().add_variable("x", 1.0)
    with pytest.raises(ValueError, match="delay"):
        model.add_event(
            "ev",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
            delay=delay,
        )
    assert model.get_event_names() == []
    # The name was not registered, so it can still be used.
    model.add_event(
        "ev",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=set_zero, args=[])},
    )


def test_add_events_passes_delay() -> None:
    model = _ramp_model().add_events(
        {
            "reset": Event(
                trigger_fn=trigger_at_t5,
                trigger_args=["time"],
                assignments={"x": Derived(fn=set_zero, args=[])},
                delay=2.0,
            )
        }
    )
    assert model.get_raw_events()["reset"].delay == 2.0


def test_steady_state_with_delayed_event_raises() -> None:
    sim = Simulator(_ramp_with_delayed_reset(), integrator=INTEGRATOR)
    with pytest.raises(NotImplementedError, match="delayed"):
        sim.simulate_to_steady_state()


def test_zero_delay_is_bit_identical_to_default() -> None:
    def run(model: Model) -> tuple[np.ndarray, np.ndarray]:
        v = _sim_x(model, t_end=10)
        return v.index.to_numpy(), v.to_numpy()

    default = _decay_model_with_dose()
    explicit = (
        Model()
        .add_variable("x", 1.0)
        .add_parameter("k", 0.1)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "dose",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_two, args=[])},
            delay=0.0,
        )
    )
    t_a, v_a = run(default)
    t_b, v_b = run(explicit)
    assert np.array_equal(t_a, t_b)
    assert np.array_equal(v_a, v_b)


# ---------------------------------------------------------------------------
# Priority, condition, initial-time firing, chaining (SBML event semantics)
# ---------------------------------------------------------------------------


def set_two_c() -> float:
    return 2.0


def set_twenty() -> float:
    return 20.0


def time_ge_zero(t: float) -> bool:
    return t >= 0.0


def time_gt_zero(t: float) -> bool:
    return t > 0.0


def plus_one(x: float) -> float:
    return x + 1.0


def never_crosses(t: float) -> float:
    return t + 1.0


def _c_at(model: Model, t: float, t_end: float = 10) -> float:
    c = _sim_x(model, t_end=t_end)["c"]
    return float(c[c.index <= t + 1e-9].iloc[-1])


def _at_t5(model: Model, name: str, fn: Any, target: str = "c", **kwargs: Any) -> Model:
    return model.add_event(
        name,
        trigger_at_t5,
        trigger_args=["time"],
        assignments={target: Derived(fn=fn, args=[])},
        direction="rising",
        **kwargs,
    )


def test_priority_runs_higher_first() -> None:
    model = _at_t5(_ramp_model(), "a", set_one, priority=1.0)
    model = _at_t5(model, "b", set_two_c, priority=2.0)
    # b (priority 2) runs first, a last: c=1.
    assert _c_at(model, 6.0) == 1.0


def test_priority_reevaluated_after_each_execution() -> None:
    model = _at_t5(_ramp_model(), "a", set_ten, priority=Derived(fn=echo_x, args=["y"]))
    model = _at_t5(model, "b", set_twenty, priority=0.5)
    model = _at_t5(model, "lift", set_two_c, target="y", priority=1.0)
    # lift (1) runs first and raises a's priority to y=2 > 0.5: a, then b.
    # Without re-evaluation a (0) would run after b (0.5) and leave c=10.
    assert _c_at(model, 6.0) == 20.0


def test_no_priority_runs_after_prioritised() -> None:
    model = _at_t5(_ramp_model(), "a", set_one)
    model = _at_t5(model, "b", set_two_c, priority=-5.0)
    assert _c_at(model, 6.0) == 1.0


def test_equal_priority_runs_in_declaration_order() -> None:
    model = _at_t5(_ramp_model(), "a", set_one, priority=1.0)
    model = _at_t5(model, "b", set_two_c, priority=1.0)
    assert _c_at(model, 6.0) == 2.0


def five_and(t: float, offset: float) -> float:
    return t - 5.0 - offset


def test_simultaneity_follows_the_time_window() -> None:
    """Events are simultaneous if they cross within rtol * (|t| + h) after the first."""

    def build(offset: float) -> Model:
        model = _ramp_model().add_parameter("offset", offset)
        return _at_t5(model, "b", set_two_c).add_event(
            "a",
            five_and,
            trigger_args=["time", "offset"],
            assignments={"c": Derived(fn=set_one, args=[])},
            direction="rising",
            priority=2.0,
        )

    # Within the window (at least 5e-8 at t=5, rtol=1e-8): one instant, a first.
    assert _c_at(build(1e-9), 6.0) == 2.0
    # Beyond it: b at t=5, a at t=5.001.
    assert _c_at(build(1e-3), 6.0) == 1.0


def test_near_zero_trigger_that_never_crosses_does_not_tie() -> None:
    """A trigger that comes close to zero at another event's instant doesn't fire."""

    def almost(t: float) -> float:
        return -1e-9 - (t - 5.0) ** 2

    model = _at_t5(_ramp_model(), "b", set_two_c).add_event(
        "a",
        almost,
        trigger_args=["time"],
        assignments={"y": Derived(fn=set_one, args=[])},
        direction="rising",
    )
    assert float(_sim_x(model, t_end=6)["y"].iloc[-1]) == 0.0


def _initial_event(condition: Any, **kwargs: Any) -> Model:
    return _ramp_model().add_event(
        "init",
        never_crosses,
        trigger_args=["time"],
        assignments={"c": Derived(fn=plus_one, args=["c"])},
        direction="rising",
        condition=Derived(fn=condition, args=["time"]),
        fire_at_initial_time=True,
        **kwargs,
    )


def test_fire_at_initial_time_uses_exact_condition() -> None:
    c = _sim_x(_initial_event(time_ge_zero), t_end=5)["c"]
    # It fires before the integration starts: t0 reports the post-event value.
    assert _rows_near(c, 0.0)[-1] == 1.0
    assert float(c.iloc[-1]) == 1.0
    # `time > 0` is false at t0, so it doesn't fire there.
    assert float(_sim_x(_initial_event(time_gt_zero), t_end=5)["c"].iloc[-1]) == 0.0


def test_initial_value_true_does_not_fire_at_t0() -> None:
    c = _sim_x(
        _ramp_model().add_event(
            "init",
            never_crosses,
            trigger_args=["time"],
            assignments={"c": Derived(fn=plus_one, args=["c"])},
            direction="rising",
            condition=Derived(fn=time_ge_zero, args=["time"]),
        ),
        t_end=5,
    )["c"]
    assert float(c.iloc[-1]) == 0.0


def test_fire_at_initial_time_not_on_continuation() -> None:
    sim = Simulator(_initial_event(time_ge_zero), integrator=INTEGRATOR)
    sim.simulate(t_end=5)
    sim.update_variable("y", 3.0)  # integrator rebuild is not a reset
    sim.simulate(t_end=10)
    c = sim.get_result().unwrap_or_err().get_variables()["c"]
    assert float(c.iloc[-1]) == 1.0


def test_fire_at_initial_time_in_steady_state() -> None:
    """The steady-state search restarts at t0, so it fires the event once there."""
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_variable("c", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "init",
            never_crosses,
            trigger_args=["time"],
            assignments={"c": Derived(fn=plus_one, args=["c"])},
            direction="rising",
            condition=Derived(fn=time_ge_zero, args=["time"]),
            fire_at_initial_time=True,
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    sim.simulate(t_end=5)
    sim.simulate_to_steady_state()
    c = sim.get_result().unwrap_or_err().get_variables()["c"]
    assert float(c.iloc[-1]) == 1.0
    sim2 = Simulator(model, integrator=INTEGRATOR).simulate_to_steady_state()
    c2 = sim2.get_result().unwrap_or_err().get_variables()["c"]
    assert float(c2.iloc[-1]) == 1.0


def test_fire_at_initial_time_steady_state_follows_post_jump_trajectory() -> None:
    """The t0 jump is applied again, so the search ends where the jumped run does.

    x -> y conserves x + y. The initial event adds 1 to x, so the post-jump
    steady state is y = x0 + y0 + 1 = 2 (y = 1 if the jump were skipped).
    """
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_variable("y", 0.0)
        .add_parameter("k", 1.0)
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1, "y": 1})
        .add_event(
            "init",
            never_crosses,
            trigger_args=["time"],
            assignments={"x": Derived(fn=plus_one, args=["x"])},
            direction="rising",
            condition=Derived(fn=time_ge_zero, args=["time"]),
            fire_at_initial_time=True,
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR)
    sim.simulate(t_end=5)
    sim.simulate_to_steady_state(tolerance=1e-8)
    final = sim.get_result().unwrap_or_err().get_variables().iloc[-1]
    assert abs(float(final["y"]) - 2.0) / 2.0 < 1e-5
    assert abs(float(final["x"])) < 1e-5


def test_chaining_fires_newly_true_trigger_at_same_instant() -> None:
    model = _at_t5(_ramp_model(), "lift", set_one, target="y").add_event(
        "chained",
        trigger_a_crosses_half,
        trigger_args=["y"],
        assignments={"c": Derived(fn=set_ten, args=[])},
        direction="rising",
    )
    c = _sim_x(model)["c"]
    assert _rows_near(c, 5.0)[-1] == 10.0


def test_values_at_trigger_ignores_earlier_executions_at_same_instant() -> None:
    model = _at_t5(_ramp_model(), "lift", set_ten, target="y", priority=1.0)
    model = model.add_event(
        "copy",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"c": Derived(fn=echo_x, args=["y"])},
        direction="rising",
    )
    assert _c_at(model, 6.0) == 0.0
    model.remove_event("copy")
    model.add_event(
        "copy",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"c": Derived(fn=echo_x, args=["y"])},
        direction="rising",
        values_at="execution",
    )
    assert _c_at(model, 6.0) == 10.0


def test_values_at_execution_with_delay() -> None:
    model = _ramp_model().add_event(
        "bump",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=add_ten, args=["x"])},
        delay=2.0,
        values_at="execution",
    )
    x = _sim_x(model)["x"]
    # Fire-time x=7 -> 17.
    assert _rows_near(x, 7.0)[-1] == pytest.approx(17.0, rel=1e-6)


def test_derived_delay_evaluated_at_trigger_time() -> None:
    model = (
        _ramp_model()
        .add_parameter("d", 2.0)
        .add_event(
            "reset",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
            delay=Derived(fn=echo_x, args=["d"]),
        )
    )
    x = _sim_x(model)["x"]
    assert _rows_near(x, 7.0)[-1] == 0.0
    assert float(x.iloc[-1]) == pytest.approx(3.0, rel=1e-6)
    assert "d" not in model.get_unused_parameters()


def test_negative_derived_delay_raises_at_trigger_time() -> None:
    model = (
        _ramp_model()
        .add_parameter("d", -1.0)
        .add_event(
            "reset",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=set_zero, args=[])},
            delay=Derived(fn=echo_x, args=["d"]),
        )
    )
    with pytest.raises(ValueError, match="finite and non-negative"):
        Simulator(model, integrator=INTEGRATOR).simulate(t_end=10)


def test_derived_delay_blocks_steady_state() -> None:
    model = _ramp_model().add_event(
        "reset",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=set_zero, args=[])},
        delay=Derived(fn=set_zero, args=[]),
    )
    with pytest.raises(NotImplementedError, match="delayed"):
        Simulator(model, integrator=INTEGRATOR).simulate_to_steady_state()


def set_minus_one() -> float:
    return -1.0


def x_minus_5(x: float) -> float:
    return x - 5.0


def trigger_at_t6(t: float) -> float:
    return t - 6.0


def trigger_at_t7_5(t: float) -> float:
    return t - 7.5


def _x_dip_model(*, persistent_trigger: bool) -> Model:
    """x crosses 5 at t=5, dips below 5 on t in (7, 8), crosses again at t=8."""

    return (
        _ramp_model()
        .add_event(
            "watch",
            x_minus_5,
            trigger_args=["x"],
            assignments={"c": Derived(fn=plus_one, args=["c"])},
            direction="rising",
            delay=3.5,
            persistent_trigger=persistent_trigger,
        )
        .add_event(
            "down",
            trigger_at_t6,
            trigger_args=["time"],
            assignments={"k": Derived(fn=set_minus_one, args=[])},
            direction="rising",
        )
        .add_event(
            "up",
            trigger_at_t7_5,
            trigger_args=["time"],
            assignments={"k": Derived(fn=set_one, args=[])},
            direction="rising",
        )
    )


def test_persistent_trigger_false_cancels_pending_execution() -> None:
    # Triggered at t=5 (fires at 8.5). The trigger is false on (7, 8) and
    # true again at 8.5, so only the dip in between can cancel it.
    assert _c_at(_x_dip_model(persistent_trigger=True), 9.0) == 1.0
    assert _c_at(_x_dip_model(persistent_trigger=False), 9.0) == 0.0


def x_above_4_after_t5(t: float, x: float) -> bool:
    return t >= 5.0 and x > 4.0


def test_persistent_trigger_false_cancels_same_instant_execution() -> None:
    def build(*, persistent_trigger: bool) -> Model:
        model = _at_t5(_ramp_model(), "drop", set_zero, target="x", priority=2.0)
        return model.add_event(
            "guarded",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"c": Derived(fn=set_one, args=[])},
            direction="rising",
            condition=Derived(fn=x_above_4_after_t5, args=["time", "x"]),
            priority=1.0,
            persistent_trigger=persistent_trigger,
        )

    assert _c_at(build(persistent_trigger=True), 6.0) == 1.0
    assert _c_at(build(persistent_trigger=False), 6.0) == 0.0


def test_add_events_passes_new_fields() -> None:
    cond = Derived(fn=time_ge_zero, args=["time"])
    event = Event(
        trigger_fn=trigger_at_t5,
        trigger_args=["time"],
        assignments={"x": Derived(fn=set_zero, args=[])},
        condition=cond,
        priority=3.0,
        fire_at_initial_time=True,
        values_at="execution",
        persistent_trigger=False,
    )
    got = _ramp_model().add_events({"e": event}).get_raw_events(as_copy=False)["e"]
    assert got.condition is cond
    assert got.priority == 3.0
    assert got.fire_at_initial_time
    assert got.values_at == "execution"
    assert not got.persistent_trigger


def test_invalid_values_at_raises() -> None:
    with pytest.raises(ValueError, match="values_at"):
        Event(
            trigger_fn=trigger_at_t5,
            trigger_args=["time"],
            assignments={},
            values_at="later",  # type: ignore[arg-type]
        )


def _y_above_half(y: float) -> float:
    return y - 0.5


def test_delayed_execution_triggers_chained_event() -> None:
    """An event a delayed assignment sets off fires at the same instant."""
    model = (
        _ramp_model()
        .add_event(
            "raise_y",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"y": Derived(fn=set_one, args=[])},
            delay=2.0,
        )
        .add_event(
            "follow",
            _y_above_half,
            trigger_args=["y"],
            assignments={"c": Derived(fn=set_one, args=[])},
            direction="rising",
        )
    )
    c = _sim_x(model)["c"]
    assert float(c[c.index < 7 - 1e-6].iloc[-1]) == 0.0
    assert _rows_near(c, 7.0)[-1] == 1.0
    assert float(c.iloc[-1]) == 1.0


# ---------------------------------------------------------------------------
# Tests: rules of integrators/_events.py
# ---------------------------------------------------------------------------


def rise(k: float) -> float:
    return k


def x_minus_threshold(x: float, th: float) -> float:
    return x - th


def _threshold_model(**kwargs: Any) -> Model:
    """x' = k; c counts how often x rises through th."""
    return (
        Model()
        .add_variables({"x": 0.0, "c": 0.0})
        .add_parameters({"k": 1.0, "th": 5.0})
        .add_reaction("v", rise, args=["k"], stoichiometry={"x": 1})
        .add_event(
            "count",
            x_minus_threshold,
            trigger_args=["x", "th"],
            assignments={"c": Derived(fn=plus_one, args=["c"])},
            direction="rising",
            **kwargs,
        )
    )


def _last(sim: Simulator, name: str) -> float:
    return float(sim.get_result().unwrap_or_err().get_variables()[name].iloc[-1])


def test_simulation_leaves_the_models_parameters_alone() -> None:
    """Values events assign to parameters live in the simulation, not in the model."""
    model = _threshold_model().add_event(
        "stop",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"k": Derived(fn=set_zero, args=[])},
    )
    sim = Simulator(model, integrator=INTEGRATOR).simulate(8)
    assert model.get_parameter_values()["k"] == 1.0
    assert _last(sim, "x") == pytest.approx(5.0, rel=1e-6)
    # they carry on in the next call
    sim.simulate(10)
    assert _last(sim, "x") == pytest.approx(5.0, rel=1e-6)
    # until the user sets the parameter, even to the model's own value
    sim.update_parameter("k", 1.0).simulate(12)
    assert _last(sim, "x") == pytest.approx(7.0, rel=1e-6)


def test_fluxes_use_the_parameters_in_force() -> None:
    """Rates before a parameter's event use its old value."""
    model = _threshold_model().add_event(
        "stop",
        trigger_at_t5,
        trigger_args=["time"],
        assignments={"k": Derived(fn=set_zero, args=[])},
    )
    res = Simulator(model, integrator=INTEGRATOR).simulate(10).get_result()
    v = res.unwrap_or_err().get_fluxes()["v"]
    assert (v[v.index < 5] == 1.0).all()
    assert (v[v.index > 5] == 0.0).all()


def test_initial_assignments_keep_the_start_values() -> None:
    """An event changes the parameter it names, not what was initialised from it."""
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_parameters({"a": 1.0, "k": InitialAssignment(fn=rise, args=["a"])})
        .add_reaction("v", rise, args=["k"], stoichiometry={"x": 1})
        .add_event(
            "set_a",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"a": Derived(fn=set_zero, args=[])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR).simulate(10)
    assert _last(sim, "x") == pytest.approx(10.0, rel=1e-6)
    assert model.get_parameter_values()["a"] == 1.0


@pytest.mark.parametrize("change", ["parameter", "variable"])
def test_a_change_between_calls_fires(change: str) -> None:
    """A condition the user turns true fires at the start of the next call."""
    sim = Simulator(_threshold_model(), integrator=INTEGRATOR).simulate(2)
    assert _last(sim, "c") == 0.0
    if change == "parameter":
        sim.update_parameter("th", 1.0)
    else:
        sim.update_variable("x", 9.0)
    sim.simulate(4)
    assert _last(sim, "c") == 1.0


def test_a_true_condition_at_the_start_does_not_fire() -> None:
    model = _threshold_model().update_parameter("th", -1.0)
    assert _last(Simulator(model, integrator=INTEGRATOR).simulate(4), "c") == 0.0


def test_clear_results_starts_a_fresh_run() -> None:
    sim = Simulator(_threshold_model(once=True), integrator=INTEGRATOR).simulate(8)
    assert _last(sim, "c") == 1.0
    sim.clear_results()
    assert _last(sim.simulate(8), "c") == 1.0


def test_an_event_at_the_end_of_a_call_fires_once() -> None:
    model = _threshold_model()
    sim = Simulator(model, integrator=INTEGRATOR).simulate(5).simulate(10)
    assert _last(sim, "c") == 1.0


def velocity(v: float) -> float:
    return v


def bounce_back(v: float) -> float:
    return -v


def test_bounce_with_both_directions() -> None:
    """A bouncing ball keeps above the floor: a bounce isn't reported twice."""
    model = (
        Model()
        .add_variables({"h": 1.0, "v": 0.0})
        .add_parameter("g", -2.0)
        .add_reaction("dh", velocity, args=["v"], stoichiometry={"h": 1})
        .add_reaction("dv", velocity, args=["g"], stoichiometry={"v": 1})
        .add_event(
            "bounce",
            velocity,
            trigger_args=["h"],
            assignments={"v": Derived(fn=bounce_back, args=["v"])},
        )
    )
    res = Simulator(model, integrator=INTEGRATOR).simulate(10).get_result()
    h = res.unwrap_or_err().get_variables()["h"]
    t = h.index.to_numpy()
    # falls for 1, then parabolas of length 2
    phase = (t + 1) % 2 - 1
    assert h.min() > -1e-6
    np.testing.assert_allclose(h, 1 - phase**2, atol=1e-6)


def on_from_t5(t: float) -> float:
    return 1.0 if t >= 5.0 else 0.0


def after_t5(t: float) -> bool:
    return t > 5.0


def late_or_high(t: float, x: float) -> bool:
    return t > 7.0 or x > 5.0


@pytest.mark.parametrize(
    ("trigger", "args"),
    [(on_from_t5, ["time"]), (after_t5, ["time"]), (late_or_high, ["time", "x"])],
)
def test_step_and_boolean_triggers(trigger: Any, args: list[str]) -> None:
    """A step's 0 and a False are "not triggered": the event fires where they change."""
    model = _ramp_model().add_event(
        "count",
        trigger,
        trigger_args=args,
        assignments={"y": Derived(fn=echo_x, args=["x"])},
        direction="rising",
    )
    # x = t, so y is the time of the event
    assert float(_sim_x(model, t_end=9)["y"].iloc[-1]) == pytest.approx(5.0, rel=1e-6)


def test_periodic_events_are_not_a_steady_state() -> None:
    model = _threshold_model()
    model.remove_event("count")
    model.add_event(
        "reset",
        x_minus_threshold,
        trigger_args=["x", "th"],
        assignments={"x": Derived(fn=set_zero, args=[])},
        direction="rising",
    )
    # x is a saw tooth of period 5: the same after every 100 time units
    sim = Simulator(model, integrator=partial(_few_windows, INTEGRATOR))
    assert isinstance(sim.simulate_to_steady_state().get_result().value, NoSteadyState)


def _few_windows(integrator: Any, *args: Any) -> Any:
    """`integrator` giving up its steady-state search after 3 windows."""
    out = integrator(*args)
    out.integrate_to_steady_state = partial(out.integrate_to_steady_state, max_steps=3)
    return out


_few_windows.supports_events = True  # type: ignore[attr-defined]


def test_fit_with_a_data_time_on_an_event() -> None:
    """The state after the event counts, and each parameter candidate starts afresh."""
    model = (
        Model()
        .add_variable("x", 1.0)
        .add_parameters({"k": 0.5, "dose": 2.0})
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "dose_x",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={"x": Derived(fn=plus, args=["x", "dose"])},
            once=True,
        )
    )
    t = np.array([1.0, 3.0, 5.0, 6.0, 8.0])
    x = np.where(t < 5, np.exp(-0.5 * t), np.exp(-0.5 * t) + 2 * np.exp(-0.5 * (t - 5)))
    data = pd.DataFrame({"x": x}, index=t)
    integrator = partial(INTEGRATOR, rtol=1e-9, atol=1e-10)
    res = fit.time_course(
        model,
        p0={"k": 0.6, "dose": 1.5},
        data=data,
        minimizer=fit.LocalScipyMinimizer(),
        runner=KineticRunner(integrator=integrator),
    ).unwrap_or_err()
    assert res.best_pars["k"] == pytest.approx(0.5, rel=1e-3)
    assert res.best_pars["dose"] == pytest.approx(2.0, rel=1e-3)


def plus(x: float, dose: float) -> float:
    return x + dose


def test_event_on_an_output_time_shares_it() -> None:
    """The located time is off the output time by rounding: both rows have the output time."""
    model = _threshold_model()  # x = t
    for th in (0.3, 0.7, 1.1, 2.3):
        model.update_parameter("th", th)
        res = (
            Simulator(model, integrator=INTEGRATOR)
            .simulate_time_course([0.1, th, 3.0])
            .get_result()
            .unwrap_or_err()
        )
        assert list(res.get_variables().index) == [0.0, 0.1, th, th, 3.0]


###############################################################################
# Sampled results of analyses and fits
###############################################################################


def _moving_event_model() -> Model:
    """x = k t; at x = th the rate's gain a goes from 1 to 3."""
    return (
        Model()
        .add_variable("x", 0.0)
        .add_parameters({"k": 1.0, "a": 1.0, "th": 2.0})
        .add_reaction("v", decay, args=["k", "a"], stoichiometry={"x": 1})
        .add_event(
            "gain",
            trigger_fn=above,
            trigger_args=["x", "th"],
            assignments={"a": Derived(fn=three, args=[])},
        )
    )


def three() -> float:
    return 3.0


def above(x: float, th: float) -> float:
    return x - th


def test_finite_differences_with_an_event_on_an_output_time() -> None:
    """The perturbed runs have the event elsewhere, and rates use its parameters."""
    integrator = partial(INTEGRATOR, rtol=1e-10, atol=1e-10)
    sens = forward_sensitivities.time_course(
        _moving_event_model(),
        [1.0, 2.0, 3.0],
        ["k"],
        integrator=integrator,
        method="finite_difference",
    ).unwrap_or_err()
    assert list(sens.simulated.index) == [1.0, 2.0, 3.0]
    assert sens.simulated["v"].to_list() == pytest.approx([1.0, 3.0, 3.0])
    # x = 2 + 3 k (t - 2 / k) after the event
    assert sens.derivatives["k"].loc[3.0, "x"] == pytest.approx(9.0, rel=1e-5)


def test_steady_state_sensitivities_use_the_events_parameters() -> None:
    """dx/dt = a - k x, and a goes from 1 to 3 at x = 0.5."""
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_parameters({"a": 1.0, "k": 1.0, "th": 0.5})
        .add_reaction("v", inflow_minus, args=["a", "k", "x"], stoichiometry={"x": 1})
        .add_event(
            "gain",
            trigger_fn=above,
            trigger_args=["x", "th"],
            assignments={"a": Derived(fn=three, args=[])},
        )
    )
    sens = forward_sensitivities.steady_state(
        model, ["k"], integrator=INTEGRATOR, method="finite_difference"
    ).unwrap_or_err()
    assert sens.simulated["x"].iloc[0] == pytest.approx(3.0, rel=1e-6)
    assert sens.simulated["v"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert sens.derivatives["k"]["x"].iloc[0] == pytest.approx(-3.0, rel=1e-4)


def inflow_minus(a: float, k: float, x: float) -> float:
    return a - k * x


def test_an_assigned_initial_assignment_survives_the_results() -> None:
    """Rates use the values of the run, and the model keeps its initial assignments."""
    model = (
        Model()
        .add_variable("x", 0.0)
        .add_parameters(
            {
                "k": 0.1,
                "k2": InitialAssignment(fn=double, args=["k"]),
                "k3": InitialAssignment(fn=double, args=["k"]),
            }
        )
        .add_reaction("v", rise, args=["k2"], stoichiometry={"x": 1})
        .add_reaction("w", rise, args=["k3"], stoichiometry={"x": 1})
        .add_event(
            "set_both",
            trigger_at_t5,
            trigger_args=["time"],
            assignments={
                "k2": Derived(fn=three, args=[]),
                "k": Derived(fn=three, args=[]),
            },
        )
    )
    for _ in range(2):
        res = Simulator(model, integrator=INTEGRATOR).simulate(10).get_result()
        fluxes = res.unwrap_or_err().get_fluxes()
        assert fluxes["v"].iloc[0] == pytest.approx(0.2)
        assert fluxes["v"].iloc[-1] == pytest.approx(3.0)
        assert fluxes["w"].to_numpy() == pytest.approx(0.2)
        raw = model.get_raw_parameters()
        assert isinstance(raw["k2"].value, InitialAssignment)
        assert isinstance(raw["k3"].value, InitialAssignment)
        assert raw["k"].value == 0.1


def double(x: float) -> float:
    return 2.0 * x


def test_events_carry_on_after_a_steady_state() -> None:
    """The next call starts where the search ended, with the events' state from there."""
    model = (
        Model()
        .add_variables({"x": 2.0, "y": 0.0})
        .add_parameters({"k": 1.0, "th": 0.5})
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "low",
            trigger_fn=above,
            trigger_args=["x", "th"],
            direction="falling",
            assignments={"y": Derived(fn=three, args=[])},
        )
    )
    sim = Simulator(model, integrator=INTEGRATOR).simulate_to_steady_state()
    assert _last(sim, "y") == 3.0
    sim.simulate(sim.variables[-1].index[-1] + 50.0)
    y = pd.concat(sim.variables)["y"]
    assert (y == 3.0).all()


def test_an_updated_variable_keeps_the_clock() -> None:
    """Triggers that read time see no jump, so the update fires nothing."""
    model = _threshold_model().add_event(
        "late",
        trigger_at_t5,
        trigger_args=["time"],
        direction="falling",
        assignments={"x": Derived(fn=three, args=[])},
    )
    sim = Simulator(model, integrator=INTEGRATOR).simulate(10).update_variable("x", 0.0)
    sim.simulate(11)
    assert _last(sim, "x") == pytest.approx(1.0, rel=1e-6)
    assert pd.concat(sim.variables).index.is_monotonic_increasing


def test_fit_rows_of_a_protocol_with_an_event() -> None:
    """One row per data time, also for step ends that are off by rounding."""
    protocol = make_protocol([(0.1, {"th": 0.2}), (0.2, {"th": 0.2})])
    times = np.array([0.1, 0.2, 0.1 + 0.2])
    res = (
        KineticRunner(integrator=INTEGRATOR)
        .protocol_time_course(_threshold_model(), protocol=protocol, time_points=times)
        .unwrap_or_err()
    )
    assert len(_align_time(res.get_combined(), times)) == 3


def test_an_output_time_a_hair_after_the_event_has_both_rows() -> None:
    at = 0.4 - 0.1  # one ulp above 0.3
    model = _threshold_model().update_parameter("th", 0.3)
    res = Simulator(model, integrator=INTEGRATOR).simulate_time_course([0.1, at, 1.0])
    c = pd.concat(res.variables)["c"]
    assert list(c.index) == [0.0, 0.1, at, at, 1.0]
    assert list(c) == [0.0, 0.0, 0.0, 1.0, 1.0]


def test_an_initial_firing_does_not_use_up_the_next_crossing() -> None:
    """The condition holds at the start on the other side of the trigger's direction."""
    model = (
        Model()
        .add_variables({"x": 1.0, "c": 0.0})
        .add_parameters({"k": 1.0, "th": 0.5})
        .add_reaction("v", decay, args=["x", "k"], stoichiometry={"x": -1})
        .add_event(
            "leaves",
            trigger_fn=above,
            trigger_args=["x", "th"],
            assignments={"c": Derived(fn=plus_one, args=["c"])},
            direction="falling",
            condition=Derived(fn=is_above, args=["x", "th"]),
            fire_at_initial_time=True,
        )
    )
    assert _last(Simulator(model, integrator=INTEGRATOR).simulate(3), "c") == 2.0


def is_above(x: float, th: float) -> bool:
    return x > th
