# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Serialisation of events (spec_version 0.6, mxl-schemas ADR 0017)."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from mxlpy import Derived, KineticModelBuilder, Simulator
from mxlpy.integrators import Native, Scipy
from mxlpy.serialize import load, model_from_dict, model_to_dict, save

SHARED = Path(__file__).resolve().parents[3] / "misc" / "mxl-schemas"
FIXTURES = SHARED / "tests" / "events.fixtures.json"

needs_schemas = pytest.mark.skipif(
    not FIXTURES.exists(), reason="mxl-schemas isn't checked out next to MxlPy"
)


def _decay(k: float, x: float) -> float:
    return k * x


def _after(time: float, t_dose: float) -> float:
    return time - t_dose


def _add_three(x: float) -> float:
    return x + 3.0


def _same(x: float) -> float:
    return x


def _is_low(x: float) -> bool:
    return x < 1.0


def _below_one(x: float) -> float:
    return x - 1.0


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameters({"k": 0.5, "t_dose": 1.5})
        .add_variables({"x": 2.0, "y": 0.0})
        .add_reaction("v", _decay, args=["k", "x"], stoichiometry={"x": -1})
        .add_event(
            "dose",
            _after,
            trigger_args=["time", "t_dose"],
            assignments={
                "x": Derived(fn=_add_three, args=["x"]),
                "y": Derived(fn=_same, args=["x"]),
            },
            direction="rising",
            once=True,
        )
        .add_event(
            "low",
            _below_one,
            trigger_args=["x"],
            assignments={"k": Derived(fn=_same, args=["t_dose"])},
            direction="falling",
            delay=Derived(fn=_same, args=["k"]),
            condition=Derived(fn=_is_low, args=["x"]),
            priority=2.0,
            fire_at_initial_time=True,
            values_at="execution",
            persistent_trigger=False,
        )
    )


def _run(
    model: KineticModelBuilder, integrator: type, times: list[float]
) -> np.ndarray:
    result = (
        Simulator(model, integrator=partial(integrator, atol=1e-12, rtol=1e-10))
        .simulate_time_course(times)
        .get_result()
        .unwrap_or_err()
    )
    # the last row at each time: an event also has one with the state before it
    variables = result.variables
    return variables[~variables.index.duplicated(keep="last")].to_numpy()


def test_round_trip(tmp_path: Path) -> None:
    model = _model()
    data = model_to_dict(model, model_id="events")
    assert data["spec_version"] == "0.6"
    dose, low = data["model"]["events"].values()
    assert [a["target"] for a in dose["assignments"]] == ["x", "y"]
    assert set(dose) == {"trigger", "assignments", "direction", "once"}
    assert "once" not in low

    save(model, tmp_path / "m.mxl.json", model_id="events")
    loaded = load(tmp_path / "m.mxl.json")
    assert isinstance(loaded, KineticModelBuilder)
    assert model_to_dict(loaded, model_id="events") == data
    times = [0.0, 1.0, 1.5, 2.0, 4.0, 8.0]
    np.testing.assert_allclose(
        _run(loaded, Native, times), _run(model, Native, times), rtol=1e-8
    )


def test_without_events_keeps_the_version() -> None:
    model = _model().remove_event("dose").remove_event("low")
    data = model_to_dict(model, model_id="events")
    assert data["spec_version"] == "0.2"
    assert "events" not in data["model"]


@needs_schemas
def test_matches_the_schema() -> None:
    schema = json.loads((SHARED / "v0" / "kinetic-model.schema.json").read_text())
    jsonschema.validate(model_to_dict(_model(), model_id="events"), schema)


@needs_schemas
@pytest.mark.parametrize("integrator", [Native, Scipy])
def test_shared_fixture_time_course(integrator: type) -> None:
    fixtures = json.loads(FIXTURES.read_text())
    rows = fixtures["rows"]
    got = _run(
        model_from_dict(fixtures["model"]), integrator, [r["time"] for r in rows]
    )
    np.testing.assert_allclose(got, [[r["x"], r["peak"]] for r in rows], rtol=1e-6)


@needs_schemas
@pytest.mark.parametrize("name", ["unknown target", "unknown name in the trigger"])
def test_shared_fixture_errors(name: str) -> None:
    bad = json.loads(FIXTURES.read_text())["errors"][name]
    with pytest.raises(Exception, match="y"):
        _run(model_from_dict(bad), Native, [0.0, 1.0])


def test_a_target_assigned_twice_is_refused() -> None:
    data = model_to_dict(_model(), model_id="events")
    assignments = data["model"]["events"]["dose"]["assignments"]
    assignments.append(assignments[0])
    with pytest.raises(Exception, match="'dose' assigns a target twice"):
        model_from_dict(data)
