# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""SBML export of events: write -> read round trips, raises and warnings."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal, cast

import libsbml
import numpy as np
import pandas as pd
import pytest

from mxlpy import Derived, Model, Scipy, Simulator
from mxlpy.sbml import read, write
from mxlpy.sbml._export import _sbml_id

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mxlpy.types import Event

# Grid avoiding the (integer / half-integer) event instants, so values right
# before and after a jump aren't compared against each other.
TIME = np.concatenate([[0.0], np.linspace(0.013, 3.9, 61)])

# ---------------------------------------------------------------------------
# Model functions
# ---------------------------------------------------------------------------


def _const(k: float) -> float:
    return k


def _mass_action(k: float, x: float) -> float:
    return k * x


def _x_minus_one(x: float) -> float:
    return x - 1.0


def _x_minus_half(x: float) -> float:
    return x - 0.5


def _t_minus_one(t: float) -> float:
    return t - 1.0


def _t_minus_two(t: float) -> float:
    return t - 2.0


def _t_minus_1_2(t: float) -> float:
    return t - 1.2


def _x_ge_one_and_late(x: float, t: float) -> bool:
    return x >= 1.0 and (t > 0.5 or x > 100.0)


def _x_gt_one(x: float) -> bool:
    return x > 1.0


def _zero() -> float:
    return 0.0


def _one() -> float:
    return 1.0


def _five() -> float:
    return 5.0


def _seven() -> float:
    return 7.0


def _ten() -> float:
    return 10.0


def _plus_one(x: float) -> float:
    return x + 1.0


def _identity(x: float) -> float:
    return x


def _tenth_of(k: float) -> float:
    return 0.1 * k


def _modulo(x: float) -> float:
    return x % 2.0


def _two_statements(x: float) -> float:
    y = 2.0 * x
    return y  # noqa: RET504


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _growth(x0: float = 0.0, name: str = "x") -> Model:
    """dx/dt = k, plus an inert variable y as a second event target."""
    return (
        Model()
        .add_parameter("k", 1.0)
        .add_variable(name, x0)
        .add_variable("y", 0.0)
        .add_reaction("v", _const, args=["k"], stoichiometry={name: 1})
    )


def _rising() -> Model:
    return _growth().add_event(
        "reset",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_zero, args=[])},
        direction="rising",
    )


def _falling() -> Model:
    return (
        Model()
        .add_parameter("k", 1.0)
        .add_variable("x", 1.0)
        .add_reaction("v", _mass_action, args=["k", "x"], stoichiometry={"x": -1})
        .add_event(
            "refill",
            _x_minus_half,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_one, args=[])},
            direction="falling",
        )
    )


def _and_or_condition() -> Model:
    return _growth().add_event(
        "reset",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_zero, args=[])},
        direction="rising",
        condition=Derived(fn=_x_ge_one_and_late, args=["x", "time"]),
    )


def _time_trigger() -> Model:
    return _growth().add_event(
        "dose",
        _t_minus_two,
        trigger_args=["time"],
        assignments={"x": Derived(fn=_five, args=[])},
        direction="rising",
    )


def _delays() -> Model:
    return (
        _growth()
        .add_event(
            "constant_delay",
            _t_minus_one,
            trigger_args=["time"],
            assignments={"x": Derived(fn=_zero, args=[])},
            direction="rising",
            delay=0.5,
        )
        .add_event(
            "derived_delay",
            _t_minus_two,
            trigger_args=["time"],
            assignments={"y": Derived(fn=_five, args=[])},
            direction="rising",
            delay=Derived(fn=_tenth_of, args=["k"]),
        )
    )


def _priority() -> Model:
    return _growth().add_event(
        "dose",
        _t_minus_one,
        trigger_args=["time"],
        assignments={"x": Derived(fn=_five, args=[])},
        direction="rising",
        priority=3.0,
    )


def _two_at_one_instant(values_at: Literal["trigger", "execution"]) -> Model:
    # `first` runs before `second` (higher priority); `second` copies x, which
    # `first` just changed iff its values are computed at execution time.
    return (
        _growth()
        .add_event(
            "first",
            _t_minus_one,
            trigger_args=["time"],
            assignments={"x": Derived(fn=_ten, args=[])},
            direction="rising",
            priority=2.0,
        )
        .add_event(
            "second",
            _t_minus_one,
            trigger_args=["time"],
            assignments={"y": Derived(fn=_plus_one, args=["x"])},
            direction="rising",
            priority=1.0,
            values_at=values_at,
        )
    )


def _not_persistent() -> Model:
    # `pending` triggers at t=1 and would execute at t=1.5, but `drop` resets x
    # at t=1.2, so its condition x > 1 is false by then and it's cancelled.
    return (
        _growth()
        .add_event(
            "pending",
            _x_minus_one,
            trigger_args=["x"],
            assignments={"y": Derived(fn=_five, args=[])},
            direction="rising",
            condition=Derived(fn=_x_gt_one, args=["x"]),
            delay=0.5,
            persistent_trigger=False,
        )
        .add_event(
            "drop",
            _t_minus_1_2,
            trigger_args=["time"],
            assignments={"x": Derived(fn=_zero, args=[])},
            direction="rising",
        )
    )


def _initial_time() -> Model:
    return _growth(x0=2.0).add_event(
        "at_start",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"y": Derived(fn=_seven, args=[])},
        direction="rising",
        fire_at_initial_time=True,
    )


def _parameter_target() -> Model:
    return _growth().add_event(
        "stop",
        _t_minus_one,
        trigger_args=["time"],
        assignments={"k": Derived(fn=_zero, args=[])},
        direction="rising",
    )


def _digit_leading_name() -> Model:
    return _growth(name="1x").add_event(
        "reset",
        _x_minus_one,
        trigger_args=["1x"],
        assignments={"1x": Derived(fn=_identity, args=["y"])},
        direction="rising",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_checked(model: Model, path: Path) -> libsbml.Model:
    write(model, path)
    doc = libsbml.readSBMLFromFile(str(path))
    doc.checkConsistency()
    errors = [
        doc.getError(i).getMessage()
        for i in range(doc.getNumErrors())
        if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
    ]
    assert errors == []
    return doc.getModel()


def _variables(model: Model, names: list[str]) -> pd.DataFrame:
    res = Simulator(model, integrator=Scipy).simulate_time_course(TIME)
    df = res.get_result().unwrap_or_err().get_variables()
    df = cast(pd.DataFrame, df[~df.index.duplicated(keep="last")])
    return df.reindex(TIME).loc[:, names]


def _is_derived(value: object) -> bool:
    return isinstance(value, Derived)


def _assert_fields_match(original: Event, reread: Event) -> None:
    assert list(reread.assignments) == [_sbml_id(t) for t in original.assignments]
    assert reread.once == original.once
    assert reread.fire_at_initial_time == original.fire_at_initial_time
    assert reread.values_at == original.values_at
    assert reread.persistent_trigger == original.persistent_trigger
    assert reread.condition is not None
    assert reread.direction == "rising"
    assert _is_derived(reread.delay) == _is_derived(original.delay)
    if not _is_derived(original.delay):
        assert reread.delay == pytest.approx(original.delay)
    assert _is_derived(reread.priority) == _is_derived(original.priority)
    if original.priority is None or not _is_derived(original.priority):
        assert reread.priority == original.priority


CASES: dict[str, Callable[[], Model]] = {
    "rising": _rising,
    "falling": _falling,
    "and_or_condition": _and_or_condition,
    "time_trigger": _time_trigger,
    "delays": _delays,
    "priority": _priority,
    "values_at_trigger": lambda: _two_at_one_instant("trigger"),
    "values_at_execution": lambda: _two_at_one_instant("execution"),
    "not_persistent": _not_persistent,
    "fire_at_initial_time": _initial_time,
    "parameter_target": _parameter_target,
    "digit_leading_name": _digit_leading_name,
}


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
def test_event_round_trip(case: str, tmp_path: Path) -> None:
    original = CASES[case]()
    path = tmp_path / f"{case}.xml"
    sbml_model = _write_checked(original, path)
    assert sbml_model.getNumEvents() == len(original.get_event_names())

    reread = read(path, via_temp_file=False)
    assert reread.get_event_names() == [_sbml_id(n) for n in original.get_event_names()]
    reread_events = reread.get_raw_events()
    for name, event in original.get_raw_events().items():
        _assert_fields_match(event, reread_events[_sbml_id(name)])

    # Elementwise relative error |got - want| / |want| <= 1e-6 at every grid
    # point (absolute floor 1e-9 for values at zero).
    names = original.get_variable_names()
    want = _variables(original, names)
    got = _variables(reread, [_sbml_id(n) for n in names])
    assert not want.isna().to_numpy().any()
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=1e-6, atol=1e-9)


def test_event_values_at_changes_result() -> None:
    # Guards the values_at round trip above against comparing two equal runs.
    y_trigger = _variables(_two_at_one_instant("trigger"), ["y"])["y"].iloc[-1]
    y_execution = _variables(_two_at_one_instant("execution"), ["y"])["y"].iloc[-1]
    assert y_trigger == pytest.approx(2.0)
    assert y_execution == pytest.approx(11.0)


def test_event_not_persistent_is_cancelled() -> None:
    y = _variables(_not_persistent(), ["y"])["y"]
    assert y.loc[TIME < 2.0].max() == 0.0


def test_event_time_trigger_is_csymbol(tmp_path: Path) -> None:
    sbml_model = _write_checked(_time_trigger(), tmp_path / "time.xml")
    trigger = sbml_model.getEvent(0).getTrigger().getMath()
    assert trigger.getChild(0).getChild(0).getType() == libsbml.AST_NAME_TIME


def test_event_flags_written_explicitly(tmp_path: Path) -> None:
    sbml_model = _write_checked(_rising(), tmp_path / "flags.xml")
    event = sbml_model.getEvent(0)
    assert event.isSetUseValuesFromTriggerTime()
    assert event.getTrigger().isSetInitialValue()
    assert event.getTrigger().isSetPersistent()


def test_event_parameter_target_not_constant(tmp_path: Path) -> None:
    sbml_model = _write_checked(_parameter_target(), tmp_path / "param.xml")
    assert not sbml_model.getParameter("k").getConstant()


# ---------------------------------------------------------------------------
# Raises
# ---------------------------------------------------------------------------


def test_event_both_raises(tmp_path: Path) -> None:
    model = _growth().add_event(
        "e",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_zero, args=[])},
        direction="both",
    )
    with pytest.raises(NotImplementedError, match=r"'e'.*direction='both'"):
        write(model, tmp_path / "both.xml")


def test_event_once_raises(tmp_path: Path) -> None:
    model = _growth().add_event(
        "e",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_zero, args=[])},
        direction="rising",
        once=True,
    )
    with pytest.raises(NotImplementedError, match=r"'e'.*once=True"):
        write(model, tmp_path / "once.xml")


def test_event_unconvertible_condition_raises(tmp_path: Path) -> None:
    model = _growth().add_event(
        "e",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_zero, args=[])},
        direction="rising",
        condition=Derived(fn=_modulo, args=["x"]),
    )
    with pytest.raises(NotImplementedError, match=r"condition of event 'e'"):
        write(model, tmp_path / "unconvertible.xml")


def _helper(x: float) -> float:
    return x - 1.0


def _calls_helper(x: float) -> float:
    return _helper(x)


def test_event_helper_call_raises(tmp_path: Path) -> None:
    model = _growth().add_event(
        "e",
        _calls_helper,
        trigger_args=["x"],
        assignments={"x": Derived(fn=_zero, args=[])},
        direction="rising",
    )
    with pytest.raises(NotImplementedError, match=r"trigger_fn of event 'e'.*no SBML"):
        write(model, tmp_path / "helper.xml")


def test_event_multi_statement_assignment_raises(tmp_path: Path) -> None:
    model = _growth().add_event(
        "e",
        _x_minus_one,
        trigger_args=["x"],
        assignments={"y": Derived(fn=_two_statements, args=["x"])},
        direction="rising",
    )
    with pytest.raises(
        NotImplementedError, match=r"assignment to 'y' of event 'e'.*multi-statement"
    ):
        write(model, tmp_path / "multi.xml")


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def _two_on_x(p1: float | Derived | None, p2: float | Derived | None) -> Model:
    return (
        _growth()
        .add_event(
            "a",
            _t_minus_one,
            trigger_args=["time"],
            assignments={"x": Derived(fn=_zero, args=[])},
            direction="rising",
            priority=p1,
        )
        .add_event(
            "b",
            _t_minus_two,
            trigger_args=["time"],
            assignments={"x": Derived(fn=_five, args=[])},
            direction="rising",
            priority=p2,
        )
    )


@pytest.mark.parametrize(
    ("p1", "p2"),
    [
        (None, None),
        (1.0, None),
        (1.0, 1.0),
        (1.0, Derived(fn=_const, args=["k"])),
    ],
)
def test_event_shared_target_unordered_warns(
    p1: float | Derived | None, p2: float | Derived | None, tmp_path: Path
) -> None:
    with pytest.warns(UserWarning, match=r"\['x'\].*distinct constant"):
        write(_two_on_x(p1, p2), tmp_path / "unordered.xml")


def test_event_shared_target_distinct_priorities_no_warning(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write(_two_on_x(1.0, 2.0), tmp_path / "ordered.xml")
