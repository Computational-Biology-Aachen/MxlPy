# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import sympy

from mxlpy import Derived, KineticModelBuilder, OdeModelBuilder
from mxlpy.meta._via_sym_repr import (
    SymbolicEvent,
    SymbolicFn,
    SymbolicRepr,
    model_to_symbolic_repr,
)
from mxlpy.surrogates.abstract_ode import AbstractOdeSurrogate

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd


def test_err_eval() -> None:
    # FIXME: implement this
    assert True


def test_model_to_symbolic_repr() -> None:
    # FIXME: implement this
    assert True


@dataclass(kw_only=True)
class _MockOdeSurrogate(AbstractOdeSurrogate):
    def predict(
        self,
        args: dict[str, float | pd.Series | pd.DataFrame],  # noqa: ARG002, for API compatibility
    ) -> dict[str, float]:
        return dict.fromkeys(self.outputs, 0.0)


def _neg(x: float) -> float:
    # A named, module-level function (not a lambda): `fn_to_sympy_expr`
    # recovers a rate function's source via `inspect`, which needs the
    # function's own statement to be independently parseable — a lambda
    # split across a chained multi-line `.add_diff_eq(...)` call doesn't
    # satisfy that, a plain `def` always does.
    return -x


def _make_ode_model_with_surrogate() -> OdeModelBuilder:
    return (
        OdeModelBuilder()
        .add_diff_eq("x", fn=_neg, args=["x"], initial_value=1.0)
        .add_surrogate(
            "corr",
            _MockOdeSurrogate(
                args=[], outputs=["corr_out"], targets={"corr_out": ["x"]}
            ),
        )
    )


def test_ode_builder_with_surrogate_raises_by_default() -> None:
    """`model_to_symbolic_repr` has no supported conversion for an ode surrogate yet.

    A surrogate silently dropped here would make the returned
    `SymbolicRepr` describe different dynamics than the actual model
    computes (a missing correction term), so this must raise rather than
    silently omit it — see `_ode_builder_to_symbolic_repr`'s comment.
    """
    model = _make_ode_model_with_surrogate()
    with pytest.raises(ValueError, match="corr"):
        model_to_symbolic_repr(model, custom_fns={})


def test_ode_builder_with_surrogate_only_warns_when_requested(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _make_ode_model_with_surrogate()
    with caplog.at_level("WARNING"):
        sym = model_to_symbolic_repr(model, only_warn=True, custom_fns={})
    assert "x" in sym.variables
    assert "corr" in caplog.text


def _event(threshold: float) -> SymbolicEvent:
    x = sympy.Symbol("x")
    return SymbolicEvent(
        trigger=SymbolicFn("e_trigger", expr=x - threshold, args=["x"]),
        condition=SymbolicFn("e_condition", expr=x > threshold, args=["x"]),  # type: ignore[arg-type]
        assignments={"x": SymbolicFn("e_assign_x", expr=sympy.Float(0), args=[])},
    )


def test_symbolic_events_survive_difference_and_reduce() -> None:
    a = SymbolicRepr(events={"e": _event(1.0)})
    b = SymbolicRepr(events={"e": _event(2.0), "f": _event(1.0)})
    assert set(a.difference(b).events) == {"e", "f"}
    assert a.difference(a).events == {}
    assert a.reduce().events == a.events
    reduced = a.reduce().difference(b.reduce())
    assert set(reduced.events) == {"e", "f"}


def test_generate_mxlpy_emits_events() -> None:
    code = SymbolicRepr(events={"e": _event(1.0)}).generate_mxlpy()
    assert ".add_event(" in code
    assert "condition=Derived(fn=e_condition" in code
    assert "def e_trigger(x: float)" in code


###############################################################################
# KineticModelBuilder events -> SymbolicEvent
###############################################################################


def _decay(x: float) -> float:
    return -x


def _x_minus_one(x: float) -> float:
    return x - 1.0


def _unparsable(x: float) -> float:
    return sorted([x, 1.0])[0]  # noqa: FURB192, unparsable on purpose


def _zero() -> float:
    return 0.0


def _builder_with_event(trigger: Callable[[float], float]) -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_variable("x", 2.0)
        .add_reaction("v", _decay, args=["x"], stoichiometry={"x": 1})
        .add_event(
            "e",
            trigger,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_zero, args=[])},
            direction="falling",
            once=True,
        )
    )


def test_builder_event_converted() -> None:
    sym = model_to_symbolic_repr(_builder_with_event(_x_minus_one), custom_fns={})
    ev = sym.events["e"]
    x = sympy.Symbol("x")
    assert sympy.simplify(ev.trigger.expr - (x - 1)) == 0
    assert ev.trigger.args == ["x"]
    assert float(ev.assignments["x"].expr) == 0.0
    assert ev.direction == "falling"
    assert ev.once
    assert ev.condition is None
    assert ev.delay == 0.0
    assert ev.priority is None


def test_builder_event_custom_fns_override() -> None:
    x = sympy.Symbol("x")
    sym = model_to_symbolic_repr(
        _builder_with_event(_unparsable), custom_fns={"e_trigger": x - 2}
    )
    assert sym.events["e"].trigger.expr == x - 2


def test_builder_event_unparsable_only_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        sym = model_to_symbolic_repr(
            _builder_with_event(_unparsable), custom_fns={}, only_warn=True
        )
    assert sym.events["e"].trigger.expr is sympy.nan
    assert "e_trigger" in caplog.text


def test_builder_event_unparsable_raises() -> None:
    with pytest.raises(ValueError, match="e_trigger"):
        model_to_symbolic_repr(_builder_with_event(_unparsable), custom_fns={})


def test_builder_event_events_false_skips_unparsable() -> None:
    sym = model_to_symbolic_repr(
        _builder_with_event(_unparsable), custom_fns={}, events=False
    )
    assert sym.events == {}
    assert "v" in sym.reactions


@pytest.mark.parametrize("only_warn", [False, True])
def test_builder_event_name_collision_raises(only_warn: bool) -> None:  # noqa: FBT001
    model = _builder_with_event(_x_minus_one).add_parameter("e_assign_x", 1.0)
    with pytest.raises(ValueError, match="e_assign_x"):
        model_to_symbolic_repr(model, custom_fns={}, only_warn=only_warn)
