# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Event support of the exports: mxlweb raises, RHS / LaTeX diff warn, LaTeX keeps them."""

from __future__ import annotations

import pytest

from mxlpy import Derived, KineticModelBuilder
from mxlpy.meta import (
    generate_latex_diff,
    generate_latex_document,
    generate_model_code_latex,
    generate_model_code_mxlweb,
    generate_model_code_py,
    generate_mxlpy_code,
)


def _decay(k: float, x: float) -> float:
    return k * x


def _x_minus_one(x: float) -> float:
    return x - 1.0


def _zero() -> float:
    return 0.0


def _model(*, with_event: bool = True) -> KineticModelBuilder:
    model = (
        KineticModelBuilder()
        .add_parameter("k", 1.0)
        .add_variable("x", 2.0)
        .add_reaction("v", _decay, args=["k", "x"], stoichiometry={"x": -1})
    )
    if with_event:
        model.add_event(
            "reset",
            _x_minus_one,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_zero, args=[])},
        )
    return model


def test_mxlweb_raises_on_events() -> None:
    with pytest.raises(NotImplementedError, match="reset"):
        generate_model_code_mxlweb(_model())


def test_rhs_export_warns_events_omitted(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        code = generate_model_code_py(_model())
    assert "reset" in caplog.text
    assert "omitted" in caplog.text
    assert code == generate_model_code_py(_model(with_event=False))


def test_rhs_export_without_events_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        generate_model_code_py(_model(with_event=False))
    assert "omitted" not in caplog.text


def test_latex_diff_warns_events_omitted(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        generate_latex_diff(_model(with_event=False), _model())
    assert caplog.text.count("omitted") == 1
    assert "reset" in caplog.text


def _x_cond(x: float) -> bool:
    return x > 1.0


def _half(k: float) -> float:
    return k / 2


def _latex_event_model() -> KineticModelBuilder:
    return (
        _model(with_event=False)
        .add_event(
            "rise",
            _x_minus_one,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_zero, args=[])},
            direction="rising",
            once=True,
            priority=2.0,
        )
        .add_event(
            "fall",
            _x_minus_one,
            trigger_args=["x"],
            assignments={"k": Derived(fn=_zero, args=[])},
            direction="falling",
            delay=Derived(fn=_half, args=["k"]),
            persistent_trigger=False,
        )
        .add_event(
            "cross",
            _x_minus_one,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_zero, args=[])},
            delay=0.5,
            fire_at_initial_time=True,
            values_at="execution",
        )
        .add_event(
            "cond",
            _x_minus_one,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_zero, args=[])},
            direction="rising",
            condition=Derived(fn=_x_cond, args=["x"]),
        )
    )


def test_latex_events_section(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        latex = generate_model_code_latex(_latex_event_model())
        document = generate_latex_document(latex)
    assert "omitted" not in caplog.text

    events = latex.as_events()
    assert events in latex.full()
    assert r"\subsection*{Events}" + "\n" + events in document
    for name in ("rise", "fall", "cross", "cond"):
        assert rf"\subsubsection*{{\texttt{{{name}}}}}" in events
    rise, fall, cross, cond = events.split(r"\subsubsection*")[1:]

    assert r"\item[Trigger] $x - 1.0 > 0$" in rise
    assert r"\mathrm{x} &:= 0.0" in rise
    assert r"\item[Priority] $2.0$" in rise
    assert "Fires only once." in rise

    assert r"\item[Trigger] $x - 1.0 < 0$" in fall
    assert r"\mathrm{k} &:= 0.0" in fall
    assert r"\item[Delay] $0.5 \cdot k$" in fall
    assert "A pending execution is cancelled" in fall

    assert r"$x - 1.0$ crosses $0$ in either direction" in cross
    assert r"\item[Delay] $0.5$" in cross
    assert "Fires at the initial time" in cross
    assert "computed at execution time" in cross
    assert "Priority" not in cross

    assert r"\item[Trigger] $x > 1.0$" in cond
    assert "Notes" not in cond
    assert "Delay" not in cond


def test_latex_without_events_has_no_events_section() -> None:
    latex = generate_model_code_latex(_model(with_event=False))
    assert latex.as_events() == ""
    assert "Events" not in generate_latex_document(latex)


def test_raw_mxlpy_codegen_keeps_events(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        code = generate_mxlpy_code(_model())
    assert "omitted" not in caplog.text
    assert ".add_event(" in code
