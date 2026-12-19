# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Exports that can't express events: mxlweb raises, RHS / LaTeX exports warn."""

from __future__ import annotations

import pytest

from mxlpy import Derived, KineticModelBuilder
from mxlpy.meta import (
    generate_latex_diff,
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


def test_latex_warns_events_omitted(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        generate_model_code_latex(_model())
        generate_latex_diff(_model(with_event=False), _model())
    assert caplog.text.count("omitted") == 2
    assert "reset" in caplog.text


def test_raw_mxlpy_codegen_warns_events_omitted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        generate_mxlpy_code(_model())
    assert "reset" in caplog.text
    assert "omitted" in caplog.text
