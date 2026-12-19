# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""RHS-only symbolic tools ignore events, so an unparsable event can't break them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mxlpy import Derived, KineticModelBuilder
from mxlpy.symbolic import jacobian_fn, to_symbolic_model

if TYPE_CHECKING:
    import pytest


def _decay(k: float, x: float) -> float:
    return k * x


def _unparsable(x: float) -> float:
    return sorted([x, 1.0])[0]  # noqa: FURB192, unparsable on purpose


def _zero() -> float:
    return 0.0


def _model() -> KineticModelBuilder:
    return (
        KineticModelBuilder()
        .add_parameter("k", 2.0)
        .add_variable("x", 2.0)
        .add_reaction("v", _decay, args=["k", "x"], stoichiometry={"x": -1})
        .add_event(
            "reset",
            _unparsable,
            trigger_args=["x"],
            assignments={"x": Derived(fn=_zero, args=[])},
        )
    )


def test_jacobian_ignores_unparsable_event() -> None:
    jac = jacobian_fn(_model())(0.0, np.array([2.0]))  # type: ignore[arg-type]
    np.testing.assert_allclose(jac, [[-2.0]])


def test_symbolic_model_ignores_unparsable_event(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        sym = to_symbolic_model(_model())
    assert [str(v) for v in sym.variables] == ["x"]
    assert "reset" in caplog.text
    assert "omitted" in caplog.text
