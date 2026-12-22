# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import pytest
import sympy

from mxlpy.meta.source_tools import fn_to_sympy_expr

if TYPE_CHECKING:
    from collections.abc import Callable


def _within(x: float, y: float) -> bool:
    return x > 0 and y > x


def _outside(x: float, y: float) -> bool:
    return not (x > 0 and y > 0) or x > 2


def _gated(x: float, y: float) -> float:
    return y if x > 1 or y > 1 else 0.5


@pytest.mark.parametrize("fn", [_within, _outside, _gated])
def test_conditions(fn: Callable) -> None:
    x, y = sympy.symbols("x y")
    expr = fn_to_sympy_expr(fn, origin="test")
    assert expr is not None
    for a, b in product([-1.0, 0.5, 1.5, 3.0], repeat=2):
        assert sympy.simplify(expr.subs({x: a, y: b})) == fn(a, b)


def _either(x: float, y: float) -> float:
    return x or y


def test_logic_between_numbers_is_refused() -> None:
    """`x or y` is x or y in Python, not a condition."""
    assert fn_to_sympy_expr(_either, origin="test") is None


def test_context_updated() -> None:
    # FIXME: implement this
    assert True


def test_fn_to_source() -> None:
    # FIXME: implement this
    assert True


def test_fn_to_sympy_expr() -> None:
    # FIXME: implement this
    assert True


def test_fn_to_sympy_exprs() -> None:
    # FIXME: implement this
    assert True


def test_get_fn_ast() -> None:
    # FIXME: implement this
    assert True


def test_get_fn_source() -> None:
    # FIXME: implement this
    assert True
