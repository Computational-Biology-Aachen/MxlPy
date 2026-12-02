# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Analysis expressions against mxl-schemas' cross-language fixture.

`expressions.fixtures.json` is a copy of mxl-schemas' `tests/expressions.fixtures.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mxlpy.analysis._expr import column, evaluate, names

FIXTURE = json.loads((Path(__file__).parent / "expressions.fixtures.json").read_text())


def _resolve_from(columns: dict[str, Any]) -> Any:
    def resolve(path: tuple[str, ...]) -> Any:
        key = ".".join(path)
        if key not in columns:
            raise KeyError(key)
        v = columns[key]
        return np.asarray(v, dtype=float) if isinstance(v, list) else float(v)

    return resolve


def name(v: str) -> dict[str, Any]:
    return {"type": "Name", "value": v}


def num(v: float) -> dict[str, Any]:
    return {"type": "Num", "value": v}


def nary(t: str, *children: dict[str, Any]) -> dict[str, Any]:
    return {"type": t, "children": list(children)}


COLS = _resolve_from(
    {"a": [1, 2, 3], "k": 2, "wt.x": [0.0, 1.0, 4.0], "t": [0.0, 1.0, 2.0]}
)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["src"])
def test_fixture_case(case: dict[str, Any]) -> None:
    got = evaluate(case["tree"], _resolve_from(FIXTURE["columns"]))
    want = case["value"]
    if isinstance(want, list):
        assert isinstance(got, np.ndarray)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)
    else:
        assert not isinstance(got, np.ndarray)
        assert got == pytest.approx(want, rel=1e-12)


def test_broadcast_scalar_over_array() -> None:
    got = evaluate(nary("Minus", name("wt.x"), num(1)), COLS)
    np.testing.assert_array_equal(got, [-1.0, 0.0, 3.0])


def test_broadcast_length_mismatch() -> None:
    resolve = _resolve_from({"a": [1, 2, 3], "b": [1, 2]})
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate(nary("Add", name("a"), name("b")), resolve)


def test_unknown_reference_raises() -> None:
    with pytest.raises(KeyError, match="nope"):
        evaluate(name("nope"), COLS)


def test_unknown_node_raises() -> None:
    with pytest.raises(ValueError, match="Cannot evaluate a RateOf node"):
        evaluate({"type": "RateOf", "child": name("a")}, COLS)


def test_ieee_semantics() -> None:
    assert evaluate(nary("Divide", num(1), num(0)), COLS) == math.inf
    assert math.isnan(evaluate({"type": "Ln", "child": num(-1)}, COLS))  # type: ignore[arg-type]


def test_unary_minus_and_left_fold() -> None:
    assert evaluate(nary("Minus", num(3)), COLS) == -3
    assert evaluate(nary("Minus", num(10), num(3), num(2)), COLS) == 5
    assert evaluate(nary("Divide", num(8), num(2), num(2)), COLS) == 2


def test_rem_and_int_divide_truncate() -> None:
    assert evaluate(nary("Rem", num(-7), num(3)), COLS) == -1
    assert evaluate(nary("IntDivide", num(-7), num(2)), COLS) == -3


def test_chained_comparison() -> None:
    got = evaluate(nary("LessThan", num(0), name("wt.x"), num(3)), COLS)
    np.testing.assert_array_equal(got, [0.0, 1.0, 0.0])
    assert evaluate(nary("LessThan", num(1), num(2), num(3)), COLS) == 1


def test_piecewise_array_condition() -> None:
    cond = nary("GreaterThan", name("wt.x"), num(0.5))
    got = evaluate(nary("Piecewise", name("a"), cond, num(-1)), COLS)
    np.testing.assert_array_equal(got, [-1.0, 2.0, 3.0])


def test_piecewise_scalar_condition_selects_array() -> None:
    got = evaluate(nary("Piecewise", name("a"), num(1), name("wt.x")), COLS)
    np.testing.assert_array_equal(got, [1.0, 2.0, 3.0])
    assert math.isnan(evaluate(nary("Piecewise", num(1), num(0)), COLS))  # type: ignore[arg-type]


def test_index_out_of_range() -> None:
    with pytest.raises(IndexError, match="out of range"):
        evaluate(nary("Index", name("a"), num(3)), COLS)


def test_array_node_needs_array() -> None:
    with pytest.raises(TypeError, match="Sum needs an array"):
        evaluate(nary("Sum", name("k")), COLS)
    with pytest.raises(TypeError, match="Index needs a number"):
        evaluate(nary("Index", name("a"), name("a")), COLS)


def test_bool_not_and_logic() -> None:
    assert evaluate(nary("Not", {"type": "Bool", "value": False}), COLS) == 1
    assert evaluate(nary("And", num(1), num(2)), COLS) == 1
    assert evaluate(nary("Xor", num(1), num(2)), COLS) == 0


def test_factorial_rounds() -> None:
    assert evaluate({"type": "Factorial", "child": num(4.4)}, COLS) == 24


def test_column_rejects_scalar() -> None:
    np.testing.assert_array_equal(column(name("a"), COLS), [1.0, 2.0, 3.0])
    with pytest.raises(TypeError, match="not a column"):
        column(nary("Sum", name("a")), COLS)


def test_names() -> None:
    tree = nary(
        "Add",
        {"type": "Log", "child": name("wt.x"), "base": num(10)},
        {"type": "Pow", "left": name("param.k"), "right": name("a")},
        nary("Index", name("wt.x"), num(-1)),
    )
    assert names(tree) == {"wt.x", "param.k", "a"}
