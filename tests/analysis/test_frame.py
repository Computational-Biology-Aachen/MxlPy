# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Per-scenario data handling and golden comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mxlpy.analysis._expr import column
from mxlpy.analysis._frame import (
    ScenarioFrame,
    check,
    compare_series,
    global_resolver,
    run_data_handling,
)


def name(v: str) -> dict[str, Any]:
    return {"type": "Name", "value": v}


def num(v: float) -> dict[str, Any]:
    return {"type": "Num", "value": v}


def nary(t: str, *children: dict[str, Any]) -> dict[str, Any]:
    return {"type": t, "children": list(children)}


def last(node: dict[str, Any]) -> dict[str, Any]:
    return nary("Index", node, num(-1))


def _scenarios() -> dict[str, ScenarioFrame]:
    t = np.array([0.0, 1.0, 2.0, 3.0])
    return {
        "wt": ScenarioFrame(
            frame={"time": t, "x": np.array([0.0, 1.0, 4.0, 9.0])},
            params={"k": 2.0},
            init={"x": 0.0},
        ),
        "mut": ScenarioFrame(
            frame={"time": t, "x": np.array([0.0, 2.0, 1.0, 3.0])},
            params={"k": 5.0},
            init={"x": 0.0},
        ),
    }


ANALYSIS: dict[str, Any] = {
    "id": "fig1",
    "data": {"obs": [1.0, 1.0, 1.0, 1.0]},
    "deriveEach": {
        "xk": nary("Mul", name("x"), name("param.k")),
    },
    "ops": [
        {"op": "column", "as": "y", "expr": nary("Add", name("xk"), name("data.obs"))},
        {"op": "gradient", "as": "dx", "of": "x", "into": True},
        {"op": "peaks", "as": "pk", "of": "x", "scenario": "mut"},
    ],
    "derive": {
        "delta": nary("Minus", name("wt.y"), name("mut.y")),
        "ratio": nary("Divide", name("finals.xf"), last(name("finals.xf"))),
    },
}

COLLECT: dict[str, Any] = {
    "finals": {
        "x": [0, 1],
        "columns": {
            "xf": [last(name("wt.x")), last(name("mut.x"))],
            "slope": [last(name("wt.dx")), last(name("mut.dx.value"))],
        },
    },
    "peaks": {"x": [0], "columns": {"t": [nary("Index", name("mut.pk.time"), num(0))]}},
}


def test_run_data_handling() -> None:
    scenarios = _scenarios()
    pre = {"elast": {"x": np.array([0.0]), "v": np.array([0.5])}}
    derived, tables = run_data_handling(ANALYSIS, scenarios, pre, COLLECT)
    wt, mut = scenarios["wt"], scenarios["mut"]

    np.testing.assert_array_equal(wt.frame["xk"], [0, 2, 8, 18])
    np.testing.assert_array_equal(mut.frame["xk"], [0, 10, 5, 15])
    np.testing.assert_array_equal(wt.frame["y"], [1, 3, 9, 19])
    np.testing.assert_array_equal(wt.frame["dx"], np.gradient(wt.frame["x"]))
    assert set(wt.ops) == {"dx"}
    assert set(mut.ops) == {"dx", "pk"}
    np.testing.assert_array_equal(mut.ops["pk"]["time"], [1.0])

    assert set(tables) == {"elast", "finals", "peaks"}
    np.testing.assert_array_equal(tables["finals"]["x"], [0, 1])
    np.testing.assert_array_equal(tables["finals"]["xf"], [9.0, 3.0])
    np.testing.assert_array_equal(tables["peaks"]["t"], [1.0])
    np.testing.assert_array_equal(tables["finals"]["slope"], [5.0, 2.0])

    np.testing.assert_array_equal(derived["delta"], [1 - 1, 3 - 11, 9 - 6, 19 - 16])
    np.testing.assert_array_equal(derived["ratio"], [3.0, 1.0])


def test_collect_columns_map_x() -> None:
    scenarios = _scenarios()
    collect = {"t": {"x": [0, 1], "columns": {"x": [last(name("wt.x")), num(3)]}}}
    _, tables = run_data_handling({}, scenarios, {}, collect)
    # `columns.x` overrides the table's own `x`, as in green-sloth.
    np.testing.assert_array_equal(tables["t"]["x"], [9.0, 3.0])


def test_global_param_is_first_scenario() -> None:
    scenarios = _scenarios()
    derived, _ = run_data_handling(
        {"derive": {"z": nary("Mul", name("wt.x"), name("param.k"))}},
        scenarios,
        {},
        {},
    )
    np.testing.assert_array_equal(derived["z"], [0, 2, 8, 18])


def test_ddt_and_op_value_references() -> None:
    scenarios = _scenarios()
    scenarios["wt"].frame["ddt.x"] = np.array([1.0, 3.0, 5.0, 7.0])
    analysis = {
        "ops": [{"op": "cumTrapz", "as": "area", "of": "ddt.x", "scenario": "wt"}],
        "derive": {"a": name("wt.area"), "b": name("wt.area.value")},
    }
    derived, _ = run_data_handling(analysis, scenarios, {}, {})
    np.testing.assert_array_equal(derived["a"], [0.0, 2.0, 6.0, 12.0])
    np.testing.assert_array_equal(derived["a"], derived["b"])
    # Without `into`, an op's result isn't a frame column.
    assert "area" not in scenarios["wt"].frame


@pytest.mark.parametrize(
    ("analysis", "collect", "match"),
    [
        ({"deriveEach": {"z": name("nope")}}, {}, "Unknown column 'nope'"),
        ({"deriveEach": {"z": name("param.nope")}}, {}, "Unknown param.nope"),
        ({"derive": {"z": name("nope.x")}}, {}, "not a scenario or derived"),
        ({"derive": {"z": name("data.nope")}}, {}, "Unknown data column"),
        ({"ops": [{"op": "nope", "as": "z"}]}, {}, "Unknown op 'nope'"),
        ({"ops": [{"op": "peaks", "as": "z", "of": "x", "scenario": "ko"}]}, {}, "ko"),
        ({}, {"t": {"x": [0], "columns": {"c": [name("wt.x")]}}}, "not a number"),
        ({"derive": {"z": last(name("wt.x"))}}, {}, "not a column"),
    ],
)
def test_errors(analysis: dict[str, Any], collect: dict[str, Any], match: str) -> None:
    with pytest.raises((KeyError, TypeError), match=match):
        run_data_handling(analysis, _scenarios(), {}, collect)


def test_compare_series_nearest_x() -> None:
    sim_x = np.array([0.0, 1e-12, 1.0, 2.0, 3.0])
    sim_y = np.array([5.0, 7.0, 1.0, 2.0, 3.0])
    # x = 0 matches sim index 0 (nearest), not the 1e-12 sample after it.
    err = compare_series(
        sim_x, sim_y, np.array([0.0, 2.0]), np.array([5.0, 2.5]), by_index=False
    )
    assert err == pytest.approx(0.5 / 2.5)


def test_compare_series_missing_x() -> None:
    with pytest.raises(ValueError, match=r"No simulated point at x=1\.5"):
        compare_series(
            np.array([0.0, 1.0, 2.0]),
            np.zeros(3),
            np.array([1.5]),
            np.array([1.0]),
            by_index=False,
        )


def test_compare_series_by_index() -> None:
    err = compare_series(
        np.array([10.0, 20.0]),
        np.array([1.0, 2.0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 3.0]),
        by_index=True,
    )
    assert err == pytest.approx(0.5)
    with pytest.raises(ValueError, match="3 points, golden has 2"):
        compare_series(
            np.zeros(3), np.zeros(3), np.zeros(2), np.zeros(2), by_index=True
        )


def test_compare_series_scales() -> None:
    x = np.array([0.0, 1.0])
    # all-zero golden: scale 1
    assert compare_series(x, np.array([0.0, 0.1]), x, np.zeros(2), by_index=False) == (
        pytest.approx(0.1)
    )
    # flat golden: scale 1e-3 * max |golden|
    got = compare_series(
        x, np.array([100.0, 100.1]), x, np.full(2, 100.0), by_index=False
    )
    assert got == pytest.approx(1.0)


def test_compare_series_nan_fails() -> None:
    x = np.array([0.0, 1.0, 2.0])
    got = compare_series(
        x, np.array([np.nan, 1.0, 5.0]), x, np.array([0.0, 1.0, 2.0]), by_index=False
    )
    assert np.isnan(got)


def test_check() -> None:
    scenarios = _scenarios()
    analysis = {
        "id": "fig1",
        "golden": {
            "wt": {"x": name("wt.time"), "y": name("wt.x")},
            "mut": {"x": name("mut.time"), "y": name("mut.x"), "byIndex": True},
        },
    }
    derived, tables = run_data_handling(analysis, scenarios, {}, {})
    resolve = global_resolver(scenarios, tables, derived, None)
    golden = {
        "fig1": {
            "wt": {"x": [1.0, 3.0], "y": [1.0, 9.0]},
            "mut": {"x": [0, 0, 0, 0], "y": [0.0, 2.0, 1.0, 3.3]},
        }
    }
    errors = check(analysis, golden, lambda node: column(node, resolve))
    assert errors["wt"] == 0
    assert errors["mut"] == pytest.approx(0.3 / 3.3)

    with pytest.raises(KeyError, match="No golden for fig1/mut"):
        check(
            analysis,
            {"fig1": {"wt": golden["fig1"]["wt"]}},
            lambda n: column(n, resolve),
        )
