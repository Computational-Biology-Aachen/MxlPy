# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Data handling of an analysis after its scenarios are simulated.

Runs `deriveEach`, `ops`, `collect` and `derive` over the simulated
scenarios, and checks `golden` series against stored reference values. The
semantics, reference resolution included, follow green-sloth's validation
engine (`validation/run.ts`, `validation/compare.ts`).

References resolve
- inside a scenario (`deriveEach`, `ops`): `col`, `<op>.<col>` (an op's
  result; `<op>` alone is its `value`), `ddt.<var>`, `param.<id>`,
  `init.<id>`, `data.<name>`
- globally (`collect`, `derive`, `golden`): a derived column, `data.<name>`,
  `<table>.<col>`, `<scenario>.<in-scenario reference>`, and `param.<id>` /
  `init.<id>` of the first scenario
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy.analysis import _expr
from mxlpy.analysis._named import OPS, OpContext

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.analysis._expr import Resolve, Value
    from mxlpy.types import Array

__all__: list[str] = []

DEFAULT_TOLERANCE = 0.01
_X_MATCH = 1e-9
_FLAT_FLOOR = 1e-3


@dataclass
class ScenarioFrame:
    """One simulated scenario, as data handling sees it.

    Attributes
    ----------
    frame
        Columns: `time`, variables, derived values, `ddt.<var>` if returned,
        then the `deriveEach` and op columns added in place.
    ops
        Results of the scenario's named ops, by their `as`.
    protocol
        The protocol steps it was simulated with, or None.
    params
        What `param.<id>` resolves to.
    init
        What `init.<id>` resolves to.

    """

    frame: dict[str, Array]
    ops: dict[str, dict[str, Array]] = field(default_factory=dict)
    protocol: list[dict[str, Any]] | None = None
    params: dict[str, float] = field(default_factory=dict)
    init: dict[str, float] = field(default_factory=dict)


def _data(data: Mapping[str, Any] | None, name: str | None) -> Array:
    if data is None or name is None or name not in data:
        msg = f"Unknown data column {name!r}"
        raise KeyError(msg)
    return np.asarray(data[name], dtype=np.float64)


def scenario_resolver(state: ScenarioFrame, data: Mapping[str, Any] | None) -> Resolve:
    """Resolves references inside one scenario (`deriveEach`, `ops`)."""

    def resolve(path: tuple[str, ...]) -> float | Array:
        a = path[0]
        b = path[1] if len(path) > 1 else None
        if a == "data":
            return _data(data, b)
        if a in ("param", "init"):
            values = state.params if a == "param" else state.init
            if b not in values:
                msg = f"Unknown {'.'.join(path)}"
                raise KeyError(msg)
            return values[b]
        if a in state.ops:
            col = state.ops[a].get(b if b is not None else "value")
            if col is not None:
                return col
        elif a == "ddt" and f"ddt.{b}" in state.frame:
            return state.frame[f"ddt.{b}"]
        elif len(path) == 1 and a in state.frame:
            return state.frame[a]
        msg = f"Unknown column {'.'.join(path)!r}"
        raise KeyError(msg)

    return resolve


def global_resolver(
    scenarios: Mapping[str, ScenarioFrame],
    tables: Mapping[str, Mapping[str, Array]],
    derived: Mapping[str, Array],
    data: Mapping[str, Any] | None,
) -> Resolve:
    """Resolves references across scenarios, tables and derived columns.

    The mappings are looked up on every call, so entries added later (a
    `collect` table, a `derive` column) resolve too.
    """

    def resolve(path: tuple[str, ...]) -> float | Array:
        head = path[0]
        if len(path) == 1 and head in derived:
            return derived[head]
        if head == "data":
            return _data(data, path[1] if len(path) > 1 else None)
        if (table := tables.get(head)) is not None:
            if len(path) > 1 and path[1] in table:
                return table[path[1]]
            msg = f"Unknown column {'.'.join(path)!r}"
            raise KeyError(msg)
        if (state := scenarios.get(head)) is not None:
            return scenario_resolver(state, data)(path[1:])
        if head in ("param", "init") and scenarios:
            return scenario_resolver(next(iter(scenarios.values())), data)(path)
        msg = f"Unknown reference {'.'.join(path)!r}: not a scenario or derived column"
        raise KeyError(msg)

    return resolve


def _column_of(src: Mapping[str, Any] | str, resolve: Resolve) -> Array:
    node = {"type": "Name", "value": src} if isinstance(src, str) else src
    return _expr.column(node, resolve)


def run_data_handling(
    analysis: Mapping[str, Any],
    scenarios: dict[str, ScenarioFrame],
    tables: dict[str, dict[str, Array]],
    collect: Mapping[str, Any],
) -> tuple[dict[str, Array], dict[str, dict[str, Array]]]:
    """Run an analysis' `deriveEach`, `ops`, `collect` and `derive`.

    Parameters
    ----------
    analysis
        The raw analysis dict; its `deriveEach`, `ops`, `derive` and `data`
        are used.
    scenarios
        The simulated scenarios, in the analysis' order. `deriveEach` and op
        results are added to them in place.
    tables
        Tables already computed (elasticities, stability).
    collect
        The `collect` tables to build, in order: scan and response
        coefficient tables first, then the analysis' own `collect`.

    Returns
    -------
    tuple[dict[str, Array], dict[str, dict[str, Array]]]
        The `derive` columns and every table (`tables` plus `collect`).

    """
    data: Mapping[str, Any] | None = analysis.get("data")
    derived: dict[str, Array] = {}
    tables = dict(tables)

    for state in scenarios.values():
        resolve = scenario_resolver(state, data)
        for name, src in analysis.get("deriveEach", {}).items():
            state.frame[name] = _expr.column(src, resolve)

    for spec in analysis.get("ops", []):
        ids = [spec["scenario"]] if "scenario" in spec else list(scenarios)
        for sid in ids:
            if (state := scenarios.get(sid)) is None:
                msg = f"Op {spec['as']!r}: unknown scenario {sid!r}"
                raise KeyError(msg)
            resolve = scenario_resolver(state, data)
            if spec["op"] == "column":
                state.frame[spec["as"]] = _expr.column(spec["expr"], resolve)
                continue
            if (op := OPS.get(spec["op"])) is None:
                msg = f"Unknown op {spec['op']!r}"
                raise KeyError(msg)
            out = op(
                spec,
                OpContext(
                    column=lambda src, r=resolve: _column_of(src, r),
                    protocol=state.protocol,
                ),
            )
            state.ops[spec["as"]] = out
            if spec.get("into"):
                state.frame[spec["as"]] = out["value"]

    resolve = global_resolver(scenarios, tables, derived, data)
    for name, table in collect.items():
        frame: dict[str, Array] = {"x": np.asarray(table["x"], dtype=np.float64)}
        for col, exprs in table["columns"].items():
            frame[col] = np.array([_number(e, resolve) for e in exprs], dtype=float)
        tables[name] = frame

    for name, src in analysis.get("derive", {}).items():
        derived[name] = _expr.column(src, resolve)

    return derived, tables


def _number(node: Mapping[str, Any], resolve: Resolve) -> float:
    v: Value = _expr.evaluate(node, resolve)
    if isinstance(v, np.ndarray):
        msg = f"{_expr.describe(node)!r} is not a number"
        raise TypeError(msg)
    return v


def compare_series(
    sim_x: Array,
    sim_y: Array,
    golden_x: Array,
    golden_y: Array,
    *,
    by_index: bool,
) -> float:
    """Max |sim - golden| / scale over the golden's points.

    The scale is range(golden), but at least 1e-3 of max |golden|: a series
    flat to rounding noise has no meaningful range. An all-zero golden has a
    scale of 1. Each golden point is matched to the nearest simulated `x`
    (which must lie within 1e-9 relative), or by position with `by_index`.
    A NaN anywhere makes the error NaN.
    """
    sim_x = np.asarray(sim_x, dtype=np.float64)
    sim_y = np.asarray(sim_y, dtype=np.float64)
    golden_x = np.asarray(golden_x, dtype=np.float64)
    golden_y = np.asarray(golden_y, dtype=np.float64)
    if len(golden_y) == 0:
        msg = "The golden series is empty"
        raise ValueError(msg)
    lo, hi = float(np.min(golden_y)), float(np.max(golden_y))
    scale = max(hi - lo, _FLAT_FLOOR * max(abs(lo), abs(hi)))
    if scale == 0 or math.isnan(scale):
        scale = 1.0
    if by_index and len(sim_x) != len(golden_x):
        msg = f"{len(sim_x)} points, golden has {len(golden_x)}"
        raise ValueError(msg)
    error = 0.0
    j = 0
    for i, x in enumerate(golden_x):
        if by_index:
            j = i
        else:
            # Nearest, not first within tolerance: that spans several samples
            # at tiny x.
            while j < len(sim_x) - 1 and abs(sim_x[j + 1] - x) <= abs(sim_x[j] - x):
                j += 1
            if abs(sim_x[j] - x) > _X_MATCH * (1 + abs(x)):
                msg = f"No simulated point at x={x} (nearest {sim_x[j]})"
                raise ValueError(msg)
        err = abs(sim_y[j] - golden_y[i]) / scale
        if math.isnan(err) or err > error:
            error = float(err)
            if math.isnan(err):
                break
    return error


def check(
    analysis: Mapping[str, Any],
    golden: Mapping[str, Any],
    value: Callable[[Mapping[str, Any]], Array],
) -> dict[str, float]:
    """Each `golden` series' error against the stored reference values.

    Parameters
    ----------
    analysis
        The raw analysis dict (its `id` and `golden`).
    golden
        The golden file: ``{analysis_id: {series: {"x": [...], "y": [...]}}}``.
    value
        Evaluates an expression tree globally to a column, e.g.
        ``lambda node: _expr.column(node, global_resolver(...))``.

    Returns
    -------
    dict[str, float]
        The relative error (see `compare_series`) per series; compare it with
        the series' `tolerance`, by default `DEFAULT_TOLERANCE`.

    """
    out: dict[str, float] = {}
    for series, spec in analysis.get("golden", {}).items():
        want = golden.get(analysis["id"], {}).get(series)
        if want is None:
            msg = f"No golden for {analysis['id']}/{series}"
            raise KeyError(msg)
        out[series] = compare_series(
            value(spec["x"]),
            value(spec["y"]),
            np.asarray(want["x"], dtype=np.float64),
            np.asarray(want["y"], dtype=np.float64),
            by_index=bool(spec.get("byIndex", False)),
        )
    return out
