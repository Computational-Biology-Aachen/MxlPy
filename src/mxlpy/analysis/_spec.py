# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Reading mxl-schemas analysis files into scenarios.

Scans and response coefficients expand into plain scenarios plus `collect`
tables, as green-sloth's engine does, so every simulation of an analysis is a
scenario and shares prefixes through `from` (mxl-schemas ADR 0016). The
analysis' defaults (simulation, tolerances, solver hint, data) are copied
into each scenario, so a scenario taken out of its analysis, e.g. as a fit
condition, simulates exactly as it does in `analysis.execute`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from os import PathLike

__all__ = [
    "Analysis",
    "Scenario",
    "Value",
    "from_dict",
    "from_file",
]

type Node = Mapping[str, Any]
type Value = float | Node
"""A number or an expression node over `param.<id>` / `init.<id>`."""

_DEFAULT_TOLERANCE = 1e-8
_DEFAULT_METHOD = "Radau"
_MCA_DISPLACEMENT = 1e-4

_ANALYSIS_KEYS = {
    "id", "title", "description", "scenarios", "scans", "mca", "stability",
    "simulate", "rtol", "atol", "exportMethod", "exportTolerances", "returnRhs",
    "data", "deriveEach", "ops", "collect", "derive", "plots", "golden",
}  # fmt: skip
_SCENARIO_KEYS = {
    "from", "parameters", "initial", "edits", "simulate", "pre", "stages",
    "allowFailure", "rtol", "atol",
}  # fmt: skip
_SCAN_KEYS = {
    "from", "over", "scale", "grid", "x", "columns", "simulate", "edits",
    "allowFailure",
}  # fmt: skip
_MCA_KEYS = {
    "type", "wrt", "outputs", "normalized", "displacement", "at", "set",
    "initial", "edits",
}  # fmt: skip
_STABILITY_KEYS = {"set", "initial", "edits"}


@dataclass(frozen=True, eq=False)
class Scenario:
    """One scenario of an analysis: what to change, what to run, where to start.

    Attributes
    ----------
    name
        The scenario's name in its analysis; its columns are `<name>.<column>`
    from_
        The scenario this one continues from (its final state), or None
    parameters
        Parameter values, set first (numbers or expressions over
        `param.<id>` / `init.<id>`)
    initial
        Initial values of variables; in a continuing scenario a variable's
        new absolute value (a bolus)
    edits
        Structural changes (mxl-schemas `modelEdit`)
    pre
        Unrecorded runs handing on their final state
    simulate
        The recorded run (the analysis' default if the scenario has none),
        or None: with `stages`, or a pure prefix
    stages
        A chain of recorded runs instead of `simulate`
    allow_failure
        A failed solve gives NaN instead of an error
    rtol, atol
        Tolerances of the default integrator
    method
        Scipy method of the default integrator, which runs Radau and LSODA
        on Native if it is installed (see `execute`)
    return_rhs
        Also record `ddt.<variable>`
    data
        The analysis' constant columns (for `setData` edits)

    """

    name: str
    from_: Scenario | None = None
    parameters: Mapping[str, Value] = field(default_factory=dict)
    initial: Mapping[str, Value] = field(default_factory=dict)
    edits: tuple[Node, ...] = ()
    pre: tuple[Node, ...] = ()
    simulate: Node | None = None
    stages: tuple[Node, ...] | None = None
    allow_failure: bool = False
    rtol: float = _DEFAULT_TOLERANCE
    atol: float = _DEFAULT_TOLERANCE
    method: str = _DEFAULT_METHOD
    return_rhs: bool = False
    data: Mapping[str, tuple[float, ...]] = field(default_factory=dict)

    def chain(self) -> list[Scenario]:
        """The scenarios this one continues from, root first, ending with itself."""
        out: list[Scenario] = []
        s: Scenario | None = self
        while s is not None:
            out.append(s)
            s = s.from_
        return out[::-1]

    @property
    def steady_state(self) -> bool:
        """Whether the scenario reports one steady state (a Series of values)."""
        return (
            self.stages is None
            and self.simulate is not None
            and self.simulate.get("kind") == "steadyState"
        )

    @property
    def protocol(self) -> list[Node] | None:
        """The steps of the recorded protocol, if the recorded run is one."""
        if self.simulate is not None and self.simulate.get("kind") == "protocol":
            return list(self.simulate["steps"])
        return None


@dataclass(frozen=True, eq=False)
class Analysis:
    """One entry of an analysis file: its scenarios and the rest of its spec.

    Scans and response coefficients are already expanded into `scenarios`
    (named `<scan>_<i>`, `<mca>_ref`, `<mca>_up<i>`, `<mca>_down<i>`), with
    their tables in `collect`.

    Attributes
    ----------
    id
        The analysis' id
    scenarios
        Every scenario, including the expanded ones
    collect
        Tables collected across scenarios: scans and response coefficients
        first, then the analysis' own
    elasticities
        Elasticity specs (`mca` entries other than response coefficients)
    stability
        Stability specs
    spec
        The analysis as read (data handling, golden checks, plots)

    """

    id: str
    scenarios: dict[str, Scenario]
    collect: dict[str, Node] = field(default_factory=dict)
    elasticities: dict[str, Node] = field(default_factory=dict)
    stability: dict[str, Node] = field(default_factory=dict)
    spec: Node = field(default_factory=dict)


###############################################################################
# Reading
###############################################################################


def _check_keys(obj: Any, allowed: set[str], where: str) -> None:
    if not isinstance(obj, dict):
        msg = f"{where}: expected an object, got {type(obj).__name__}"
        raise TypeError(msg)
    if unknown := sorted(set(obj) - allowed):
        msg = f"{where}: unknown keys {unknown}"
        raise ValueError(msg)


def _name(id_: str) -> Node:
    return {"type": "Name", "value": id_}


def _num(value: float) -> Node:
    return {"type": "Num", "value": value}


def _last(ref: str) -> Node:
    return {"type": "Index", "children": [_name(ref), _num(-1)]}


def _scaled(base: Value, factor: float) -> Node:
    return {
        "type": "Mul",
        "children": [
            _num(base) if isinstance(base, (int, float)) else base,
            _num(factor),
        ],
    }


def _scan_rows(name: str, scan: Node) -> list[dict[str, float]]:
    """The rows of scanned values, without the `scale` columns."""
    over: dict[str, list[float]] = dict(scan["over"])
    if scan.get("grid"):
        rows: list[dict[str, float]] = [{}]
        for id_, values in over.items():
            rows = [row | {id_: v} for row in rows for v in values]
        return rows
    lengths = [len(v) for v in (*over.values(), *dict(scan.get("scale", {})).values())]
    n = max(lengths)
    if any(length not in {1, n} for length in lengths):
        msg = f"scan {name!r}: its columns differ in length"
        raise ValueError(msg)
    return [
        {id_: v[0] if len(v) == 1 else v[i] for id_, v in over.items()}
        for i in range(n)
    ]


def _scan_x(name: str, scan: Node) -> list[float]:
    if (x := scan.get("x")) is not None:
        return list(x)
    for values in dict(scan["over"]).values():
        if len(values) > 1:
            return list(values)
    msg = f"scan {name!r}: a scan without a varying column needs `x`"
    raise ValueError(msg)


def _expand_scan(name: str, scan: Node) -> tuple[dict[str, dict[str, Any]], Node]:
    _check_keys(scan, _SCAN_KEYS, f"scan {name!r}")
    rows = _scan_rows(name, scan)
    scale: dict[str, list[float]] = dict(scan.get("scale", {}))
    ids = [f"{name}_{i}" for i in range(len(rows))]
    raw: dict[str, dict[str, Any]] = {}
    for i, row in enumerate(rows):
        edits = [
            {**e, "value": row[e["addParameter"]]}
            if "addParameter" in e and e["addParameter"] in row
            else e
            for e in scan.get("edits", [])
        ]
        added = {e["addParameter"] for e in edits if "addParameter" in e}
        parameters: dict[str, Value] = {k: v for k, v in row.items() if k not in added}
        for id_, factors in scale.items():
            factor = factors[0] if len(factors) == 1 else factors[i]
            parameters[id_] = _scaled(_name(f"param.{id_}"), factor)
        entry: dict[str, Any] = {"parameters": parameters}
        if edits:
            entry["edits"] = edits
        if "simulate" in scan:
            entry["simulate"] = scan["simulate"]
        if scan.get("allowFailure"):
            entry["allowFailure"] = True
        if "from" in scan:
            entry["from"] = scan["from"]
        raw[ids[i]] = entry
    table = {
        "x": _scan_x(name, scan),
        "columns": {
            "index": [_num(i) for i in range(len(ids))],
            **{c: [_last(f"{id_}.{c}") for id_ in ids] for c in scan["columns"]},
        },
    }
    return raw, table


def _expand_response(name: str, mca: Node) -> tuple[dict[str, dict[str, Any]], Node]:
    d = float(mca.get("displacement", _MCA_DISPLACEMENT))
    normalized = bool(mca.get("normalized", True))
    base: dict[str, Any] = {"simulate": {"kind": "steadyState"}}
    if "set" in mca:
        base["parameters"] = dict(mca["set"])
    if "initial" in mca:
        base["initial"] = dict(mca["initial"])
    if "edits" in mca:
        base["edits"] = list(mca["edits"])
    ref = f"{name}_ref"
    raw: dict[str, dict[str, Any]] = {ref: base}

    def old(p: str) -> Value:
        return dict(mca.get("set", {})).get(p, _name(f"param.{p}"))

    for i, p in enumerate(mca["wrt"]):
        for direction, factor in (("up", 1 + d), ("down", 1 - d)):
            raw[f"{name}_{direction}{i}"] = base | {
                "parameters": dict(mca.get("set", {})) | {p: _scaled(old(p), factor)}
            }

    def coefficient(out: str, i: int, p: str) -> Node:
        diff = {
            "type": "Minus",
            "children": [_last(f"{name}_up{i}.{out}"), _last(f"{name}_down{i}.{out}")],
        }
        if normalized:
            return {
                "type": "Divide",
                "children": [
                    {"type": "Divide", "children": [diff, _num(2 * d)]},
                    _last(f"{ref}.{out}"),
                ],
            }
        p_old = old(p)
        return {
            "type": "Divide",
            "children": [
                diff,
                {
                    "type": "Mul",
                    "children": [
                        _num(2 * d),
                        _num(p_old) if isinstance(p_old, (int, float)) else p_old,
                    ],
                },
            ],
        }

    table = {
        "x": list(range(len(mca["wrt"]))),
        "columns": {
            out: [coefficient(out, i, p) for i, p in enumerate(mca["wrt"])]
            for out in mca["outputs"]
        },
    }
    return raw, table


def _scenario(
    name: str,
    raw: dict[str, Any],
    analysis: Node,
    resolved: dict[str, Scenario],
) -> Scenario:
    if "edits" in raw and "from" in raw:
        msg = f"scenario {name!r}: a scenario continuing `from` another can't have `edits`"
        raise ValueError(msg)
    tolerances = analysis.get("exportTolerances", {})
    simulate = raw.get("simulate")
    if simulate is None and "stages" not in raw:
        simulate = analysis.get("simulate")
    return Scenario(
        name=name,
        from_=resolved[raw["from"]] if "from" in raw else None,
        parameters=dict(raw.get("parameters", {})),
        initial=dict(raw.get("initial", {})),
        edits=tuple(raw.get("edits", ())),
        pre=tuple(raw.get("pre", ())),
        simulate=simulate,
        stages=tuple(raw["stages"]) if "stages" in raw else None,
        allow_failure=bool(raw.get("allowFailure", False)),
        rtol=float(
            tolerances.get(
                "rtol", raw.get("rtol", analysis.get("rtol", _DEFAULT_TOLERANCE))
            )
        ),
        atol=float(
            tolerances.get(
                "atol", raw.get("atol", analysis.get("atol", _DEFAULT_TOLERANCE))
            )
        ),
        method=str(analysis.get("exportMethod", _DEFAULT_METHOD)),
        return_rhs=bool(analysis.get("returnRhs", False)),
        data={
            k: tuple(float(x) for x in v) for k, v in analysis.get("data", {}).items()
        },
    )


def _resolve_order(raws: dict[str, dict[str, Any]], analysis_id: str) -> list[str]:
    """Scenario names with every `from` target before the scenarios continuing it."""
    order: list[str] = []
    state: dict[str, str] = {}

    def visit(name: str, path: list[str]) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "visiting":
            cycle = " -> ".join([*path[path.index(name) :], name])
            msg = f"analysis {analysis_id!r}: `from` forms a cycle: {cycle}"
            raise ValueError(msg)
        state[name] = "visiting"
        if (parent := raws[name].get("from")) is not None:
            if parent not in raws:
                msg = f"analysis {analysis_id!r}: scenario {name!r} continues from unknown scenario {parent!r}"
                raise ValueError(msg)
            visit(parent, [*path, name])
        state[name] = "done"
        order.append(name)

    for name in raws:
        visit(name, [])
    return order


def _analysis(spec: Node) -> Analysis:
    _check_keys(spec, _ANALYSIS_KEYS, "analysis")
    id_ = str(spec["id"])
    raws: dict[str, dict[str, Any]] = {}
    for name, raw in dict(spec.get("scenarios", {})).items():
        _check_keys(raw, _SCENARIO_KEYS, f"scenario {name!r}")
        raws[name] = dict(raw)
    collect: dict[str, Node] = {}
    expanded: list[tuple[dict[str, dict[str, Any]], Node, str]] = [
        (*_expand_scan(name, scan), name)
        for name, scan in dict(spec.get("scans", {})).items()
    ]
    elasticities: dict[str, Node] = {}
    for name, mca in dict(spec.get("mca", {})).items():
        _check_keys(mca, _MCA_KEYS, f"mca {name!r}")
        if mca["type"] == "responseCoefficients":
            expanded.append((*_expand_response(name, mca), name))
        else:
            elasticities[name] = mca
    for extra, table, name in expanded:
        if clash := set(extra) & set(raws):
            msg = f"analysis {id_!r}: {name!r} expands to scenarios {sorted(clash)} that already exist"
            raise ValueError(msg)
        raws |= extra
        collect[name] = table
    collect |= dict(spec.get("collect", {}))
    for name, setup in dict(spec.get("stability", {})).items():
        _check_keys(setup, _STABILITY_KEYS, f"stability {name!r}")

    resolved: dict[str, Scenario] = {}
    for name in _resolve_order(raws, id_):
        resolved[name] = _scenario(name, raws[name], spec, resolved)
    return Analysis(
        id=id_,
        scenarios={name: resolved[name] for name in raws},
        collect=collect,
        elasticities=elasticities,
        stability=dict(spec.get("stability", {})),
        spec=spec,
    )


def from_dict(document: Mapping[str, Any]) -> list[Analysis]:
    """Read a parsed analysis document (`kind: "analysis"`, mxl-schemas ADR 0012)."""
    if document.get("kind") != "analysis":
        msg = f"not an analysis document (kind {document.get('kind')!r})"
        raise ValueError(msg)
    return [_analysis(spec) for spec in document["analyses"]]


def from_file(source: str | PathLike[str] | Mapping[str, Any]) -> list[Analysis]:
    """Read an analysis file (`kind: "analysis"`, mxl-schemas ADR 0012).

    Examples
    --------
        >>> [a] = analysis.from_file("light_response.analysis.json")
        >>> a.scenarios["high"]

    Parameters
    ----------
    source
        Path of the file, or its parsed JSON

    Returns
    -------
    list[Analysis]
        One entry per analysis of the file

    """
    if isinstance(source, (str, Path)) or hasattr(source, "__fspath__"):
        document = json.loads(Path(source).read_text(encoding="utf-8"))  # type: ignore[arg-type]
    else:
        document = source
    return from_dict(document)  # type: ignore[arg-type]
