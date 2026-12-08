# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Model side of an analysis: ids, values and structural edits."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._steady_state_builder import SteadyStateModelBuilder
from mxlpy.analysis import _expr
from mxlpy.meta.identifiers import canonical_identifier_map

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mxlpy.analysis._spec import Node, Value
    from mxlpy.types import AnyModel

__all__ = [
    "Ids",
    "apply_edits",
    "evaluate_value",
    "ieee_copy",
    "parameter_values",
    "value_gradient",
]


class Ids:
    """Maps analysis ids (canonical, mxl-schemas `identifiers.json`) to model names.

    An id is a model name, or the canonical identifier of one (as MxlPy's
    exporters write them).
    """

    def __init__(self, names: list[str]) -> None:
        """Map the names of one model."""
        self._names = set(names)
        canonical = canonical_identifier_map(names)
        self._to_name = {ident: name for name, ident in canonical.items()}
        self._to_id = canonical

    @classmethod
    def of(cls, model: AnyModel) -> Ids:
        """Ids of every name of `model`."""
        return cls(list(model.ids))

    def name(self, id_: str) -> str:
        """The model name of `id_` (itself if it is a name)."""
        if id_ in self._names:
            return id_
        return self._to_name.get(id_, id_)

    def id(self, name: str) -> str:
        """The analysis id of the model name `name`."""
        return self._to_id.get(name, name)

    def names(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """`values` keyed by model names."""
        return {self.name(k): v for k, v in values.items()}


def ieee_copy[M: AnyModel](model: M) -> M:
    """A copy of `model` whose parameter values are numpy floats.

    They divide by zero to inf / nan, as mxlweb-core's numbers do, instead of
    raising (Python defers `x / y` to numpy as `float64` subclasses `float`).
    """
    m = deepcopy(model)
    m.update_parameters(
        {
            k: np.float64(p.value)
            for k, p in m.get_raw_parameters().items()
            if isinstance(p.value, (int, float))
        }
    )
    return m


def parameter_values(model: AnyModel) -> dict[str, float]:
    """Every parameter's value, initial assignments evaluated; nan / inf don't warn."""
    with np.errstate(all="ignore"):
        values = dict(model.get_parameter_values())
        if missing := [k for k in model.get_parameter_names() if k not in values]:
            args = (
                model.evaluate(include_parameters=True)
                if isinstance(model, SteadyStateModelBuilder)
                else model.get_args()
            )
            values |= {k: args[k] for k in missing}
    return values


def evaluate_value(
    value: Value,
    parameters: Mapping[str, float],
    variables: Mapping[str, float],
    ids: Ids,
) -> float:
    """A scenario value: a number, or an expression over `param.<id>` / `init.<id>`."""
    if isinstance(value, (int, float)):
        return float(value)

    def resolve(path: tuple[str, ...]) -> float:
        scope, *rest = path
        source = (
            parameters if scope == "param" else variables if scope == "init" else None
        )
        name = ids.name(".".join(rest))
        if source is None or name not in source:
            msg = f"Unknown reference {'.'.join(path)!r} in a scenario value"
            raise KeyError(msg)
        return float(source[name])

    out = _expr.evaluate(value, resolve)
    if np.ndim(out) != 0:
        msg = "A scenario value must be a number, not a column"
        raise ValueError(msg)
    return float(out)


def value_gradient(
    value: Value,
    parameters: Mapping[str, float],
    variables: Mapping[str, float],
    ids: Ids,
) -> tuple[dict[str, float], dict[str, float]]:
    """∂g/∂(parameters) and ∂g/∂(variables) of a scenario value g, by model name.

    Exact derivative rules over the expression tree (forward mode), replacing
    central differences; only an expression
    with a node that has no rule (array nodes, `Rem`, `Factorial`, ...) falls
    back to central differences of the whole value. The chain rule of
    differentiable levels (#288 Phase 3a: scenario / protocol-step parameter
    values and `SetValues` values over fitted parameters) and of
    expression-valued durations (Phase 3b) goes through it; a number has
    empty gradients. Piecewise-constant nodes (comparisons, `Floor`, ...)
    have zero derivatives, as almost everywhere.
    """
    if isinstance(value, (int, float)):
        return {}, {}
    refs = _expr.names(value)
    scopes = {"param": parameters, "init": variables}

    def key(ref: str) -> tuple[str, str]:
        scope, _, rest = ref.partition(".")
        source = scopes.get(scope)
        name = ids.name(rest)
        if source is None or name not in source:
            msg = f"Unknown reference {ref!r} in a scenario value"
            raise KeyError(msg)
        return scope, name

    keys = {ref: key(ref) for ref in refs}
    try:
        with np.errstate(all="ignore"):
            _, grad = _dual(
                value,
                lambda ref: (float(scopes[keys[ref][0]][keys[ref][1]]), {ref: 1.0}),
            )
    except (_NoRule, ZeroDivisionError):
        grad = _central(value, parameters, variables, ids, keys)
    dp: dict[str, float] = {}
    dx: dict[str, float] = {}
    for ref, g in grad.items():
        scope, name = keys[ref]
        out = dp if scope == "param" else dx
        out[name] = out.get(name, 0.0) + float(g)
    return dp, dx


class _NoRule(Exception):
    """A node without a derivative rule."""


type _Dual = tuple[float, dict[str, float]]


def _lin(*terms: tuple[float, dict[str, float]]) -> dict[str, float]:
    """Σ c_i · grad_i."""
    out: dict[str, float] = {}
    for c, g in terms:
        if c == 0:
            continue
        for k, v in g.items():
            out[k] = out.get(k, 0.0) + c * v
    return out


_UNARY_DERIVATIVES: dict[str, Any] = {
    "Abs": np.sign,
    "Exp": np.exp,
    "Ln": lambda x: 1 / x,
    "Sin": np.cos,
    "Cos": lambda x: -np.sin(x),
    "Tan": lambda x: 1 / np.cos(x) ** 2,
    "Sec": lambda x: np.sin(x) / np.cos(x) ** 2,
    "Csc": lambda x: -np.cos(x) / np.sin(x) ** 2,
    "Cot": lambda x: -1 / np.sin(x) ** 2,
    "Asin": lambda x: 1 / np.sqrt(1 - x**2),
    "Acos": lambda x: -1 / np.sqrt(1 - x**2),
    "Atan": lambda x: 1 / (1 + x**2),
    "Acot": lambda x: -1 / (1 + x**2),
    "Sinh": np.cosh,
    "Cosh": np.sinh,
    "Tanh": lambda x: 1 - np.tanh(x) ** 2,
    "Sech": lambda x: -np.sinh(x) / np.cosh(x) ** 2,
    "Csch": lambda x: -np.cosh(x) / np.sinh(x) ** 2,
    "Coth": lambda x: -1 / np.sinh(x) ** 2,
    "ArcSinh": lambda x: 1 / np.sqrt(x**2 + 1),
    "ArcCosh": lambda x: 1 / np.sqrt(x**2 - 1),
    "ArcTanh": lambda x: 1 / (1 - x**2),
    "Ceiling": lambda _: 0.0,
    "Floor": lambda _: 0.0,
}
_CONSTANT = {
    "Bool", "Pi", "E", "Implies", "Not", "And", "Or", "Xor", "Eq", "NotEqual",
    "GreaterThan", "GreaterEqual", "LessThan", "LessEqual",
}  # fmt: skip


def _dual(node: Mapping[str, Any], name: Any) -> _Dual:
    """Value and gradient (by reference) of a scalar expression."""
    t = node["type"]
    children: list[Mapping[str, Any]] = node.get("children", [])

    def ev(n: Mapping[str, Any]) -> _Dual:
        return _dual(n, name)

    if t == "Num":
        return float(node["value"]), {}
    if t == "Name":
        return name(node["value"])
    if t in _CONSTANT:
        return float(_expr.evaluate(node, _values_of(name))), {}
    if t == "Pow":
        (x, gx), (y, gy) = ev(node["left"]), ev(node["right"])
        v = float(np.power(x, y))
        dy = v * float(np.log(x)) if gy else 0.0
        return v, _lin((y * float(np.power(x, y - 1)) if gx else 0.0, gx), (dy, gy))
    if t == "Log":
        (x, gx), (b, gb) = ev(node["child"]), ev(node["base"])
        lb = float(np.log(b))
        v = float(_expr.evaluate(node, _values_of(name)))
        return v, _lin((1 / (x * lb), gx), (-v / (b * lb) if gb else 0.0, gb))
    if t == "Sqrt":
        (x, gx), (n, gn) = ev(node["child"]), ev(node["base"])
        v = float(np.power(x, 1 / n)) if n != 2 else float(np.sqrt(x))  # noqa: PLR2004
        dn = -v * float(np.log(x)) / n**2 if gn else 0.0
        return v, _lin((v / (n * x) if gx else 0.0, gx), (dn, gn))
    if t == "Piecewise":
        pairs = [(children[i], children[i + 1]) for i in range(0, len(children) - 1, 2)]
        for value, cond in pairs:
            if ev(cond)[0] != 0:
                return ev(value)
        return ev(children[-1]) if len(children) % 2 == 1 else (float("nan"), {})
    if (rule := _UNARY_DERIVATIVES.get(t)) is not None:
        x, gx = ev(node["child"])
        v = float(
            _expr.evaluate({"type": t, "child": {"type": "Num", "value": x}}, _none)
        )
        return v, _lin((float(rule(x)), gx))
    if t in {"Add", "Mul", "Minus", "Divide", "Max", "Min"}:
        values = [ev(c) for c in children]
        if not values:
            raise _NoRule
        if t == "Minus" and len(values) == 1:
            return -values[0][0], _lin((-1.0, values[0][1]))
        v, g = values[0]
        for w, h in values[1:]:
            match t:
                case "Add":
                    v, g = v + w, _lin((1.0, g), (1.0, h))
                case "Minus":
                    v, g = v - w, _lin((1.0, g), (-1.0, h))
                case "Mul":
                    v, g = v * w, _lin((w, g), (v, h))
                case "Divide":
                    v, g = float(np.divide(v, w)), _lin((1 / w, g), (-v / w**2, h))
                case "Max":
                    v, g = (v, g) if v >= w else (w, h)
                case _:
                    v, g = (v, g) if v <= w else (w, h)
        return float(v), g
    raise _NoRule


def _none(path: tuple[str, ...]) -> float:
    msg = f"Unexpected reference {'.'.join(path)!r}"
    raise KeyError(msg)


def _values_of(name: Any) -> Any:
    """A `resolve` of `_expr.evaluate` reading the values of `_dual`'s `name`."""

    def resolve(path: tuple[str, ...]) -> float:
        return name(".".join(path))[0]

    return resolve


def _central(
    value: Node,
    parameters: Mapping[str, float],
    variables: Mapping[str, float],
    ids: Ids,
    keys: Mapping[str, tuple[str, str]],
) -> dict[str, float]:
    """Central differences of a value, by reference (no derivative rule)."""
    out: dict[str, float] = {}
    for ref, (scope, name) in keys.items():
        base = float((parameters if scope == "param" else variables)[name])
        h = 1e-6 * max(abs(base), 1.0)

        def at(v: float, scope: str = scope, name: str = name) -> float:
            p = dict(parameters) | ({name: v} if scope == "param" else {})
            x = dict(variables) | ({name: v} if scope == "init" else {})
            return evaluate_value(value, p, x, ids)

        out[ref] = (at(base + h) - at(base - h)) / (2 * h)
    return out


def _rule(node: Node, ids: Ids) -> tuple[Any, list[str]]:
    """A model function from an expression over model ids."""
    from mxlpy.serialize import _node_dict_to_fn  # noqa: PLC0415

    fn, args = _node_dict_to_fn(_renamed(node, ids))
    return fn, args


def _renamed(node: Any, ids: Ids) -> Any:
    if isinstance(node, dict):
        if node.get("type") == "Name":
            return node | {"value": ids.name(str(node["value"]))}
        return {k: _renamed(v, ids) for k, v in node.items()}
    if isinstance(node, list):
        return [_renamed(v, ids) for v in node]
    return node


def apply_edits[M: AnyModel](
    model: M,
    edits: tuple[Node, ...] | list[Node],
    data: Mapping[str, tuple[float, ...]],
) -> M:
    """A copy of `model` with structural edits applied (mxl-schemas `modelEdit`)."""
    if not edits:
        return model
    ids = Ids.of(model)
    m: Any = deepcopy(model)
    for edit in edits:
        if "removeReaction" in edit:
            if not isinstance(m, KineticModelBuilder):
                msg = "removeReaction needs a kinetic model"
                raise TypeError(msg)
            m.remove_reaction(ids.name(edit["removeReaction"]))
        elif "addParameter" in edit:
            m.add_parameter(edit["addParameter"], float(edit["value"]))
        elif "clampVariable" in edit:
            name = ids.name(edit["clampVariable"])
            m.remove_variable(name)
            m.add_parameter(name, float(edit["to"]))
        elif "setData" in edit:
            name = ids.name(edit["setData"])

            def column(path: tuple[str, ...]) -> np.ndarray:
                scope, *rest = path
                key = ".".join(rest)
                if scope != "data" or key not in data:
                    msg = f"Unknown reference {'.'.join(path)!r} in setData"
                    raise KeyError(msg)
                return np.asarray(data[key], dtype=float)

            values = np.atleast_1d(_expr.evaluate(edit["to"], column))
            current = m.get_raw_data()[name] if hasattr(m, "get_raw_data") else None
            if current is not None and len(current) != len(values):
                msg = f"setData {name!r}: the expression gives {len(values)} values, the data has {len(current)}"
                raise ValueError(msg)
            m.update_data(name, pd.Series(values, dtype=float))
        elif "parameterToAssignment" in edit:
            name = ids.name(edit["parameterToAssignment"])
            fn, args = _rule(edit["to"], ids)
            m.remove_parameter(name)
            m.add_derived(name, fn=fn, args=args)
        elif "setAssignment" in edit:
            fn, args = _rule(edit["to"], ids)
            m.update_derived(ids.name(edit["setAssignment"]), fn=fn, args=args)
        else:
            msg = f"Unknown model edit {sorted(edit)}"
            raise ValueError(msg)
    return cast(M, m)
