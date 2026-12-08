# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Model side of an analysis: ids, values and structural edits."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._planned import todo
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

    Symbolic (reverse mode over the expression tree), replacing the central
    differences of `_conditions._Run._row`. The chain rule of differentiable
    levels (#288 Phase 3a: scenario / protocol-step parameter values and
    `SetValues` values over fitted parameters) and of expression-valued
    durations (Phase 3b) goes through it; a number has empty gradients.
    """
    refs = set() if isinstance(value, (int, float)) else _expr.names(value)
    todo(294, refs, parameters, variables, ids)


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
