# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Differentiable switch times of scenarios and protocols (#288 Phase 3b, #294).

Durations are bound via `design.Free` and via expression-valued step
durations (`{"duration": <Value>}`), in Python-built scenarios / protocols
and in analysis files (mxl-schemas analysis spec_version 0.2).

`bind_durations` evaluates the expressions at the model's parameter values
before a scenario runs (keeping each under `"durationExpr"`), so offsets,
retimed output times and lowering see numbers; `_ops._protocol_ops` gives
every `IntegrateTo` of such a protocol its start and end as expressions on
the run's clock (cumulative: a duration moves every later boundary).

Every op boundary is a switch time τ on its run's clock, which is the
model's `time` and restarts at 0 with every run. At τ the state is reset by g (a `SetValues`; identity for a pure
parameter step) and the right-hand side switches from f(x⁻, p⁻) to
f(x⁺, p⁺). The derivative carriers apply this split across the boundary:

- forward: S += f(x_end)·dτ_end after an op, S -= f(x_start)·dτ_start
  before the next one, so across a switch
  S⁺ += ((∂g/∂x)·f(x⁻, p⁻) - f(x⁺, p⁺)) dτ;
- adjoint: θ += (λ_endᵀ f(x_end)) dτ_end - (λ_startᵀ f(x_start)) dτ_start
  per op, so across a switch d/dτ = λ(τ⁺)ᵀ((∂g/∂x)·f(x⁻, p⁻) - f(x⁺, p⁺))
  (AMICI's stauB).

A run that ends at a moving time also moves the output offset O of the runs
after it (later stages, `from` continuations; not of a `pre` run). Those are
the same functions of their own clock wherever they start, so the carried
derivatives don't change; only their rows, at fixed output times O + t, do:
d row -= (∂h/∂x f + ∂h/∂t) dO (f for a variable), and the adjoint's
transpose on the rows' cotangents (`_tree.OpVjp.offset`).

An observation exactly on a switch keeps MxlPy's convention: a time point on
a step's end belongs to that step (left limit; AMICI uses the right limit).
The objective is non-smooth where τ crosses an observation time.

References
----------
- Sensitivities across events (AMICI): Fröhlich, Theis, Rädler & Hasenauer (2017).
  Parameter estimation for dynamical systems with discrete events and logical
  operations. Bioinformatics 33(7). https://doi.org/10.1093/bioinformatics/btw764
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from mxlpy.analysis import _expr
from mxlpy.analysis._model import Ids, evaluate_value

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mxlpy.analysis._spec import Node, Scenario, Value
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "bind_durations",
    "duration_number",
    "duration_values",
    "end_expressions",
    "moves",
]


def duration_values(
    durations: Sequence[Value],
    parameters: Mapping[str, float],
    variables: Mapping[str, float],
    ids: Ids,
) -> Array:
    """Step durations evaluated as `Value`s (numbers or expressions), each ≥ 0.

    Raises for negative or non-finite durations; their gradients w.r.t.
    fitted / design names come from `_model.value_gradient`.
    """
    values = np.array(
        [evaluate_value(d, parameters, variables, ids) for d in durations],
        dtype=float,
    )
    if bad := [float(v) for v in values if not np.isfinite(v) or v < 0]:
        msg = f"Step durations must be finite and >= 0, not {bad}"
        raise ValueError(msg)
    return values


def _runs(s: Scenario) -> list[Node]:
    """Every run node of `s` itself (not its prefix): `pre`, stages, simulate."""
    out = list(s.pre)
    if s.stages is not None:
        out += [st["simulate"] for st in s.stages]
    elif s.simulate is not None:
        out.append(s.simulate)
    return out


def moves(s: Scenario) -> bool:
    """Whether a step duration of the chain of `s` is an expression (bound or not)."""
    return any(
        isinstance(_expression(step), dict)
        for c in s.chain()
        for run in _runs(c)
        if run.get("kind") == "protocol"
        for step in run["steps"]
    )


def duration_number(step: Mapping[str, Any]) -> float:
    """A step's duration as a number; raises for an unbound expression."""
    d = step["duration"]
    if isinstance(d, dict):
        msg = (
            "Expression step durations depend on parameter values: "
            "`_switch_times.bind_durations` evaluates them for a model"
        )
        raise ValueError(msg)  # noqa: TRY004
    return float(d)


def _expression(step: Mapping[str, Any]) -> Value:
    """A step's duration as given: its expression if bound, else itself."""
    return step.get("durationExpr", step["duration"])


def _duration_reads(s: Scenario) -> set[str]:
    """Parameter ids the expression durations of `s`'s own runs read."""
    return {
        n.removeprefix("param.")
        for run in _runs(s)
        if run.get("kind") == "protocol"
        for step in run["steps"]
        if isinstance(d := _expression(step), dict)
        for n in _expr.names(d)
    }


def _bind_run(
    sim: Node | None, parameters: Callable[[], Mapping[str, float]], ids: Ids
) -> Any:
    """A run node with its expression durations evaluated (itself without any)."""
    if sim is None or sim.get("kind") != "protocol":
        return sim
    steps = list(sim["steps"])
    if not any(isinstance(_expression(s), dict) for s in steps):
        return sim
    values = duration_values([_expression(s) for s in steps], parameters(), {}, ids)
    bound = [
        {**s, "duration": float(v), "durationExpr": _expression(s)}
        if isinstance(_expression(s), dict)
        else s
        for s, v in zip(steps, values, strict=True)
    ]
    return {**sim, "steps": bound}


def bind_durations(
    scenarios: Mapping[str, Scenario], model: DynamicModel
) -> dict[str, Scenario]:
    """`scenarios` with their expression durations evaluated at `model`'s values.

    Scenarios (and `from` prefixes) without expression durations are kept
    as they are, so their identity (the prefix cache's key) doesn't change.
    Bound steps keep the expression under `"durationExpr"`, so binding again
    re-evaluates it. Durations read parameters only (`param.<id>`), at the
    model's values: a duration reading a parameter its scenario chain sets
    raises (it would read the set value, but be bound before the run); the
    model's parameter values are only computed when some duration needs them.
    """
    from mxlpy.analysis._conditions import _set_names  # noqa: PLC0415

    ids = Ids.of(model)
    parameters = functools.cache(lambda: dict(model.get_parameter_values()))
    memo: dict[int, Scenario] = {}

    def bind(s: Scenario) -> Scenario:
        if (done := memo.get(id(s))) is not None:
            return done
        parent = None if s.from_ is None else bind(s.from_)
        if clash := sorted(_duration_reads(s) & {ids.id(k) for k in _set_names(s)}):
            msg = (
                f"Scenario {s.name!r}: its step durations read {clash}, which its"
                " scenario sets; durations read the model's parameter values"
            )
            raise ValueError(msg)
        pre = tuple(_bind_run(p, parameters, ids) for p in s.pre)
        simulate = _bind_run(s.simulate, parameters, ids)
        stages = (
            None
            if s.stages is None
            else tuple(
                st
                if (run := _bind_run(st["simulate"], parameters, ids)) is st["simulate"]
                else {**st, "simulate": run}
                for st in s.stages
            )
        )
        same = (
            parent is s.from_
            and simulate is s.simulate
            and all(a is b for a, b in zip(pre, s.pre, strict=True))
            and (
                stages is None
                or all(a is b for a, b in zip(stages, s.stages or (), strict=True))
            )
        )
        out = (
            s
            if same
            else replace(s, from_=parent, pre=pre, simulate=simulate, stages=stages)
        )
        memo[id(s)] = out
        return out

    return {name: bind(s) for name, s in scenarios.items()}


def end_expressions(steps: Sequence[Mapping[str, Any]]) -> list[Value] | None:
    """The steps' ends τ_i = Σ_{j≤i} d_j on the run's clock, as expressions.

    None if no step has an expression duration (`"durationExpr"`, see
    `bind_durations`): then no boundary moves.
    """
    if not any("durationExpr" in s for s in steps):
        return None
    out: list[Value] = []
    terms: list[Value] = []
    for s in steps:
        d = s.get("durationExpr", s["duration"])
        terms.append(d if isinstance(d, dict) else {"type": "Num", "value": float(d)})
        out.append({"type": "Add", "children": list(terms)})
    return out
