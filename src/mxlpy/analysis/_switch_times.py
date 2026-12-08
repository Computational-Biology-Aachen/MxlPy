# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Differentiable switch times of scenarios and protocols (#288 Phase 3b, #294).

Durations are bound via `design.Free` and via expression-valued step
durations in Python-built scenarios / protocols (lowering evaluates a
duration as a `Value`). Allowing `param.` in step durations of analysis
FILES is a follow-up in mxl-schemas, not part of this.

Every op boundary is a switch time τ in absolute output time; data times
stay fixed. The optimiser / `design.Free` sees durations (bounds ≥ 0,
`min_spacing`), internally they are cumulative: a duration moves every later
boundary, and a prefix's end moves its children's local clocks (the chain
through `_conditions.start_offset` / `output_window`).

At τ the state is reset by g (a `SetValues`; identity for a pure parameter
step) and the right-hand side switches from f(x⁻, p⁻) to f(x⁺, p⁺):

- forward: S⁺ += ((∂g/∂x)·f(x⁻, p⁻) - f(x⁺, p⁺)) dτ
- adjoint: d/dτ = λ(τ⁺)ᵀ((∂g/∂x)·f(x⁻, p⁻) - f(x⁺, p⁺))   (AMICI's stauB)

An observation exactly on a switch keeps MxlPy's convention: a time point on
a step's end belongs to that step (left limit; AMICI uses the right limit).
The objective is non-smooth where τ crosses an observation time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mxlpy._planned import todo
from mxlpy.analysis._conditions import start_offset
from mxlpy.analysis._model import evaluate_value

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy.analysis._model import Ids
    from mxlpy.analysis._spec import Scenario, Value
    from mxlpy.types import Array

__all__ = [
    "adjoint_jump",
    "boundaries",
    "duration_values",
    "forward_jump",
    "offset_derivatives",
]


def duration_values(
    durations: Sequence[Value],
    parameters: Mapping[str, float],
    variables: Mapping[str, float],
    ids: Ids,
) -> Array:
    """Step durations evaluated as `Value`s (numbers or expressions), each ≥ 0.

    Raises for negative durations; their gradients w.r.t. fitted / design
    names come from `_model.value_gradient`.
    """
    values = np.array(
        [evaluate_value(d, parameters, variables, ids) for d in durations],
        dtype=float,
    )
    todo(294, values)


def boundaries(durations: Array, offset: float) -> tuple[Array, Array]:
    """Switch times τ_i = offset + Σ_{j≤i} d_j and dτ/d(durations).

    The Jacobian is lower-triangular ones: a duration moves every later
    boundary. `offset` is the scenario's start in output time (its `from`
    chain's end), whose own derivatives come from `offset_derivatives`.
    """
    taus = offset + np.cumsum(durations)
    todo(294, taus, np.tril(np.ones((len(durations), len(durations)))))


def offset_derivatives(s: Scenario, names: Sequence[str]) -> dict[str, float]:
    """D `start_offset(s)` / d (duration-bound names): the `from`-offset shift.

    A prefix's end moves its children's local clocks, so the data times of a
    continuation, fixed in output time, move on its own clock.
    """
    todo(294, start_offset(s), names)


def forward_jump(dg_dx: Array, f_minus: Array, f_plus: Array) -> Array:
    """dS⁺/dτ at a switch: (∂g/∂x)·f(x⁻, p⁻) - f(x⁺, p⁺) (one column of S per τ)."""
    todo(294, dg_dx @ f_minus - f_plus)


def adjoint_jump(lam_plus: Array, dg_dx: Array, f_minus: Array, f_plus: Array) -> float:
    """D objective / dτ at a switch: λ(τ⁺)ᵀ((∂g/∂x)·f(x⁻, p⁻) - f(x⁺, p⁺))."""
    todo(294, float(lam_plus @ forward_jump(dg_dx, f_minus, f_plus)))
