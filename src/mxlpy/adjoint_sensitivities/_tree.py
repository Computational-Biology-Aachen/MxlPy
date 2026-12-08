# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Adjoints as a transform over the op tree (#288 Phase 2b-2c, #294).

The forward pass runs the scenarios' op tree (`analysis._ops.lower`) on
`Executor` with an `AdjointRecorder`, which keeps an `OpRecord` per op. The
backward pass walks the tree in reverse, op by op, with local
vector-Jacobian products built on the existing per-backend pullbacks
(discrete adjoint on compiled Native Radau / LSODA, continuous adjoint for
Python / scipy). A per-op VJP takes the cotangents at the op's output points
(t_eval rows, interior points included) plus the cotangent on the op's final
state and returns (λ at the op's start, θ-gradient).

Shared `from` prefixes: the leaves' cotangents (state λ and parameter
gradients) are summed at `from` branch points, so a prefix has ONE backward
pass whatever the number of leaves continuing from it (exact: a prefix's
pullback is linear in its cotangent). Prefix forward tapes are kept for the
backward pass, bounded by `Native.max_tape_bytes`; `TapeTooLarge` falls back
to the continuous adjoint through the existing chain (`_core._first_pullback`).

Exactness: with `discrete_adjoint` the gradient is exact for the computation
as split into ops (a fresh IVP per op, ADR 0015), i.e. for
`ScenarioPullback.simulated`, not for `Simulator`'s continued-integrator
protocol simulation. The C side of all of this waits for the Phase-1 C
executor (#278 / #280); the per-op VJPs map 1:1 onto its ops. No JAX executor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mxlpy._planned import planned, todo
from mxlpy.adjoint_sensitivities import _discrete
from mxlpy.adjoint_sensitivities._core import (
    AdjointSensitivities,
    Pullback,
    _candidates,
    _check_columns,
)
from mxlpy.forward_sensitivities._core import _check_names, _warn_once
from mxlpy.integrators import DefaultIntegrator

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy.adjoint_sensitivities._core import _Method
    from mxlpy.analysis._ops import OpRecord, TreeNode
    from mxlpy.analysis._spec import Scenario
    from mxlpy.integrators import IntegratorType
    from mxlpy.types import ArrayLike, DerivativeMethod, DynamicModel, Result

__all__ = ["OpVjp", "ScenarioPullback", "scenario_pullback"]


###############################################################################
# Per-op vector-Jacobian products
###############################################################################


@planned(294)
@dataclass(frozen=True)
class OpVjp:
    """The adjoint at one point of the tree: what flows backwards through an op.

    Attributes
    ----------
    lam
        λ, the cotangent of the state (by variable name)
    theta
        Gradient w.r.t. the parameter values in force and the names
        differentiated w.r.t. (by name); `SetValues` maps in-force values
        back onto the names their expressions read

    """

    lam: pd.Series
    theta: pd.Series

    def __add__(self, other: OpVjp) -> OpVjp:
        """Sum of two adjoints, e.g. of the leaves at a `from` branch point."""
        todo(294, self.lam.add(other.lam, fill_value=0.0))


def _integrate_vjp(
    record: OpRecord, cotangents: pd.DataFrame | None, after: OpVjp
) -> OpVjp:
    """VJP of an `IntegrateTo`: the recorded per-backend pullback.

    The final-state cotangent `after.lam` is added onto the op's last output
    row; λ at the op's start is read directly from the backend
    (`AdjointSensitivities.adjoint` at t0: free for the discrete tape, the
    continuous adjoint reads λ(t0) instead of N_x all-zero quadratures, as
    CVODES / SciMLSensitivity return du0 = λ(t0)). Only where a backend can't
    expose λ0 the record's pullback is w.r.t. θ and all states. The θ-gradient
    is w.r.t. the parameter values in force during the op.
    """
    assert record.pullback is not None  # noqa: S101
    res = record.pullback(cotangents if cotangents is not None else pd.DataFrame())
    todo(294, res, after)


def _set_values_vjp(record: OpRecord, after: OpVjp) -> OpVjp:
    """VJP of a `SetValues` with values e over (θ, x).

    λ_in = (∂e/∂x)ᵀ λ_set + λ_untouched, where "untouched" excludes the set
    coordinates; θ-grad += (∂e/∂θ)ᵀ λ_set (`analysis._model.value_gradient`),
    and set parameters pass their in-force cotangent on to the names their
    expressions read (#288 Phase 3a). `initialise=True` runs the initial
    assignments, whose chain rule the caller (the root's `_chain_factors`)
    already applies: no double counting.
    """
    from mxlpy.analysis._ops import SetValues  # noqa: PLC0415

    op = record.op
    assert isinstance(op, SetValues)  # noqa: S101
    todo(294, op.variables, op.parameters, op.initialise, record.before, after)


def _steady_state_vjp(record: OpRecord, after: OpVjp) -> OpVjp:
    """VJP of a `ToSteadyState`: the transposed implicit function theorem.

    One transposed solve per tree with the conserved totals of the incoming
    state (λ at the op's start is the gradient w.r.t. the totals). A singular
    Jacobian or failed steady state is a condition failure (a Result error),
    as today, no finite differences. The gradient is exact only at a
    converged fixed point.
    """
    assert record.pullback is not None  # noqa: S101
    final = after.lam.reindex(record.pullback.simulated.index).fillna(0.0)
    todo(294, record.pullback(final), after.theta)


def _op_vjp(record: OpRecord, cotangents: pd.DataFrame | None, after: OpVjp) -> OpVjp:
    """VJP of one recorded op (cotangents at its output points + `after` → its start).

    `Push` / `Pop` / `Restart` / `Emit` / `Discard` have no derivative effect
    beyond which parameter values apply (a `Pop` hands the cotangents of the
    restored values back to the matching `Push`) and where cotangents are
    placed (an `Emit` turns a leaf's cotangent rows into the op's points).
    """
    # analysis (scipy via its expressions) loads lazily, as `import mxlpy` must stay light
    from mxlpy.analysis._ops import SetValues, ToSteadyState  # noqa: PLC0415

    match record.op:
        case SetValues():
            todo(294, _set_values_vjp(record, after))
        case ToSteadyState():
            todo(294, _steady_state_vjp(record, after))
        case _:
            todo(294, _integrate_vjp(record, cotangents, after))


###############################################################################
# Tree pullback
###############################################################################


@planned(294)
@dataclass
class _RecordedTree:
    """A lowered node with its forward records, and its continuations.

    Attributes
    ----------
    node
        The op-tree node
    records
        Its ops' records (`AdjointRecorder.records`), in op order
    children
        Continuations from its final checkpoint (`from`)

    """

    node: TreeNode
    records: list[OpRecord]
    children: list[_RecordedTree] = field(default_factory=list)


def _leaf_cotangents(
    tree: _RecordedTree, cotangents: Mapping[str, pd.DataFrame | pd.Series]
) -> dict[int, pd.DataFrame]:
    """Cotangents per output op (record index), from those of the leaves' outputs.

    Output times are shifted back by each run's offset onto its own clock;
    rows on a step's end belong to that step (left limit).
    """
    todo(294, tree.records, cotangents)


def _tree_pullback(
    tree: _RecordedTree, cotangents: Mapping[str, pd.DataFrame | pd.Series]
) -> OpVjp:
    """Backward pass over a recorded tree: the adjoint at the root's start.

    The children's adjoints at this node's end are summed (`OpVjp.__add__`)
    before the node's own ops run backwards, so every prefix has one
    backward pass.
    """
    ends = [_tree_pullback(child, cotangents) for child in tree.children]
    points = _leaf_cotangents(tree, cotangents)
    todo(294, ends, points, _op_vjp)


###############################################################################
# Public API
###############################################################################


@planned(294)
@dataclass(eq=False)
class ScenarioPullback:
    """Several scenarios (an op tree) and the vector-Jacobian products of their values.

    As `Pullback`, for scenarios continuing from shared prefixes: calling it
    with cotangents per scenario returns the gradient of
    `Σ_s sum(cotangents[s] * simulated[s])` w.r.t. `wrt`, with one backward
    pass per prefix. With `discrete_adjoint` the gradient is exact for the
    computation as split into ops (a fresh IVP per op), i.e. for
    `simulated`, not for `Simulator`'s continued-integrator protocol.

    Attributes
    ----------
    simulated
        Values per scenario (output times x columns; a Series for steady states)
    wrt
        Names gradients are w.r.t.
    method
        `discrete_adjoint`, `continuous_adjoint` or `finite_difference`
        (whole-tree, models with events)

    """

    simulated: dict[str, pd.DataFrame | pd.Series]
    wrt: list[str]
    method: _Method
    _trees: list[_RecordedTree] = field(default_factory=list, repr=False)

    def __call__(
        self, cotangents: Mapping[str, pd.DataFrame | pd.Series]
    ) -> Result[AdjointSensitivities]:
        """Gradient of the weighted sum over all scenarios.

        `AdjointSensitivities.simulated` concatenates the scenarios' values
        (keys: scenario names), `adjoint` is λ at the roots' start.
        """
        vjps = [_tree_pullback(tree, cotangents) for tree in self._trees]
        todo(294, vjps, self.wrt)

    def leaf(self, scenario: str) -> Pullback:
        """The pullback of one scenario's values: cotangents only on that leaf.

        For consumers of a single `Pullback` (e.g. one fit condition).
        """
        todo(294, self.simulated[scenario], self.wrt, self.method)


def _native_fast_path(
    model: DynamicModel, protocol: pd.DataFrame, integrator: IntegratorType
) -> bool:
    """Whether a protocol takes the Native segmented discrete adjoint.

    Pure parameter-step protocols (no state sets, no expression durations)
    with a Native integrator: `_discrete.forward(segments=...)`, one C call,
    one tape. Deleted once the Phase-1 C executor runs the op tree.
    """
    todo(294, _discrete.supports(integrator), protocol.columns, model)


def _protocol_tree_pullback(
    model: DynamicModel,
    protocol: pd.DataFrame,
    time_points: ArrayLike,
    wrt: list[str],
    *,
    columns: list[str] | None,
    y0: dict[str, float] | None,
    integrator: IntegratorType,
    method: DerivativeMethod,
) -> Result[Pullback]:
    """Generic adjoint of a protocol time course over its lowered ops (#288 Phase 2c).

    `_ops.protocol_ops` + `AdjointRecorder` + `_tree_pullback`; the
    protocol-path finite differences (`_core._protocol_finite_difference`)
    stay only for models with events.
    """
    from mxlpy.analysis._ops import protocol_ops  # noqa: PLC0415

    ops = protocol_ops(protocol, np.asarray(time_points, dtype=float))
    todo(294, ops, model, wrt, columns, y0, integrator, method)


def scenario_pullback(
    model: DynamicModel,
    scenarios: Mapping[str, Scenario],
    output_times: Mapping[str, ArrayLike | None],
    wrt: list[str],
    *,
    columns: list[str] | None = None,
    integrator: IntegratorType | None = None,
    method: DerivativeMethod = "auto",
    displacement: float = 1e-3,
    tolerance: float = 1e-6,
    rel_norm: bool = False,
) -> Result[ScenarioPullback]:
    """Simulate scenarios (sharing `from` prefixes) and return their vector-Jacobian products.

    The scenarios lower to an op tree, run once forwards on `Executor` with an
    `AdjointRecorder`, and the returned `ScenarioPullback` runs the backward
    transform for any cotangents per scenario, one backward pass per prefix.
    Scenario values (levels, `SetValues`) and Python-built step durations
    may be expressions over `wrt` (#288 Phase 3); their chain rule and the
    switch-time jump terms are part of the gradient.

    Parameters
    ----------
    model
        Model the scenarios run on
    scenarios
        Scenarios by name; `from` prefixes not listed run too, unreported
    output_times
        Output times per scenario (None: the scenario's own recorded times,
        or its steady state)
    wrt
        Parameters and variables (for their initial values) to differentiate
        w.r.t.
    columns
        Values cotangents may weight, all variables if None
    integrator
        Integrator, defaults to the default integrator. With `Native`, adjoints
        are discrete and run in compiled code
    method
        `auto` = `uses_adjoint(model, len(wrt), integrator)` (Native →
        discrete adjoint, else thresholds; LM / Jacobian fits keep forward
        sensitivities); models with events use whole-tree finite differences
        with a warning (once)
    displacement
        Relative step of the finite differences of initial assignments
    tolerance
        Steady-state tolerance
    rel_norm
        Whether to use the relative norm for the steady-state check

    Returns
    -------
    Result[ScenarioPullback]
        The simulated values and their vector-Jacobian product

    """
    integrator = DefaultIntegrator if integrator is None else integrator
    columns = list(model.get_variable_names()) if columns is None else list(columns)
    _check_names(model, wrt)
    _check_columns(model, columns)
    candidates: Sequence[_Method] = _candidates(
        method, model, len(wrt), integrator, protocol=False
    )
    if getattr(model, "_events", None):
        _warn_once("Using finite-difference sensitivities, as the model has events")
    from mxlpy.analysis._ops import AdjointRecorder, Executor, lower  # noqa: PLC0415

    roots = lower(scenarios)
    recorder = AdjointRecorder(wrt=list(wrt), method=candidates[0])
    executor = Executor(model, lambda _: integrator, carrier=recorder)
    todo(294, executor, roots, output_times, displacement, tolerance, rel_norm)
