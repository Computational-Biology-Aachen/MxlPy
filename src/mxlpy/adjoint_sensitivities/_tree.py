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

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from mxlpy.adjoint_sensitivities import _discrete
from mxlpy.adjoint_sensitivities._core import (
    AdjointSensitivities,
    Pullback,
    _candidates,
    _check_columns,
)
from mxlpy.forward_sensitivities._core import _check_names, _select_times, _warn_once
from mxlpy.integrators import DefaultIntegrator, resolve_integrator
from mxlpy.integrators._events import model_events
from mxlpy.types import Result

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mxlpy.adjoint_sensitivities._core import _Method
    from mxlpy.adjoint_sensitivities._native_tree import NativeTree
    from mxlpy.analysis._ops import Op, OpRecord, TreeNode
    from mxlpy.analysis._spec import Scenario
    from mxlpy.integrators import IntegratorType
    from mxlpy.types import Array, ArrayLike, DerivativeMethod, DynamicModel

__all__ = ["OpVjp", "ScenarioPullback", "scenario_pullback"]

_LOGGER = logging.getLogger(__name__)


###############################################################################
# Per-op vector-Jacobian products
###############################################################################


class _VjpFailed(Exception):
    """A per-op pullback failed during the backward pass."""

    def __init__(self, cause: Exception) -> None:
        super().__init__(str(cause))
        self.cause = cause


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
    offset
        The cotangent of the output offset: what the rows of the runs after
        this point, at fixed output times, gain if the offset moves. An
        `Emit` whose run end moves hands it on to the parameters in force
        there (a later `SetValues` of the same names doesn't apply to it)

    """

    lam: pd.Series
    theta: pd.Series
    offset: float = 0.0

    def __add__(self, other: OpVjp) -> OpVjp:
        """Sum of two adjoints, e.g. of the leaves at a `from` branch point."""
        return OpVjp(
            self.lam.add(other.lam, fill_value=0.0),
            self.theta.add(other.theta, fill_value=0.0),
            self.offset + other.offset,
        )


def _unwrap(res: Result[AdjointSensitivities]) -> AdjointSensitivities:
    if isinstance(out := res.value, Exception):
        raise _VjpFailed(out)
    return out


def _start(
    out: AdjointSensitivities, states: list[str], *, read_adjoint: bool
) -> pd.Series:
    """λ at an op's start: from the adjoint backend, else the gradient w.r.t. the states."""
    if read_adjoint and out.adjoint is not None:
        adjoint = out.adjoint
        row = adjoint.iloc[int(np.argmin(adjoint.index.to_numpy(dtype=float)))]
        return row.reindex(states).astype(float).fillna(0.0)
    if missing := [k for k in states if k not in out.gradient.index]:
        msg = f"The {out.method} pullback gives no λ at the op's start for {missing}"
        raise _VjpFailed(ValueError(msg))
    return out.gradient.loc[states].astype(float)


def _theta(out: AdjointSensitivities, states: list[str], after: OpVjp) -> pd.Series:
    """The op's in-force parameter cotangents added onto `after.theta`."""
    own = out.gradient.drop(states, errors="ignore").astype(float)
    return after.theta.add(own, fill_value=0.0)


def _integrate_vjp(
    record: OpRecord, cotangents: pd.DataFrame | None, after: OpVjp
) -> OpVjp:
    """VJP of an `IntegrateTo`: the recorded per-backend pullback.

    The final-state cotangent `after.lam` is added onto the op's last output
    row; λ at the op's start is read directly from the backend
    (`AdjointSensitivities.adjoint` at t0: free for the discrete tape, the
    continuous adjoint reads λ(t0) instead of N_x all-zero quadratures, as
    CVODES / SciMLSensitivity return du0 = λ(t0)). Only where a backend can't
    expose λ0 (`forward` pullbacks) the record's pullback is w.r.t. θ and all
    states. The θ-gradient is w.r.t. the parameter values in force during
    the op. `cotangents` are rows at the record's output points, in order.
    """
    pullback = record.pullback
    assert pullback is not None  # noqa: S101
    simulated = pullback.simulated
    assert isinstance(simulated, pd.DataFrame)  # noqa: S101
    w = pd.DataFrame(0.0, index=simulated.index, columns=simulated.columns)
    if cotangents is not None:
        values = cotangents.reindex(columns=simulated.columns).fillna(0.0)
        w.iloc[:, :] = values.to_numpy(dtype=float)
    states = list(record.before.variables)
    lam = after.lam.reindex(states).fillna(0.0)
    w.loc[w.index[-1], states] += lam.to_numpy(dtype=float)
    out = _unwrap(pullback(w))
    adjoint = out.method in ("discrete_adjoint", "continuous_adjoint")
    lam_start = _start(out, states, read_adjoint=adjoint)
    theta = _theta(out, states, after)
    if record.shift is not None:
        # moving boundaries (`_switch_times`): transposed S -= f dτ_start,
        # S += f dτ_end of `ForwardCarrier`
        d_start, f_start, d_end, f_end = record.shift
        at_end = float(lam.to_numpy(dtype=float) @ f_end.reindex(states).to_numpy())
        at_start = float(
            lam_start.to_numpy(dtype=float) @ f_start.reindex(states).to_numpy()
        )
        moved = pd.Series(
            {
                k: at_end * d_end.get(k, 0.0) - at_start * d_start.get(k, 0.0)
                for k in {*d_start, *d_end}
            },
            dtype=float,
        )
        theta = theta.add(moved, fill_value=0.0)
    offset = after.offset
    if record.rates is not None and cotangents is not None:
        # the rows are at fixed output times of a run whose start moves:
        # transposed -(d row / dt) dO of `ForwardCarrier._record`, on the rows'
        # own cotangents (`after.lam` is the state's at the run's end)
        rates = record.rates
        own = (
            cotangents.reindex(columns=rates.columns).fillna(0.0).to_numpy(dtype=float)
        )
        # (a rate no row weights may be infinite, e.g. of sqrt(time) at 0)
        offset -= float((own[own != 0] * rates.to_numpy(dtype=float)[own != 0]).sum())
        if not np.isfinite(offset):
            msg = "a weighted value's time derivative isn't finite, and its time moves"
            raise _VjpFailed(ValueError(msg))
    return OpVjp(lam_start, theta, offset)


def _set_values_vjp(record: OpRecord, after: OpVjp) -> OpVjp:
    """VJP of a `SetValues` with values e over (θ, x).

    λ_in = (∂e/∂x)ᵀ λ_set + λ_untouched, where "untouched" excludes the set
    coordinates; θ-grad += (∂e/∂θ)ᵀ λ_set (`analysis._model.value_gradient`),
    and set parameters pass their in-force cotangent on to the names their
    expressions read (#288 Phase 3a). `initialise=True` runs the initial
    assignments at the new parameters: the untouched variables' cotangent
    reaches the parameters through d x0 / d p first (`record.factors` for
    the names not set, `record.set_factors` for the set ones, whose share
    then passes on through their expressions like their in-force
    cotangent). The cotangent the expressions put on the state before the op
    reaches wrt through d x0 / d wrt at the parameters before the op
    (`record.factors_before`, or `record.factors` where they are the same):
    they read it as the initial values there (as `ForwardCarrier`), so
    nothing is counted twice.
    """
    from mxlpy.analysis._ops import SetValues  # noqa: PLC0415

    op = record.op
    assert isinstance(op, SetValues)  # noqa: S101
    variables = list(record.after.variables)
    lam: dict[str, float] = after.lam.reindex(variables).fillna(0.0).to_dict()
    theta: dict[str, float] = after.theta.to_dict()
    set_variables = {k for k in record.jacobian if k in record.after.variables}
    set_parameters = [k for k in record.jacobian if k not in record.after.variables]
    lam_out = {k: 0.0 if k in set_variables else v for k, v in lam.items()}
    if op.initialise:
        # x0 = x0(p_new): the untouched variables' cotangent onto p_new
        assert record.factors is not None  # noqa: S101
        untouched = pd.Series(lam_out, dtype=float)
        for f in (
            record.factors.drop(columns=set_parameters, errors="ignore"),
            record.set_factors,
        ):
            if f is None or f.empty:
                continue
            mu = f.T @ untouched.reindex(f.index).fillna(0.0)
            for k, v in mu.items():
                theta[str(k)] = theta.get(str(k), 0.0) + float(v)
        lam_out = dict.fromkeys(lam_out, 0.0)
    theta_out = {k: v for k, v in theta.items() if k not in set_parameters}
    for name, (dp, dx) in record.jacobian.items():
        weight = lam[name] if name in set_variables else theta.get(name, 0.0)
        if weight == 0:
            continue
        for k, g in dp.items():
            theta_out[k] = theta_out.get(k, 0.0) + weight * g
        for k, g in dx.items():
            lam_out[k] = lam_out.get(k, 0.0) + weight * g
    lam_in = pd.Series(lam_out, dtype=float)
    theta_in = pd.Series(theta_out, dtype=float)
    if op.initialise:
        factors = (
            record.factors if record.factors_before is None else record.factors_before
        )
        assert factors is not None  # noqa: S101
        through = factors.reindex(lam_in.index).fillna(0.0)
        initial = pd.Series(
            through.to_numpy(dtype=float).T @ lam_in.to_numpy(dtype=float),
            index=through.columns,
        )
        theta_in = theta_in.add(initial, fill_value=0.0)
        lam_in = pd.Series(0.0, index=list(record.before.variables))
    else:
        lam_in = lam_in.reindex(list(record.before.variables)).fillna(0.0)
    return OpVjp(lam_in, theta_in, after.offset)


def _steady_state_vjp(
    record: OpRecord, cotangents: pd.DataFrame | None, after: OpVjp
) -> OpVjp:
    """VJP of a `ToSteadyState`: the transposed implicit function theorem.

    One transposed solve per tree with the conserved totals of the incoming
    state (λ at the op's start is the gradient w.r.t. the totals). A singular
    Jacobian or failed steady state is a condition failure (a Result error),
    as today, no finite differences. The gradient is exact only at a
    converged fixed point.
    """
    pullback = record.pullback
    assert pullback is not None  # noqa: S101
    simulated = pullback.simulated
    assert isinstance(simulated, pd.Series)  # noqa: S101
    final = after.lam.reindex(simulated.index).fillna(0.0)
    if cotangents is not None:
        final = final + cotangents.iloc[-1].reindex(simulated.index).fillna(0.0)
    states = list(record.before.variables)
    out = _unwrap(pullback(final))
    return OpVjp(
        _start(out, states, read_adjoint=False),
        _theta(out, states, after),
        after.offset,
    )


def _op_vjp(
    record: OpRecord,
    cotangents: pd.DataFrame | None,
    after: OpVjp,
    stack: list[pd.Series] | None = None,
) -> OpVjp:
    """VJP of one recorded op (cotangents at its output points + `after` → its start).

    `Push` / `Pop` / `Restart` / `Emit` / `Discard` have no derivative effect
    beyond which parameter values apply (a `Pop` hands the cotangents of the
    restored values back to the matching `Push`, through `stack`) and where
    cotangents are placed (an `Emit` turns a leaf's cotangent rows into the
    op's points, and passes its moving run end the output offset's
    cotangent). An `Edit` keeps the cotangents of the variables both
    structures have; an `EmitState` adds its row's cotangent to λ.
    """
    # analysis (scipy via its expressions) loads lazily, as `import mxlpy` must stay light
    from mxlpy.analysis._ops import (  # noqa: PLC0415
        Edit,
        Emit,
        EmitState,
        IntegrateTo,
        Pop,
        Push,
        SetValues,
        ToSteadyState,
    )

    match record.op:
        case Emit() if record.moved and after.offset != 0:
            moved = {k: after.offset * v for k, v in record.moved.items()}
            theta = after.theta.add(pd.Series(moved, dtype=float), fill_value=0.0)
            return replace(after, theta=theta)
        case SetValues():
            return _set_values_vjp(record, after)
        case ToSteadyState():
            return _steady_state_vjp(record, cotangents, after)
        case IntegrateTo():
            return _integrate_vjp(record, cotangents, after)
        case Pop():
            if stack is None:
                msg = "A Pop needs the backward stack"
                raise ValueError(msg)
            stack.append(after.theta)
            return replace(after, theta=pd.Series(dtype=float))
        case Push():
            if stack is None:
                msg = "A Push needs the backward stack"
                raise ValueError(msg)
            theta = after.theta.add(stack.pop(), fill_value=0.0)
            return replace(after, theta=theta)
        case Edit():
            states = list(record.before.variables)
            # a clamped variable is a parameter afterwards: its value there
            # isn't the initial value gradients call by this name
            clamped = [k for k in states if k not in record.after.variables]
            return replace(
                after,
                lam=after.lam.reindex(states).fillna(0.0),
                theta=after.theta.drop(clamped, errors="ignore"),
            )
        case EmitState() if cotangents is not None:
            row = cotangents.iloc[-1]
            if bad := [
                c for c in row.index if c not in record.before.variables and row[c]
            ]:
                msg = f"Cotangents of a pure prefix only weight variables, not {bad}"
                raise _VjpFailed(ValueError(msg))
            lam = after.lam.add(
                row.reindex(list(record.before.variables)).fillna(0.0), fill_value=0.0
            )
            return replace(after, lam=lam)
        case _:
            return after


###############################################################################
# Tree pullback
###############################################################################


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
    reported
        The name the node was requested by, None for a prefix lowered for
        its continuations only

    """

    node: TreeNode
    records: list[OpRecord]
    children: list[_RecordedTree] = field(default_factory=list)
    reported: str | None = None


def _steady(tree: _RecordedTree) -> bool:
    return tree.node.scenario.steady_state


def _runs(tree: _RecordedTree) -> list[tuple[int, list[int]]]:
    """Every `Emit` / `EmitState` record with the output records of its run."""
    from mxlpy.analysis._ops import (  # noqa: PLC0415
        Discard,
        Emit,
        EmitState,
        IntegrateTo,
        Restart,
        ToSteadyState,
    )

    out: list[tuple[int, list[int]]] = []
    run: list[int] = []
    for i, r in enumerate(tree.records):
        match r.op:
            case Restart() | Discard():
                run = []
            case IntegrateTo() | ToSteadyState():
                run.append(i)
            case Emit():
                out.append((i, run))
                run = []
            case EmitState():
                out.append((i, []))
    return out


def _close(a: Array, b: float) -> Any:
    return np.abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _leaf_cotangents(
    tree: _RecordedTree, cotangents: Mapping[str, pd.DataFrame | pd.Series]
) -> dict[int, pd.DataFrame]:
    """Cotangents per output op (record index), from those of the leaves' outputs.

    Output times are shifted back by each run's offset onto its own clock;
    rows on a step's end belong to that step (left limit): every row goes
    to the first output point (in op order) at its time.
    """
    from mxlpy.analysis._ops import Emit  # noqa: PLC0415

    name = tree.reported
    if name is None or name not in cotangents:
        return {}
    given = cotangents[name]
    if isinstance(given, pd.Series):
        given = given.to_frame().T
        given.index = pd.Index([np.nan])
    frame = given.astype(float).fillna(0.0)
    rows = frame.index.to_numpy(dtype=float)
    left = np.ones(len(rows), dtype=bool)
    out: dict[int, pd.DataFrame] = {}
    for emit, run in _runs(tree):
        record = tree.records[emit]
        offset = record.before.offset
        targets = run if isinstance(record.op, Emit) else [emit]
        for i in targets:
            times = (
                (np.asarray(tree.records[i].times, dtype=float) + offset)
                if isinstance(record.op, Emit)
                else np.array([offset])
            )
            points = np.zeros((len(times), len(frame.columns)))
            hit = False
            for j, t in enumerate(times):
                at = left & (np.isnan(rows) | _close(rows, float(t)))
                if at.any():
                    points[j] = frame.to_numpy(dtype=float)[at].sum(axis=0)
                    left &= ~at
                    hit = True
            if hit:
                out[i] = pd.DataFrame(points, columns=frame.columns)
    if left.any():
        msg = f"Cotangent time points {list(rows[left])} of {name!r} weren't simulated"
        raise ValueError(msg)
    return out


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
    final = tree.records[-1].after if tree.records else None
    carry = OpVjp(
        pd.Series(0.0, index=list(final.variables) if final else [], dtype=float),
        pd.Series(dtype=float),
    )
    for end in ends:
        carry = carry + end
    stack: list[pd.Series] = []
    for i in reversed(range(len(tree.records))):
        carry = _op_vjp(tree.records[i], points.get(i), carry, stack)
    return carry


def _node_values(tree: _RecordedTree, columns: list[str]) -> pd.DataFrame | pd.Series:
    """A reported node's output on the output clock, as `Executor` emits it."""
    from mxlpy.analysis._ops import Emit  # noqa: PLC0415

    frames: list[pd.DataFrame] = []
    for emit, run in _runs(tree):
        record = tree.records[emit]
        op = record.op
        offset = record.before.offset
        if not isinstance(op, Emit):
            row = pd.DataFrame([dict(record.before.variables)], index=[offset])
            frames.append(row.reindex(columns=[c for c in columns if c in row]))
            continue
        parts = []
        for i in run:
            pullback = tree.records[i].pullback
            assert pullback is not None  # noqa: S101
            sim = pullback.simulated
            df = sim.to_frame().T if isinstance(sim, pd.Series) else sim.copy()
            df.index = pd.Index(tree.records[i].times, dtype=float)
            parts.append(df[columns])
        df = pd.concat(parts)
        df = df.loc[~df.index.duplicated(keep="first")]
        if op.keep is not None:
            times = df.index.to_numpy(dtype=float)
            df = df.iloc[[int(np.argmin(np.abs(times - k))) for k in op.keep]]
            df.index = pd.Index(op.keep, dtype=float)
        df.index = df.index + offset
        frames.append(df if op.first or not frames else df.iloc[1:])
    out = pd.concat(frames)
    if _steady(tree):
        return out.iloc[-1].rename(None)
    return out


###############################################################################
# Public API
###############################################################################


def _check_cotangents(
    simulated: Mapping[str, pd.DataFrame | pd.Series],
    cotangents: Mapping[str, pd.DataFrame | pd.Series],
) -> None:
    if unknown := sorted(set(cotangents) - set(simulated)):
        msg = f"Unknown scenarios {unknown}, choose from {sorted(simulated)}"
        raise ValueError(msg)
    for name, w in cotangents.items():
        sim = simulated[name]
        if isinstance(sim, pd.Series):
            if not isinstance(w, pd.Series):
                msg = f"Cotangents of the steady state {name!r} are a Series"
                raise TypeError(msg)
            if unknown := [c for c in w.index if c not in sim.index]:
                msg = f"Unknown cotangent entries {unknown} of {name!r}"
                raise ValueError(msg)
            continue
        if not isinstance(w, pd.DataFrame):
            msg = f"Cotangents of the time course {name!r} are a DataFrame"
            raise TypeError(msg)
        if unknown := [c for c in w.columns if c not in sim.columns]:
            msg = f"Unknown cotangent columns {unknown} of {name!r}, choose from {list(sim.columns)}"
            raise ValueError(msg)
        rows = sim.index.to_numpy(dtype=float)
        if missing := [t for t in w.index if not _close(rows, float(t)).any()]:
            msg = f"Cotangent time points {missing} of {name!r} weren't simulated"
            raise ValueError(msg)


def _as_frame(values: pd.DataFrame | pd.Series) -> pd.DataFrame:
    return values.to_frame().T if isinstance(values, pd.Series) else values


def _weighted_sum(w: pd.DataFrame | pd.Series, d: pd.DataFrame | pd.Series) -> float:
    """sum(w * d), every row of a time course's `w` on the first of `d` at its time."""
    given, frame = _as_frame(w), _as_frame(d)
    at = [0] * len(given)
    if isinstance(w, pd.DataFrame):
        times = frame.index.to_numpy(dtype=float)
        at = [int(np.argmax(_close(times, float(t)))) for t in w.index]
    weights = given.fillna(0.0).to_numpy(dtype=float)
    values = frame.reindex(columns=given.columns).to_numpy(dtype=float)[at]
    # values weighted 0 may be missing (a column only some stages have)
    return float((weights[weights != 0] * values[weights != 0]).sum())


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
        `discrete_adjoint`, `continuous_adjoint`, `forward` (per-op forward
        sensitivities) or `finite_difference` (whole-tree, models with
        events)

    """

    simulated: dict[str, pd.DataFrame | pd.Series]
    wrt: list[str]
    method: _Method
    _trees: list[_RecordedTree] = field(default_factory=list, repr=False)
    # finite differences: d simulated[s] / d wrt[j]
    _derivatives: dict[str, dict[str, pd.DataFrame | pd.Series]] = field(
        default_factory=dict, repr=False
    )
    # the taped C run (`_native_tree`), in place of `_trees`
    _native: NativeTree | None = field(default=None, repr=False)

    def __call__(
        self, cotangents: Mapping[str, pd.DataFrame | pd.Series]
    ) -> Result[AdjointSensitivities]:
        """Gradient of the weighted sum over all scenarios.

        `AdjointSensitivities.simulated` concatenates the scenarios' values
        (keys: scenario names), `adjoint` is λ at the roots' start.
        Cotangents are NaN or missing where they weight nothing.
        """
        _check_cotangents(self.simulated, cotangents)
        simulated = pd.concat(
            {k: _as_frame(v) for k, v in self.simulated.items()}, names=["scenario"]
        )
        if self.method == "finite_difference":
            gradient = pd.Series(0.0, index=self.wrt)
            for name, w in cotangents.items():
                for k in self.wrt:
                    gradient[k] += _weighted_sum(w, self._derivatives[name][k])
            return Result(
                AdjointSensitivities(
                    simulated=simulated, gradient=gradient, method=self.method
                )
            )
        try:
            vjps = (
                [self._native.vjp(cotangents)]
                if self._native is not None
                else [_tree_pullback(tree, cotangents) for tree in self._trees]
            )
        except _VjpFailed as e:
            return Result(e.cause)
        total = vjps[0]
        for v in vjps[1:]:
            total = total + v
        gradient = total.theta.reindex(self.wrt).fillna(0.0).astype(float)
        # initial values of roots without an `initialise` (given y0)
        gradient = gradient.add(total.lam.reindex(self.wrt).fillna(0.0), fill_value=0.0)
        return Result(
            AdjointSensitivities(
                simulated=simulated,
                gradient=gradient,
                method=self.method,
                adjoint=total.lam.to_frame().T.set_axis([0.0]),
            )
        )

    def leaf(self, scenario: str) -> Pullback:
        """The pullback of one scenario's values: cotangents only on that leaf.

        For consumers of a single `Pullback` (e.g. one fit condition).
        """
        simulated = self.simulated[scenario]

        def backward(
            cotangents: pd.DataFrame | pd.Series,
        ) -> Result[AdjointSensitivities]:
            res = self({scenario: cotangents})
            if isinstance(out := res.value, Exception):
                return res
            return Result(replace(out, simulated=simulated))

        return Pullback(
            simulated=simulated,
            wrt=list(self.wrt),
            method=self.method,
            _backward=backward,
        )


class EventsUnsupported(ValueError):
    """Adjoints of a model with events only run in mxl-solvers' C executor."""


def _native_pullback(
    model: DynamicModel,
    roots: list[TreeNode],
    reported: Mapping[int, str],
    wrt: list[str],
    columns: list[str],
    *,
    integrator: IntegratorType,
    displacement: float,
    tolerance: float = 1e-6,
    rel_norm: bool = False,
    y0: dict[str, float] | None = None,
) -> ScenarioPullback | None:
    """The tree's discrete adjoint in mxl-solvers' C executor, None for the per-op path.

    `_native_tree.native_tree`: one taped C call; a tree it can't run
    (logged at debug level) runs op by op in Python. That path has no events:
    a model with events raises `EventsUnsupported` instead, or
    `TapedRunFailed` if a simulation failed.
    """
    from mxlpy.adjoint_sensitivities import _native_tree  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import NativeUnsupported  # noqa: PLC0415

    try:
        tree = _native_tree.native_tree(
            model,
            roots,
            reported,
            wrt,
            columns,
            integrator=integrator,
            displacement=displacement,
            tolerance=tolerance,
            rel_norm=rel_norm,
            y0=y0,
        )
    except NativeUnsupported as e:
        if model_events(model):
            if isinstance(e, _native_tree.TapedRunFailed):
                raise
            msg = f"No adjoint sensitivities through the model's events: {e}"
            raise EventsUnsupported(msg) from e
        _LOGGER.debug("The adjoint runs op by op in Python: %s", e)
        return None
    return ScenarioPullback(
        simulated=tree.simulated,
        wrt=list(wrt),
        method="discrete_adjoint",
        _native=tree,
    )


def _event_run_pullback(
    model: DynamicModel,
    scenario: Scenario,
    ops: list[Op],
    wrt: list[str],
    columns: list[str],
    *,
    y0: dict[str, float] | None,
    integrator: IntegratorType,
    displacement: float,
    tolerance: float = 1e-6,
    rel_norm: bool = False,
) -> Result[Pullback]:
    """Discrete adjoint of one run (`ops`, ending in an `Emit`) of a model with events."""
    from mxlpy.adjoint_sensitivities._native_tree import (  # noqa: PLC0415
        TapedRunFailed,
    )
    from mxlpy.analysis._ops import Restart, SetValues, TreeNode  # noqa: PLC0415

    head = [SetValues(initialise=True)] if y0 is None else []
    node = TreeNode(scenario, [*head, Restart(), *ops])
    try:
        native = _native_pullback(
            model,
            [node],
            {id(scenario): scenario.name},
            list(wrt),
            columns,
            integrator=integrator,
            displacement=displacement,
            tolerance=tolerance,
            rel_norm=rel_norm,
            y0=y0,
        )
    except TapedRunFailed as e:
        return Result(e)
    assert native is not None  # noqa: S101  (raises for models with events)
    return Result(native.leaf(scenario.name))


def _event_time_course_pullback(
    model: DynamicModel,
    times: Array,
    wrt: list[str],
    columns: list[str],
    *,
    y0: dict[str, float] | None,
    integrator: IntegratorType,
    displacement: float,
) -> Result[Pullback]:
    """Discrete adjoint of a time course of a model with events, over the op tree."""
    from mxlpy.analysis._ops import Emit, IntegrateTo  # noqa: PLC0415
    from mxlpy.analysis._spec import Scenario  # noqa: PLC0415

    at = tuple(float(t) for t in times)
    return _event_run_pullback(
        model,
        Scenario(name="time course"),
        [IntegrateTo(at[-1], t_eval=at), Emit("time course", at)],
        wrt,
        columns,
        y0=y0,
        integrator=integrator,
        displacement=displacement,
    )


def _event_steady_state_pullback(
    model: DynamicModel,
    wrt: list[str],
    columns: list[str],
    *,
    y0: dict[str, float] | None,
    integrator: IntegratorType,
    displacement: float,
    tolerance: float,
    rel_norm: bool,
) -> Result[Pullback]:
    """Adjoint of a steady state of a model with events; fails if one fires on the way."""
    from mxlpy.analysis._ops import Emit, ToSteadyState  # noqa: PLC0415
    from mxlpy.analysis._spec import Scenario  # noqa: PLC0415

    return _event_run_pullback(
        model,
        Scenario(name="steady state", simulate={"kind": "steadyState"}),
        [ToSteadyState(), Emit("steady state")],
        wrt,
        columns,
        y0=y0,
        integrator=integrator,
        displacement=displacement,
        tolerance=tolerance,
        rel_norm=rel_norm,
    )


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
    displacement: float = 1e-3,
) -> Result[Pullback]:
    """Generic adjoint of a protocol time course over its lowered ops (#288 Phase 2c).

    `_ops.protocol_ops` + `AdjointRecorder` + `_tree_pullback`, on `model`
    itself (its parameter values are restored); the protocol-path finite
    differences (`_core._protocol_finite_difference`) stay only for models
    with events outside `Native`. Every step is a fresh IVP from the previous step's end, so
    the gradient is that of this split computation. Raises `TimeDependent`
    for models reading time (their steps don't start at t = 0), which
    `_first_pullback` hands to the next method.
    """
    from mxlpy.analysis._ops import (  # noqa: PLC0415
        AdjointRecorder,
        Emit,
        Executor,
        Restart,
        ScenarioFailed,
        SetValues,
        TreeNode,
        protocol_ops,
    )
    from mxlpy.analysis._spec import Scenario  # noqa: PLC0415

    times = np.asarray(time_points, dtype=float)
    columns = list(model.get_variable_names()) if columns is None else list(columns)
    if model_events(model):
        ops = [*protocol_ops(protocol, times), Emit("protocol", tuple(times.tolist()))]
        return _event_run_pullback(
            model,
            Scenario(name="protocol"),
            ops,
            wrt,
            columns,
            y0=y0,
            integrator=integrator,
            displacement=displacement,
        )
    head = [SetValues(initialise=True)] if y0 is None else []
    node = TreeNode(
        Scenario(name="protocol"),
        [
            *head,
            Restart(),
            *protocol_ops(protocol, times),
            Emit("protocol", tuple(float(t) for t in times)),
        ],
    )
    if method == "discrete_adjoint" and (
        native := _native_pullback(
            model,
            [node],
            {id(node.scenario): "protocol"},
            list(wrt),
            columns,
            integrator=integrator,
            displacement=displacement,
            y0=y0,
        )
    ):
        return Result(native.leaf("protocol"))
    recorder = AdjointRecorder(
        wrt=list(wrt),
        method="continuous_adjoint" if method == "continuous_adjoint" else method,
        columns=columns,
        displacement=displacement,
    )
    executor = Executor(model, lambda _: integrator, carrier=recorder, in_place=True)
    restore = dict(model.get_parameter_values())
    start = executor.initial()
    if y0 is not None:
        start = replace(start, variables={**start.variables, **y0})
    try:
        executor.run(node, start, None, record=True)
    except ScenarioFailed as e:
        return Result(e.cause if isinstance(e.cause, Exception) else e)
    finally:
        current = model.get_parameter_values()
        model.update_parameters({k: v for k, v in restore.items() if current[k] != v})
    tree = _RecordedTree(node, list(recorder.records), reported="protocol")
    pullback = ScenarioPullback(
        simulated={"protocol": _node_values(tree, columns)},
        wrt=list(wrt),
        method=cast("_Method", method),
        _trees=[tree],
    )
    return Result(pullback.leaf("protocol"))


def _retimed_scenarios(
    scenarios: Mapping[str, Scenario], output_times: Mapping[str, ArrayLike | None]
) -> dict[str, Scenario]:
    """Scenarios recording at their output times; prefixes keep their identity.

    As fit conditions (`_conditions._retimed`): a retimed scenario is a new
    object continuing from the same prefix, so a scenario requested both
    retimed and as another's (unretimed) prefix runs as both. A chain of
    `stages` is retimed on its ops (`_lowered`).
    """
    from mxlpy.analysis._conditions import _retimed  # noqa: PLC0415

    if unknown := sorted(set(output_times) - set(scenarios)):
        msg = f"Output times of unknown scenarios {unknown}"
        raise ValueError(msg)
    out = {}
    for name, s in scenarios.items():
        times = output_times.get(name)
        if times is None:
            out[name] = s
        elif s.stages is not None:
            out[name] = replace(s)
        else:
            out[name] = _retimed(s, np.asarray(times, dtype=float))
    return out


def _relevant(model: DynamicModel, roots: list[TreeNode]) -> set[str]:
    """Parameters whose in-force cotangents the tree's expressions need."""
    from mxlpy.analysis import _expr  # noqa: PLC0415
    from mxlpy.analysis._model import Ids  # noqa: PLC0415
    from mxlpy.analysis._ops import SetValues  # noqa: PLC0415

    ids = Ids.of(model)
    out: set[str] = set()

    def visit(node: TreeNode) -> None:
        for op in node.ops:
            if not isinstance(op, SetValues):
                continue
            for k, v in [*op.parameters.items(), *op.variables.items()]:
                if isinstance(v, (int, float)):
                    continue
                refs = {
                    ids.name(n.removeprefix("param."))
                    for n in _expr.names(v)
                    if n.startswith("param.")
                }
                out.update(refs)
                if k in op.parameters:
                    out.add(ids.name(k))
        for child in node.children:
            visit(child)

    for root in roots:
        visit(root)
    return out


def _walk(
    executor: Any,
    roots: list[TreeNode],
    reported: Mapping[int, str],
    records: list[OpRecord],
) -> list[_RecordedTree]:
    from mxlpy.analysis._ops import AdjointRecorder  # noqa: PLC0415

    carrier = executor.carrier
    assert isinstance(carrier, AdjointRecorder)  # noqa: S101
    fresh = carrier.branch_state()

    def walk(node: TreeNode, cp: Any) -> _RecordedTree:
        start = len(records)
        end = executor.run(node, cp, None, record=True)
        tree = _RecordedTree(
            node, records[start:], reported=reported.get(id(node.scenario))
        )
        state = carrier.branch_state()
        children = []
        for child in node.children:
            carrier.resume(state)
            children.append(walk(child, end))
        tree.children = children
        return tree

    out = []
    for root in roots:
        carrier.resume(fresh)
        out.append(walk(root, executor.initial()))
    return out


def _tree_values(
    model: DynamicModel,
    roots: list[TreeNode],
    reported: Mapping[int, str],
    columns: list[str],
    *,
    integrator: IntegratorType,
    tolerance: float,
    rel_norm: bool,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Values of the reported scenarios with `NoDerivatives` (`Simulator` runs)."""
    from mxlpy.analysis._ops import Executor, NoDerivatives  # noqa: PLC0415

    executor = Executor(
        model,
        lambda _: integrator,
        carrier=NoDerivatives(tolerance=tolerance, rel_norm=rel_norm),
    )
    out: dict[str, pd.DataFrame | pd.Series] = {}

    def walk(node: TreeNode, cp: Any) -> None:
        frames: dict[str, list[pd.DataFrame]] = {}
        end = executor.run(node, cp, frames)
        if (name := reported.get(id(node.scenario))) is not None:
            df = pd.concat(frames[node.scenario.name])
            df = df[[c for c in columns if c in df.columns]]
            out[name] = df.iloc[-1].rename(None) if node.scenario.steady_state else df
        for child in node.children:
            walk(child, end)

    for root in roots:
        walk(root, executor.initial())
    return out


def _lowered(
    model: DynamicModel,
    scenarios: Mapping[str, Scenario],
    output_times: Mapping[str, ArrayLike | None],
    *,
    extend: bool = False,
) -> tuple[list[TreeNode], dict[int, str]]:
    """The op tree of `scenarios` at `model`'s values, and its reported nodes.

    Expression durations are evaluated (`bind_durations`) before retiming,
    as the output offsets they move retime the continuations. A chain of
    `stages` with output times also records its stages' starts and ends
    (`_conditions._at_stage_times`), which `_at_output_times` drops; `extend`: see there.
    """
    from mxlpy.analysis._conditions import _at_stage_times  # noqa: PLC0415
    from mxlpy.analysis._ops import lower  # noqa: PLC0415
    from mxlpy.analysis._switch_times import bind_durations  # noqa: PLC0415

    requested = _retimed_scenarios(bind_durations(scenarios, model), output_times)
    roots = lower(requested)
    reported = {id(s): name for name, s in requested.items()}

    def retime(node: TreeNode) -> None:
        name = reported.get(id(node.scenario))
        times = None if name is None else output_times.get(name)
        if times is not None and node.scenario.stages is not None:
            at = np.asarray(times, dtype=float)
            node.ops = _at_stage_times(node.scenario, node.ops, at, extend=extend)
        for child in node.children:
            retime(child)

    for root in roots:
        retime(root)
    return roots, reported


def _resolved(
    integrator: IntegratorType, model: DynamicModel, roots: list[TreeNode]
) -> IntegratorType:
    """`resolve_integrator` for every model structure the trees run."""
    from mxlpy.analysis._native_tree import _tree_structures  # noqa: PLC0415
    from mxlpy.analysis._ops import Executor  # noqa: PLC0415

    executor = Executor(model, lambda _: integrator)
    structures = {s for root in roots for s in _tree_structures(root)}
    return resolve_integrator(
        integrator, *(executor.model_for(s) for s in sorted(structures))
    )


def _at_output_times(
    simulated: Mapping[str, pd.DataFrame | pd.Series],
    scenarios: Mapping[str, Scenario],
    output_times: Mapping[str, ArrayLike | None],
) -> dict[str, pd.DataFrame | pd.Series]:
    """`simulated`, a chain of `stages` at its output times only (as fit conditions)."""
    out = dict(simulated)
    for name, values in simulated.items():
        times = output_times.get(name)
        if times is None or scenarios[name].stages is None:
            continue
        rows = values.index.to_numpy(dtype=float)
        out[name] = values.loc[_select_times(rows, np.asarray(times, dtype=float))]
    return out


def _tree_finite_difference(
    model: DynamicModel,
    scenarios: Mapping[str, Scenario],
    output_times: Mapping[str, ArrayLike | None],
    wrt: list[str],
    columns: list[str],
    *,
    integrator: IntegratorType,
    displacement: float,
    tolerance: float,
    rel_norm: bool,
) -> ScenarioPullback:
    """Whole-tree central differences (models with events, time-dependent ops).

    Lowered again per perturbed model, as durations may read the names. At an
    output time exactly on a moving boundary inside a scenario the difference
    mixes both sides.
    """
    from copy import deepcopy  # noqa: PLC0415

    def values(
        m: DynamicModel, *, extend: bool = False
    ) -> dict[str, pd.DataFrame | pd.Series]:
        roots, reported = _lowered(m, scenarios, output_times, extend=extend)
        out = _tree_values(
            m,
            roots,
            reported,
            columns,
            integrator=integrator,
            tolerance=tolerance,
            rel_norm=rel_norm,
        )
        return _at_output_times(out, scenarios, output_times)

    simulated = values(model)
    derivatives: dict[str, dict[str, pd.DataFrame | pd.Series]] = {
        name: {} for name in simulated
    }
    states = set(model.get_variable_names())
    parameters = model.get_addressable_values()
    initial = model.get_initial_conditions()
    for k in wrt:
        base = float(initial[k] if k in states else parameters[k])
        h = displacement * abs(base) if base != 0 else displacement
        shifted = []
        for sign in (1.0, -1.0):
            m = deepcopy(model)
            if k in states:
                m.update_variables({k: base + sign * h})
            else:
                m.update_addressable({k: base + sign * h})
            # (a perturbed chain of stages may end before a requested time)
            shifted.append(values(m, extend=True))
        for name, values_0 in simulated.items():
            up, down = shifted[0][name], shifted[1][name]
            if output_times.get(name) is not None and isinstance(up, pd.DataFrame):
                # the same times up to the rounding of a moving output offset
                up, down = (
                    df.set_axis(values_0.index, axis=0)
                    for df in (up, cast(pd.DataFrame, down))
                )
            derivatives[name][k] = (up - down) / (2 * h)
    return ScenarioPullback(
        simulated=simulated,
        wrt=list(wrt),
        method="finite_difference",
        _derivatives=derivatives,
    )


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

    Every op is a fresh IVP from the state the previous one handed on, so
    with `discrete_adjoint` the gradient is exact for `simulated` as split
    into ops. Ops of a model whose right-hand side reads `time` that don't
    start at their run's t = 0 (protocol steps) fall back to whole-tree
    finite differences, with a warning (once). A failed scenario is an
    error, `allowFailure` included.

    Parameters
    ----------
    model
        Model the scenarios run on
    scenarios
        Scenarios by name; `from` prefixes not listed run too, unreported
    output_times
        Output times per scenario (None: the scenario's own recorded times,
        or its steady state). Those of a chain of `stages` are over all its
        stages; a stage's end belongs to it, not to the next stage
    wrt
        Parameters and variables (for their initial values) to differentiate
        w.r.t.
    columns
        Values cotangents may weight, all variables if None
    integrator
        Integrator, defaults to the default integrator. With `Native`, adjoints
        are discrete and run in compiled code
    method
        `auto` = `uses_adjoint(model, len(wrt), integrator, protocol=True)`
        (Native → discrete adjoint, else from `PROTOCOL_ADJOINT_THRESHOLD`
        parameters on, as the adjoint runs per op like a protocol's; fits
        decide the same way, LM / Jacobian fits keep forward sensitivities);
        models with events run with `Native` only, else (or where one has no
        derivative) with whole-tree finite differences and a warning (once);
        `forward` raises for them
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
    columns = list(model.get_variable_names()) if columns is None else list(columns)
    _check_names(model, wrt)
    _check_columns(model, columns)
    # expression durations at the model's values (#288 Phase 3b)
    roots, reported = _lowered(model, scenarios, output_times)
    integrator = _resolved(integrator or DefaultIntegrator, model, roots)
    events = bool(model_events(model))
    if events and method == "forward":
        # each op would start its events afresh
        msg = (
            "Forward sensitivities of scenarios don't support models with events, "
            "use method='finite_difference'"
        )
        raise ValueError(msg)
    candidates: Sequence[_Method] = (
        ["finite_difference"]
        if events and method == "auto" and not _discrete.supports(integrator)
        else _candidates(method, model, len(wrt), integrator, protocol=True)
    )
    if events and method == "auto" and candidates[0] == "finite_difference":
        _warn_once("Using finite-difference sensitivities, as the model has events")
    from mxlpy.adjoint_sensitivities._native_tree import (  # noqa: PLC0415
        TapedRunFailed,
    )
    from mxlpy.analysis._ops import (  # noqa: PLC0415
        AdjointRecorder,
        Executor,
        ScenarioFailed,
        TimeDependent,
    )

    first = candidates[0]

    def finite_difference() -> Result[ScenarioPullback]:
        try:
            return Result(
                _tree_finite_difference(
                    model,
                    scenarios,
                    output_times,
                    wrt,
                    columns,
                    integrator=integrator,
                    displacement=displacement,
                    tolerance=tolerance,
                    rel_norm=rel_norm,
                )
            )
        except ScenarioFailed as e:
            return Result(e.cause if isinstance(e.cause, Exception) else e)

    if first == "finite_difference":
        return finite_difference()
    native = None
    if first == "discrete_adjoint":
        try:
            native = _native_pullback(
                model,
                roots,
                reported,
                wrt,
                columns,
                integrator=integrator,
                displacement=displacement,
                tolerance=tolerance,
                rel_norm=rel_norm,
            )
        except TapedRunFailed as e:
            if method != "auto":
                return Result(e)
            _warn_once(f"Using finite-difference sensitivities, as {e}")
            return finite_difference()
        except EventsUnsupported as e:
            if method != "auto":
                raise
            _warn_once(f"Using finite-difference sensitivities: {e}")
            return finite_difference()
    if native is not None:
        return Result(
            replace(
                native,
                simulated=_at_output_times(native.simulated, scenarios, output_times),
            )
        )
    per_op = {
        "discrete_adjoint": "discrete_adjoint"
        if method == "discrete_adjoint"
        else "adjoint",
        "continuous_adjoint": "continuous_adjoint",
    }.get(first, "forward")
    recorder = AdjointRecorder(
        wrt=list(wrt),
        method=per_op,
        columns=columns,
        relevant=_relevant(model, roots),
        displacement=displacement,
        tolerance=tolerance,
        rel_norm=rel_norm,
    )
    executor = Executor(model, lambda _: integrator, carrier=recorder)
    try:
        trees = _walk(executor, roots, reported, recorder.records)
    except TimeDependent:
        _warn_once(
            "Using finite-difference sensitivities, as the model reads time in "
            "ops that don't start at t = 0"
        )
        return finite_difference()
    except ScenarioFailed as e:
        return Result(e.cause if isinstance(e.cause, Exception) else e)

    simulated: dict[str, pd.DataFrame | pd.Series] = {}

    def collect(tree: _RecordedTree) -> None:
        if tree.reported is not None:
            simulated[tree.reported] = _node_values(tree, columns)
        for child in tree.children:
            collect(child)

    for tree in trees:
        collect(tree)
    return Result(
        ScenarioPullback(
            simulated=_at_output_times(simulated, scenarios, output_times),
            wrt=list(wrt),
            method=first,
            _trees=trees,
        )
    )
