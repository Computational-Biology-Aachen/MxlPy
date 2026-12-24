# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The op tree scenarios lower to, and the Python executor running it.

Not a public format: the contract is `run(ops, checkpoint) -> (results,
checkpoint)`. A run (`Restart` ... `Emit` / `Discard`) integrates on its own
clock from 0; recorded output is shifted by the checkpoint's `offset`, which
moves on to the run's last output time (mxl-schemas ADR 0016). Branches only
happen between runs, so a checkpoint never holds anything of an integrator.

Ops are executed through `Simulator`, one per run, with the same calls the
notebooks exported from analyses make, so results equal them exactly.

`Executor` is the only op semantics (#288 Phase 2a): a pluggable
`DerivativeCarrier` (none / forward sensitivities / adjoint recording) rides
along the ops, fit conditions run on it (`_conditions`), and adjoints are a
transform over the recorded ops (`adjoint_sensitivities._tree`).
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import pandas as pd

from mxlpy.analysis._model import (
    Ids,
    apply_edits,
    evaluate_value,
    ieee_copy,
    parameter_values,
    value_gradient,
)
from mxlpy.integrators._events import event_parameters, model_events
from mxlpy.simulation import Simulation
from mxlpy.simulator import Simulator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping
    from contextlib import AbstractContextManager

    from mxlpy.adjoint_sensitivities import Pullback
    from mxlpy.analysis._spec import Node, Scenario, Value
    from mxlpy.forward_sensitivities import ForwardSensitivities
    from mxlpy.forward_sensitivities._core import _Setup
    from mxlpy.integrators.abstract import IntegratorType
    from mxlpy.types import Array, DynamicModel

__all__ = [
    "AdjointRecorder",
    "Checkpoint",
    "DerivativeCarrier",
    "DerivativeMode",
    "Discard",
    "Edit",
    "Emit",
    "EmitState",
    "Executor",
    "ForwardCarrier",
    "IntegrateTo",
    "NoDerivatives",
    "Op",
    "OpRecord",
    "Pop",
    "Push",
    "Restart",
    "ScenarioFailed",
    "SetValues",
    "TimeDependent",
    "ToSteadyState",
    "TreeNode",
    "lower",
    "protocol_ops",
    "reads_time",
]

_LOGGER = logging.getLogger(__name__)

type Structure = tuple[str, ...]
"""The edits applied to the base model, each as canonical JSON."""


###############################################################################
# Ops
###############################################################################


@dataclass(frozen=True)
class SetValues:
    """Set parameters, then variables (absolute values).

    Expressions resolve `param.` / `init.` against the incoming checkpoint.
    With `initialise`, the variables are first reset to the model's initial
    values under the new parameters (a scenario's root).
    """

    parameters: Mapping[str, Value] = field(default_factory=dict)
    variables: Mapping[str, Value] = field(default_factory=dict)
    initialise: bool = False


@dataclass(frozen=True)
class Edit:
    """Switch to the base model with these edits applied."""

    structure: Structure


@dataclass(frozen=True)
class Restart:
    """Start a run: its clock starts at 0."""


@dataclass(frozen=True)
class IntegrateTo:
    """Integrate to `t_end` on the run's clock (`steps` samples or at `t_eval`).

    `start` / `end`: the op's start and end on the run's clock as
    expressions, if they move with expression durations (#288 Phase 3b,
    `_switch_times`); the derivative carriers add the switch-time terms.
    """

    t_end: float
    steps: int | None = None
    t_eval: tuple[float, ...] | None = None
    start: Value | None = field(default=None, compare=False)
    end: Value | None = field(default=None, compare=False)


@dataclass(frozen=True)
class ToSteadyState:
    """Integrate to a steady state; the clock doesn't move."""

    tolerance: float | None = None


@dataclass(frozen=True)
class Push:
    """Remember the parameter values (for a `pre` run's `set`)."""


@dataclass(frozen=True)
class Pop:
    """Restore the parameter values remembered by the matching `Push`."""


@dataclass(frozen=True)
class Emit:
    """End a recorded run: append its output (at `keep`, if given) to `scenario`."""

    scenario: str
    keep: tuple[float, ...] | None = None
    first: bool = True


@dataclass(frozen=True)
class EmitState:
    """Record the current state as one row of `scenario` (a pure prefix)."""

    scenario: str


@dataclass(frozen=True)
class Discard:
    """End an unrecorded run, handing on its final state."""


type Op = (
    SetValues | Edit | Restart | IntegrateTo | ToSteadyState | Push | Pop | Emit
    | EmitState | Discard
)  # fmt: skip


@dataclass
class TreeNode:
    """One scenario's ops; its children continue from its final checkpoint."""

    scenario: Scenario
    ops: list[Op]
    children: list[TreeNode] = field(default_factory=list)


@dataclass(frozen=True)
class Checkpoint:
    """Everything a run hands on: no integrator state.

    Attributes
    ----------
    offset
        Time recorded output is shifted by
    variables
        State, by model name
    parameters
        Parameter values, by model name
    structure
        Edits applied to the base model
    stack
        Parameter values saved by `Push`

    """

    offset: float
    variables: Mapping[str, float]
    parameters: Mapping[str, float]
    structure: Structure = ()
    stack: tuple[Mapping[str, float], ...] = ()


###############################################################################
# Lowering
###############################################################################


def _structure(edits: tuple[Node, ...] | list[Node]) -> Structure:
    return tuple(json.dumps(e, sort_keys=True) for e in edits)


def protocol_ops(protocol: pd.DataFrame, time_points: Array) -> list[Op]:
    """A `Simulator` protocol (index: step ends) as ops: `SetValues` + `IntegrateTo` per step.

    The ops of `simulate_protocol_time_course(protocol, time_points)` for
    forward sensitivities and the generic adjoint over the op tree (#288
    Phase 2c): every step is a fresh IVP from the previous step's end state
    (CVODES / AMICI / D2D reinitialise at known switch times as well), so
    derivatives are those of that split computation. A time point on a
    step's end belongs to that step (left limit), as in `Simulator` and
    `adjoint_sensitivities._core._segments`; zero-length steps and steps
    after the last time point are left out, and the first step outputs
    t = 0 if it is a time point. Cells may be expressions (`Value` nodes,
    e.g. over fitted parameters, #288 Phase 3a); `Simulator` takes numbers
    only.
    `Simulator.simulate_protocol_time_course` itself is unchanged.
    """
    from mxlpy.simulator import _normalise_protocol_index  # noqa: PLC0415

    protocol = _normalise_protocol_index(protocol)
    ends = protocol.index.total_seconds().to_numpy(dtype=float)  # type: ignore[attr-defined]
    times = np.asarray(time_points, dtype=float)
    grid = np.union1d(ends, times)
    last = float(times.max()) if len(times) else float(ends[-1])
    ops: list[Op] = []
    t_start = 0.0
    for t_end, (_, row) in zip(ends, protocol.iterrows(), strict=True):
        if t_end <= t_start:
            continue
        if t_start >= last:
            # later steps don't change any output
            break
        after = grid >= t_start if t_start == 0 else grid > t_start
        points = grid[after & (grid <= t_end)]
        ops += [
            SetValues(
                parameters={
                    str(k): v if isinstance(v, dict) else float(v)
                    for k, v in row.items()
                }
            ),
            IntegrateTo(float(t_end), t_eval=tuple(float(t) for t in points)),
        ]
        t_start = float(t_end)
    return ops


def _protocol_ops(sim: Node) -> tuple[list[Op], tuple[float, ...] | None]:
    """A protocol as the steps `simulate_protocol(_time_course)` takes."""
    from mxlpy.analysis._switch_times import end_expressions  # noqa: PLC0415

    steps = list(sim["steps"])
    if any(isinstance(s["duration"], dict) for s in steps):
        # Expression-valued durations of Python-built scenarios / protocols
        msg = "Expression step durations need values: `_switch_times.bind_durations`"
        raise ValueError(msg)
    ends = np.cumsum([float(s["duration"]) for s in steps])
    moving = end_expressions(steps) or [None] * len(steps)
    starts = [None, *moving[:-1]]
    ops: list[Op] = []
    if (t_eval := sim.get("tEval")) is not None:
        grid = np.union1d(ends, np.asarray(t_eval, dtype=float))
        t_start = 0.0
        for step, t_end, a, b in zip(steps, ends, starts, moving, strict=True):
            points = grid[(grid > t_start) & (grid <= t_end)]
            ops += [
                SetValues(parameters=dict(step["set"])),
                IntegrateTo(
                    float(t_end),
                    t_eval=tuple(float(t) for t in points),
                    start=a,
                    end=b,
                ),
            ]
            t_start = float(t_end)
        return ops, tuple(float(t) for t in t_eval)
    per_step = int(sim.get("pointsPerStep", 10))
    for step, t_end, a, b in zip(steps, ends, starts, moving, strict=True):
        ops += [
            SetValues(parameters=dict(step["set"])),
            IntegrateTo(
                float(t_end), steps=int(step.get("points", per_step)), start=a, end=b
            ),
        ]
    return ops, None


def _run_ops(sim: Node) -> tuple[list[Op], tuple[float, ...] | None]:
    """The ops of one run, and the output times it keeps."""
    match sim["kind"]:
        case "timeCourse":
            t_eval = tuple(float(t) for t in sim["tEval"])
            return [IntegrateTo(t_eval[-1], t_eval=t_eval)], t_eval
        case "protocol":
            return _protocol_ops(sim)
        case "steadyState":
            return [ToSteadyState(sim.get("tol"))], None
        case kind:
            msg = f"Unknown simulation kind {kind!r}"
            raise ValueError(msg)


def _scenario_ops(s: Scenario, structure: Structure) -> tuple[list[Op], Structure]:
    """A scenario's own ops (after its prefix) and the structure it ends with."""
    ops: list[Op] = []
    if s.from_ is None:
        structure = _structure(s.edits)
        ops += [
            Edit(structure),
            SetValues(dict(s.parameters), dict(s.initial), initialise=True),
        ]
    elif s.parameters or s.initial:
        ops.append(SetValues(dict(s.parameters), dict(s.initial)))
    for pre in s.pre:
        run, _ = _run_ops(pre)
        ops += [Push(), SetValues(dict(pre.get("set", {}))), Restart(), *run]
        ops += [Discard(), Pop()]
    if s.stages is not None:
        base = structure
        for i, stage in enumerate(s.stages):
            structure = (*base, *_structure(stage.get("edits", [])))
            run, keep = _run_ops(stage["simulate"])
            if stage["simulate"]["kind"] == "steadyState":
                msg = f"scenario {s.name!r}: a steady state can't be a stage of a chain"
                raise ValueError(msg)
            ops += [Edit(structure), Restart(), *run, Emit(s.name, keep, first=i == 0)]
    elif s.simulate is not None:
        run, keep = _run_ops(s.simulate)
        ops += [Restart(), *run, Emit(s.name, keep)]
    else:
        ops.append(EmitState(s.name))
    return ops, structure


def lower(scenarios: Mapping[str, Scenario]) -> list[TreeNode]:
    """The op trees of `scenarios`: one root per scenario without `from`.

    A scenario named as `from` but not in `scenarios` (e.g. a fit condition's
    prefix) is lowered too, without being reported.
    """
    nodes: dict[int, TreeNode] = {}
    ends: dict[int, Structure] = {}
    roots: list[TreeNode] = []

    def node(s: Scenario) -> TreeNode:
        if (n := nodes.get(id(s))) is not None:
            return n
        parent = None if s.from_ is None else node(s.from_)
        ops, end = _scenario_ops(s, () if s.from_ is None else ends[id(s.from_)])
        n = nodes[id(s)] = TreeNode(s, ops)
        ends[id(s)] = end
        (roots if parent is None else parent.children).append(n)
        return n

    for s in scenarios.values():
        node(s)
    return roots


###############################################################################
# Derivative carriers (#288 Phase 2a)
###############################################################################

type DerivativeMode = Literal["none", "forward", "adjoint"]
"""What an executor run carries besides values; part of the prefix cache key."""


@dataclass
class OpRecord:
    """What an op's vector-Jacobian product needs, recorded by `AdjointRecorder`.

    One record per op that moves values (`SetValues`, `IntegrateTo`,
    `ToSteadyState`) plus the bookkeeping ops (`Push`, `Pop`, `Restart`,
    `Emit`, `Discard`), which only decide which parameter values apply and
    where cotangents are placed. Each record maps 1:1 onto an op of the
    Phase-1 C executor, so the C side can implement the same per-op VJPs.

    Attributes
    ----------
    op
        The op
    before
        Checkpoint the op started from
    after
        Checkpoint the op handed on
    times
        Output points of the op on its run's clock (`t_eval` rows, incl.
        interior points; empty for ops without output)
    pullback
        The per-backend pullback of an integrating op, simulated from
        `before` with every state in `wrt` where the backend can't expose
        λ(t0) (discrete tape: free; continuous adjoint: reads λ(t0) instead
        of adding N_x all-zero quadratures; steady state: transposed IFT)
    jacobian
        Of a `SetValues`: ∂(set value)/∂(parameters, variables) per set
        name (`_model.value_gradient`, at the values before the op)
    factors
        Of an `initialise`: d x0 / d wrt of the initial values at the new
        parameters (`_chain_factors`' s0)
    set_factors
        Of an `initialise` that sets parameters: d x0 / d (the set
        parameters) at the new parameters, one column per set parameter
    factors_before
        Of an `initialise` that sets parameters and whose expressions read
        computed initial values: d x0 / d wrt at the parameters before the
        op, which those expressions read (None: `factors` holds there too)
    shift
        Of an `IntegrateTo` whose start or end moves on its run's clock
        (`_switch_times`): (dτ_start / d parameters, f(x_start),
        dτ_end / d parameters, f(x_end)), f at the op's parameters
    rates
        Of an `IntegrateTo` in a run whose start moves on the output clock:
        the total time derivative of every column of `pullback.simulated` at
        `times` (f for variables, (∂h/∂x) f + ∂h/∂t for other values)
    moved
        Of an `Emit`: how far its run's end moves the output offset,
        d (end) / d parameters, at the parameters in force

    """

    op: Op
    before: Checkpoint
    after: Checkpoint
    times: tuple[float, ...] = ()
    pullback: Pullback | None = None
    jacobian: Mapping[str, tuple[dict[str, float], dict[str, float]]] = field(
        default_factory=dict
    )
    factors: pd.DataFrame | None = None
    set_factors: pd.DataFrame | None = None
    factors_before: pd.DataFrame | None = None
    shift: tuple[dict[str, float], pd.Series, dict[str, float], pd.Series] | None = None
    rates: pd.DataFrame | None = None
    moved: Mapping[str, float] = field(default_factory=dict)


class DerivativeCarrier(Protocol):
    """What `Executor` carries along the ops besides values (#288 Phase 2a).

    `NoDerivatives` (values only: `analysis.execute`, fit predictions),
    `ForwardCarrier` (forward sensitivities S = dx/dθ through every op, what
    what fit conditions carry) and `AdjointRecorder` (records every op's
    `OpRecord` for the backward transform). The executor applies every op to
    the values, then calls the carrier for it, in order; the carrier owns the
    integration of `IntegrateTo` / `ToSteadyState`, so forward S integrates
    the augmented system and the recorder keeps the backend's tape.

    Attributes
    ----------
    mode
        What is carried
    recording
        Whether the executor's current node is recorded (its output is
        wanted); set by `Executor.run` before the node's ops

    """

    mode: DerivativeMode
    recording: bool

    def set_values(
        self, model: DynamicModel, before: Checkpoint, after: Checkpoint, op: SetValues
    ) -> None:
        """Carry derivatives through a `SetValues` (values already set in `after`).

        `model` already holds the parameter values of `after`.
        """
        ...

    def integrate(
        self,
        model: DynamicModel,
        cp: Checkpoint,
        op: IntegrateTo | ToSteadyState,
        integrator: IntegratorType,
    ) -> tuple[Checkpoint, pd.DataFrame]:
        """Integrate one op from `cp`: the new checkpoint and the op's output values.

        Raises `ScenarioFailed` for a failed simulation.
        """
        ...

    def step(
        self, model: DynamicModel, before: Checkpoint, after: Checkpoint, op: Op
    ) -> None:
        """A bookkeeping op (`Edit`, `Push`, `Pop`, `Restart`, `Discard`, `EmitState`)."""
        ...

    def emit(self, cp: Checkpoint, op: Emit) -> None:
        """End a recorded run (the derivatives of its output rows) at offset `cp.offset`."""
        ...


def _plus(a: Array | None, b: Array | None) -> Array | None:
    """Sum of two optional rows (None: zero)."""
    if a is None:
        return b
    return a if b is None else a + b


def _rhs(model: DynamicModel, x: Array, names: list[str], time: float) -> Array:
    """f(x) of `model` at its current parameter values, in the order of `names`."""
    rhs = model.get_right_hand_side(dict(zip(names, map(float, x), strict=True)), time)
    return rhs.reindex(names).to_numpy(dtype=float)


def _rates(model: DynamicModel, rows: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    """The total time derivative of every column of `rows` (index: the run's clock)."""
    from mxlpy.forward_sensitivities._core import _time_derivatives  # noqa: PLC0415

    times = rows.index.to_numpy(dtype=float)
    xs = rows[states].to_numpy(dtype=float)
    f = np.array([_rhs(model, x, states, t) for t, x in zip(times, xs, strict=True)])
    out = pd.DataFrame(f, index=rows.index, columns=states)
    if others := [c for c in rows.columns if c not in states]:
        try:
            derivs = _time_derivatives(model, others)
        except ValueError as e:
            msg = f"the time derivatives of {others} can't be compiled ({e})"
            raise TimeDependent(msg) from e
        values = []
        for t, x, fx in zip(times, xs, f, strict=True):
            gx, gt = derivs.outputs(t, x)
            values.append(gx @ fx + gt[:, 0])
        out[others] = np.array(values)
    return out.loc[:, list(rows.columns)]


def _simulate(
    sim: Simulator[Any],
    op: IntegrateTo | ToSteadyState,
    tolerance: float,
    *,
    rel_norm: bool,
) -> None:
    match op:
        case IntegrateTo(t_eval=None, t_end=t_end, steps=steps):
            sim.simulate(t_end, steps=steps)
        case IntegrateTo(t_eval=t_eval):
            sim.simulate_time_course(np.asarray(t_eval, dtype=float))
        case ToSteadyState(tolerance=tol):
            sim.simulate_to_steady_state(
                tolerance if tol is None else float(tol), rel_norm=rel_norm
            )


@dataclass
class NoDerivatives:
    """Values only: one `Simulator` per run, continued over its ops.

    Attributes
    ----------
    tolerance
        Steady-state tolerance of `ToSteadyState` without its own
    rel_norm
        Whether steady states use the relative norm
    result
        The simulation of the last emitted run, and the run's output offset

    """

    tolerance: float = 1e-6
    rel_norm: bool = False
    mode: DerivativeMode = "none"
    recording: bool = True
    result: tuple[Simulation, float] | None = field(default=None, repr=False)
    _simulator: Simulator[Any] | None = field(default=None, repr=False)

    def event_values(self) -> dict[str, float]:
        """The parameters the run's events assigned; they win over the checkpoint's."""
        if (
            self._simulator is None or (state := self._simulator._event_state) is None  # noqa: SLF001
        ):
            return {}
        return dict(state.overrides)

    def set_values(
        self,
        model: DynamicModel,
        before: Checkpoint,  # noqa: ARG002
        after: Checkpoint,  # noqa: ARG002
        op: SetValues,
    ) -> None:
        """The run's simulator reads the synced model; a value set wins over an event's."""
        if self._simulator is not None:
            ids = Ids.of(model)
            self._simulator._release(ids.name(k) for k in op.parameters)  # noqa: SLF001

    def integrate(
        self,
        model: DynamicModel,
        cp: Checkpoint,
        op: IntegrateTo | ToSteadyState,
        integrator: IntegratorType,
    ) -> tuple[Checkpoint, pd.DataFrame]:
        """`Simulator.simulate(_time_course / _to_steady_state)`, continuing the run's."""
        if self._simulator is None:
            self._simulator = Simulator(  # noqa: SLF001
                model, y0=dict(cp.variables), integrator=integrator
            )._one_row_per_time()
        sim = self._simulator
        try:
            _simulate(sim, op, self.tolerance, rel_norm=self.rel_norm)
        except (ArithmeticError, ValueError, RuntimeError) as e:
            # integrators raise on non-finite states (scipy's LU)
            msg = f"{type(e).__name__}: {e}"
            raise ScenarioFailed(msg, cause=e) from e
        if sim._errors or sim.variables is None:  # noqa: SLF001
            cause = sim._errors[0] if sim._errors else None  # noqa: SLF001
            msg = str(cause) if cause else "no result"
            raise ScenarioFailed(msg, cause=cause)
        last = sim.variables[-1]
        return replace(
            cp, variables={k: float(v) for k, v in last.iloc[-1].items()}
        ), last

    def step(
        self,
        model: DynamicModel,  # noqa: ARG002
        before: Checkpoint,  # noqa: ARG002
        after: Checkpoint,  # noqa: ARG002
        op: Op,
    ) -> None:
        """A run ends or starts: drop its simulator."""
        if isinstance(op, (Restart, Discard)):
            self._simulator = None

    def emit(self, cp: Checkpoint, op: Emit) -> None:  # noqa: ARG002
        """Keep the run's `Simulation` (`result`)."""
        if self._simulator is None:
            msg = "nothing was simulated"
            raise ScenarioFailed(msg)
        res = self._simulator.get_result()
        self._simulator = None
        if isinstance(sim := res.value, Exception):
            raise ScenarioFailed(str(sim), cause=sim)
        self.result = (sim, cp.offset)


@dataclass
class ForwardCarrier:
    """Forward sensitivities S = dx/dθ through the ops (fit conditions).

    `SetValues`: a variable set by a value gets the gradient of its
    expression (`_model.value_gradient`), with `initialise` the initial
    values' chain (`_chain_factors`); a parameter set by a value (compiled
    for by `_setup(also=)`) gets it as its chain row d p / d wrt from then
    on, so levels may be expressions over fitted parameters (#288 Phase 3a),
    and a constant cuts p's dependence on them; `IntegrateTo`: the augmented system
    from the carried (x, S) (`_resume`, compiled by Native where possible),
    each op a fresh IVP from the carried state at the op's start on its
    run's clock; `ToSteadyState`: the implicit function theorem with the
    conserved totals of the incoming state (`_steady_state_sensitivities`).
    Moving op boundaries (expression durations, Phase 3b) add
    S -= f(x_start) dτ_start before an op and S += f(x_end) dτ_end after it,
    so across a switch S⁺ += ((∂g/∂x) f⁻ - f⁺) dτ (`_switch_times`); τ is on
    the run's clock, which is the model's `time`. The output offset O they
    move for later runs (of a `from` continuation too) changes no state, so
    the carried S has no term of it; only recorded rows do, which are at fixed
    output times: S_row = S - f(x_row, t_row) dO, and for outputs h(x, t, p)
    also -(∂h/∂t) dO (`_record`).

    Attributes
    ----------
    setup
        Compiled sensitivity system and chain-rule factors
    wrt
        Names the sensitivities are w.r.t.
    s
        Carried S (variables x wrt), None before the root's `SetValues`
    recorded
        The values and derivatives of every recorded run, in order
    tolerance
        Steady-state tolerance of `ToSteadyState` without its own
    rel_norm
        Whether steady states use the relative norm

    """

    setup: _Setup
    wrt: list[str]
    s: Array | None = None
    recorded: list[ForwardSensitivities] = field(default_factory=list)
    mode: DerivativeMode = "forward"
    tolerance: float = 1e-6
    rel_norm: bool = False
    recording: bool = True
    # a structure's model at its default values (`Executor.at_defaults`)
    at_defaults: Callable[[DynamicModel], AbstractContextManager[None]] = field(
        default=lambda _: nullcontext(), repr=False
    )
    # the run's clock and its output segments (values, derivatives)
    _t: float = field(default=0.0, repr=False)
    _segments: list[tuple[pd.DataFrame, dict[str, pd.DataFrame]]] = field(
        default_factory=list, repr=False
    )
    # chain rows of the parameters set so far, d p / d wrt
    _set_rows: dict[str, Array] = field(default_factory=dict, repr=False)
    # d (output time of the run's start, of the run's clock) / d wrt (None: 0),
    # and the depth of `pre` runs (off the output clock)
    _origin: Array | None = field(default=None, repr=False)
    _clock: Array | None = field(default=None, repr=False)
    _depth: int = field(default=0, repr=False)
    # chain and chain rows remembered by `Push`, restored by `Pop`
    _pushed: list[tuple[dict[str, Array], dict[str, Array]]] = field(
        default_factory=list, repr=False
    )
    # the fitted initial values (the rest of `wrt` are parameters), by the
    # root's structure: an `Edit` may give a parameter one's name (a clamp)
    _wrt_variables: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Which fitted names are initial values."""
        self._wrt_variables = frozenset(self.wrt) & set(self.setup.var_names)

    def branch_state(self) -> tuple[dict[str, Array], Array | None]:
        """What a `from` continuation inherits besides S and the chain.

        The chain rows of the parameters set so far and the output-time
        offset of moving step ends.
        """
        return dict(self._set_rows), self._origin

    def resume(self, state: tuple[dict[str, Array], Array | None]) -> None:
        """Continue from a `branch_state`."""
        set_rows, self._origin = state
        self._set_rows = dict(set_rows)

    def _moves(self, expr: Value | None, cp: Checkpoint, ids: Ids) -> Array | None:
        """D (a boundary on the run's clock) / d wrt, None if it doesn't move."""
        if expr is None:
            return None
        incoming = self.s if self.s is not None else self.setup.s0
        return self._row(expr, cp, incoming, ids)

    def _offset(self) -> Array | None:
        """The current run start's dO / d wrt, None if it doesn't move."""
        return self._origin if self._depth == 0 else None

    def set_values(
        self,
        model: DynamicModel,
        before: Checkpoint,
        after: Checkpoint,  # noqa: ARG002
        op: SetValues,
    ) -> None:
        """S rows of set variables from their expressions; S0 of an `initialise`.

        Every expression reads the state before the op, through its
        sensitivities and chain (for a root: the initial values at the
        parameters before the op), so a `SetValues` sets everything
        simultaneously. Only the model's own initial assignments are at the
        new parameters.
        """
        from mxlpy.forward_sensitivities._core import _chain_factors  # noqa: PLC0415

        s = self.s
        ids = Ids.of(model)
        compiled = self.setup.compiled_wrt
        # all rows read the state before the op: computed before `setup` and
        # `s` are replaced
        incoming = s if s is not None else self.setup.s0
        var_names = self.setup.var_names
        variable_rows = {
            var_names.index(name): self._row(v, before, incoming, ids)
            for k, v in op.variables.items()
            if (name := ids.name(k)) in var_names
        }
        rows = {
            name: self._row(v, before, incoming, ids)
            for k, v in op.parameters.items()
            if (name := ids.name(k)) in compiled
        }
        chain: Array | None = None
        if op.initialise:
            names, chain, s0 = _chain_factors(
                model, self.wrt, y0_from_model=True, displacement=1e-3
            )
            chain, s0 = self._through_set(
                model, before, incoming, op, names=names, chain=chain, s0=s0
            )
            self._set_rows = {}
            s = s0
        elif op.parameters and self._moves_assignments(model, op):
            # initial assignments of parameters read the values set
            names, chain, _ = _chain_factors(
                model, self.wrt, y0_from_model=False, displacement=1e-3
            )
            chain, _ = self._through_set(
                model, before, incoming, op, names=names, chain=chain
            )
        if chain is not None or rows:
            self._set_rows |= rows
            full = np.zeros_like(self.setup.chain)
            if chain is None:
                full[:] = self.setup.chain
            else:
                # parameters compiled for besides the chain's (`_setup(also=)`)
                full[: len(chain)] = chain
            for name, row in self._set_rows.items():
                full[compiled.index(name)] = row
            self.setup = replace(self.setup, chain=full)
        if s is not None and variable_rows:
            s = s.copy()
            for i, row in variable_rows.items():
                s[i] = row
        self.s = s

    def _through_set(
        self,
        model: DynamicModel,
        before: Checkpoint,
        incoming: Array,
        op: SetValues,
        *,
        names: list[str],
        chain: Array,
        s0: Array | None = None,
    ) -> tuple[Array, Array | None]:
        """Initial assignments (chain rows, S0) through the values `op` sets.

        `_chain_factors` differentiates them w.r.t. wrt as if every
        parameter kept its value; a set parameter p_k = e_k reads d e_k /
        d wrt instead, so its direct column goes and d (·) / d p_k times its
        row is added.
        """
        from mxlpy.forward_sensitivities._core import _chain_factors  # noqa: PLC0415

        set_names = _set_parameters(model, op)
        if not set_names:
            return chain, s0
        ids = Ids.of(model)
        by_name = {ids.name(k): v for k, v in op.parameters.items()}
        rows = np.array(
            [self._row(by_name[k], before, incoming, ids) for k in set_names]
        )
        names_k, chain_k, s0_k = _chain_factors(
            model, set_names, y0_from_model=s0 is not None, displacement=1e-3
        )
        direct = [j for j, k in enumerate(self.wrt) if k in set_names]
        chain = chain.copy()
        index_k = {k: i for i, k in enumerate(names_k)}
        for i, name in enumerate(names):
            if name in set_names or name not in index_k:
                continue  # set rows are the expressions' (`_set_rows`)
            chain[i, direct] = 0.0
            chain[i] += chain_k[index_k[name]] @ rows
        if s0 is not None:
            s0 = s0.copy()
            s0[:, direct] = 0.0
            s0 += s0_k @ rows
        return chain, s0

    @staticmethod
    def _moves_assignments(model: DynamicModel, op: SetValues) -> bool:
        """Whether the op sets a parameter an initial assignment is computed from."""
        from mxlpy._computed_names import _computed_from  # noqa: PLC0415

        ids = Ids.of(model)
        names = {ids.name(k) for k in op.parameters}
        return any(names & set(v) for v in _computed_from(model).values())

    def _row(self, value: Value, before: Checkpoint, s: Array, ids: Ids) -> Array:
        """D (a scenario value) / d (wrt), through the state's sensitivities `s`."""
        dp, dx = value_gradient(value, before.parameters, before.variables, ids)
        setup = self.setup
        row = np.zeros(len(self.wrt))
        for name, g in dp.items():
            if name in setup.compiled_wrt:
                # free fitted parameters, and those initial assignments set
                row += g * setup.chain[setup.compiled_wrt.index(name)]
        for name, g in dx.items():
            row += g * s[setup.var_names.index(name)]
        return row

    def integrate(
        self,
        model: DynamicModel,
        cp: Checkpoint,
        op: IntegrateTo | ToSteadyState,
        integrator: IntegratorType,
    ) -> tuple[Checkpoint, pd.DataFrame]:
        """Augmented integration (`_resume`) or the steady-state IFT."""
        from mxlpy.forward_sensitivities._core import (  # noqa: PLC0415
            _resume,
            _steady_state_sensitivities,
        )
        from mxlpy.integrators import resolve_integrator  # noqa: PLC0415

        integrator = resolve_integrator(integrator, model)
        names = self.setup.var_names
        x0 = np.array([cp.variables[k] for k in names], dtype=float)
        s0 = self.s if self.s is not None else self.setup.s0
        end_row = None
        if isinstance(op, IntegrateTo):
            ids = Ids.of(model)
            local_end = self._moves(op.end, cp, ids)
            start_row = self._moves(op.start, cp, ids)
            end_row = local_end
            if start_row is not None:
                # a later start: the state at fixed run times comes earlier
                s0 = s0 - np.outer(_rhs(model, x0, names, self._t), start_row)
            self._clock = local_end
        if isinstance(op, ToSteadyState):
            sim = Simulator(model, y0=dict(cp.variables), integrator=integrator)
            _simulate(sim, op, self.tolerance, rel_norm=self.rel_norm)
            if isinstance(res := sim.get_result().value, Exception):
                raise ScenarioFailed(str(res), cause=res)
            last = res.get_new_y0()
            x = np.array([last[k] for k in names], dtype=float)
            s = _steady_state_sensitivities(self.setup, x, s0, self._t)
            time = np.array([self._t])
            xs, ss = x[None, :], s[None, :, :]
        else:
            if op.t_eval is not None:
                times = np.asarray(op.t_eval, dtype=float)
            elif op.steps is not None:
                times = np.linspace(self._t, op.t_end, op.steps + 1)
            else:
                times = np.array([op.t_end])
            out = _resume(
                model,
                self.setup,
                integrator,
                x0=x0,
                s0=s0,
                t0=self._t,
                time_points=times,
            )
            if isinstance(out, Exception):
                raise ScenarioFailed(str(out), cause=out)
            time, xs, ss = out
            self._t = float(op.t_end)
        if self.recording:
            # a steady state doesn't depend on the clock
            offset = self._offset() if isinstance(op, IntegrateTo) else None
            self._record(model, time, xs, ss, offset=offset)
        s_end = ss[-1]
        if end_row is not None:
            # a later end: the state handed on is that much further along
            s_end = s_end + np.outer(_rhs(model, xs[-1], names, self._t), end_row)
        self.s = s_end
        frame = pd.DataFrame(xs, index=time, columns=names)
        return replace(
            cp, variables=dict(zip(names, map(float, xs[-1]), strict=True))
        ), frame

    def _record(
        self,
        model: DynamicModel,
        time: Array,
        x: Array,
        s: Array,
        *,
        offset: Array | None = None,
        shifted: bool = False,
    ) -> None:
        """One op's values and sensitivities, at the op's parameters.

        `offset`: dO / d wrt of the run's start on the output clock. The rows
        are at fixed output times O + t, so t moves by -dO. `shifted`: `s`
        has -f dO already (C's rows), only the outputs' ∂h/∂t is missing.
        """
        from mxlpy.forward_sensitivities._core import _assemble, _values  # noqa: PLC0415

        s_time = None
        if offset is not None:
            if not shifted:
                names = self.setup.var_names
                f = np.array(
                    [
                        _rhs(model, row, names, float(t))
                        for t, row in zip(time, x, strict=True)
                    ]
                )
                s = s - f[:, :, None] * offset
            if reads_time(model):
                s_time = -offset
        values = _values(
            model, pd.DataFrame(x, index=time, columns=self.setup.var_names)
        )
        self._segments.append(
            (values, _assemble(self.setup, self.wrt, values, x, s, s_time=s_time))
        )

    def step(
        self,
        model: DynamicModel,
        before: Checkpoint,
        after: Checkpoint,
        op: Op,
    ) -> None:
        """A structure switch, a run starting on its own clock, or ending unrecorded."""
        if isinstance(op, Edit) and before.structure != after.structure:
            self._switch(model, before)
        elif isinstance(op, Restart):
            self._t = 0.0
            self._segments = []
            self._clock = None
        elif isinstance(op, Discard):
            self._segments = []
        elif isinstance(op, Push):
            self._depth += 1
            rows = dict(zip(self.setup.compiled_wrt, self.setup.chain, strict=True))
            self._pushed.append((rows, dict(self._set_rows)))
        elif isinstance(op, Pop):
            # the parameter values set in the `pre` run no longer apply; rows by
            # name, as an `Edit` may have changed the compiled parameters since
            self._depth -= 1
            rows, set_rows = self._pushed.pop()
            compiled = self.setup.compiled_wrt
            self._set_rows = {k: v for k, v in set_rows.items() if k in compiled}
            self.setup = replace(self.setup, chain=self._rows(rows, compiled))

    def _rows(self, rows: Mapping[str, Array], names: list[str]) -> Array:
        """Chain rows of `names` by name, 0 for a name without one."""
        zero = np.zeros(len(self.wrt))
        return np.array([rows.get(k, zero) for k in names]).reshape(
            len(names), len(self.wrt)
        )

    def _default_rows(
        self, model: DynamicModel
    ) -> tuple[dict[str, Array], dict[str, Array]]:
        """D (the model's default values) / d wrt: of its variables, of its parameters.

        A structure's defaults are captured from the model at the fitted
        values (`Executor.model_for`), so a name an `Edit` adds back depends
        on the fitted names through them: a fitted parameter or initial value
        itself (a unit row), an initial assignment (its chain row).
        """
        from mxlpy.forward_sensitivities._core import _chain_factors  # noqa: PLC0415

        variables = set(model.get_variable_names())
        parameters = set(model.get_parameter_names())
        cols = [
            j
            for j, k in enumerate(self.wrt)
            if k in (variables if k in self._wrt_variables else parameters)
        ]
        with self.at_defaults(model):
            compiled, chain, s0 = _chain_factors(
                model,
                [self.wrt[j] for j in cols],
                y0_from_model=True,
                displacement=1e-3,
            )
        n = len(self.wrt)
        x_rows: dict[str, Array] = {k: np.zeros(n) for k in model.get_variable_names()}
        p_rows: dict[str, Array] = {k: np.zeros(n) for k in model.get_parameter_names()}
        for i, k in enumerate(model.get_variable_names()):
            x_rows[k][cols] = s0[i]
        for i, k in enumerate(compiled):
            p_rows.setdefault(k, np.zeros(n))[cols] = chain[i]
        return x_rows, p_rows

    def switched_wrt(
        self,
        model: DynamicModel,
        compiled: list[str],
        parameters: Iterable[str],
    ) -> list[str]:
        """The parameters an `Edit` to `model` compiles the sensitivities for.

        Its fitted parameters and initial assignments first (the layout an
        `initialise` expects), then those `compiled` before that it still has,
        then those it adds to the incoming `parameters` (an op may set them)
        and those its events assign.
        The C executor's directions of the structure (`_native_tree`).
        """
        from mxlpy._computed_names import _assigned_parameters  # noqa: PLC0415

        free = model.get_parameter_names()
        assigned = _assigned_parameters(model)
        known = {*free, *assigned}
        before = set(parameters)
        return list(
            dict.fromkeys(
                [
                    *(
                        k
                        for k in self.wrt
                        if k in free and k not in self._wrt_variables
                    ),
                    *assigned,
                    *(k for k in compiled if k in known),
                    *(k for k in free if k not in before),
                    *event_parameters(model),
                ]
            )
        )

    def _switch(self, model: DynamicModel, before: Checkpoint) -> None:
        """An `Edit` changed the structure: carry S and dp/dθ over by name.

        The `Executor._edit` semantics differentiated: kept variables and
        parameters keep their values, so their S rows and chain rows are
        copied; names the new structure adds take its (frozen) defaults, so
        their rows are the defaults' own: d (initial value) / dθ and the
        chain rows of the model at the fitted values (`_default_rows`; 0 for
        a constant, e.g. a clamp's value). The sensitivity system is compiled for the new
        model: the parameters the old one was compiled for that it still
        has, those it adds (an op may set them), and its fitted parameters
        and initial assignments first, the layout an `initialise` expects.
        Before the root's `SetValues` (no S yet) it is set up as a root.
        """
        from mxlpy._computed_names import _assigned_parameters  # noqa: PLC0415
        from mxlpy.forward_sensitivities._core import (  # noqa: PLC0415
            _Derivatives,
            _output_names,
            _setup,
        )
        from mxlpy.symbolic.jacobian import compile_derivatives  # noqa: PLC0415

        old = self.setup
        rows = dict(zip(old.compiled_wrt, old.chain, strict=True))
        known = {*model.get_parameter_names(), *_assigned_parameters(model)}
        if self.s is None:
            extra = [k for k in old.compiled_wrt if k in known]
            extra += event_parameters(model)
            self.setup = _setup(
                model,
                self.wrt,
                _output_names(model),
                y0_from_model=True,
                displacement=1e-3,
                also=extra,
            )
            return
        compiled = self.switched_wrt(model, old.compiled_wrt, before.parameters)
        names = model.get_variable_names()
        index = {k: i for i, k in enumerate(old.var_names)}
        x_rows, p_rows = self._default_rows(model)
        s = np.zeros((len(names), len(self.wrt)))
        for i, k in enumerate(names):
            if (j := index.get(k)) is not None:
                s[i] = self.s[j]
            else:
                s[i] = x_rows[k]
        self.s = s
        rows = {k: p_rows[k] for k in compiled if k not in before.parameters} | rows
        self._set_rows = {k: v for k, v in self._set_rows.items() if k in known}
        outputs = _output_names(model)
        self.setup = replace(
            old,
            derivs=_Derivatives(
                model, compile_derivatives(model, wrt=compiled, outputs=outputs)
            ),
            compiled_wrt=compiled,
            chain=self._rows(rows, compiled),
            s0=s,
            var_names=names,
            outputs=outputs,
        )

    def emit(self, cp: Checkpoint, op: Emit) -> None:
        """The run's `ForwardSensitivities` at `op.keep`, on the output clock."""
        from mxlpy.forward_sensitivities import ForwardSensitivities  # noqa: PLC0415
        from mxlpy.forward_sensitivities._core import _select_times  # noqa: PLC0415

        if op.keep is None and self._depth == 0:
            # the output offset moves on by the run's end (`Executor.run`)
            self._origin = _plus(self._origin, self._clock)
        segments, self._segments = self._segments, []
        if not self.recording or not segments:
            return
        values = pd.concat([v for v, _ in segments])
        values.index = values.index + cp.offset
        derivatives = {}
        for k in segments[0][1]:
            d = pd.concat([seg[k] for _, seg in segments])
            d.index = d.index + cp.offset
            derivatives[k] = d
        # A step's end, not the next step's start (its outputs read the old
        # parameters), as `Simulator` records protocols
        mask = ~values.index.duplicated(keep="first")
        if op.keep is not None:
            mask &= _select_times(
                values.index.to_numpy(dtype=float), np.asarray(op.keep) + cp.offset
            )
        self.recorded.append(
            ForwardSensitivities(
                simulated=values.loc[mask],
                derivatives={k: v.loc[mask] for k, v in derivatives.items()},
                method="forward",
            )
        )


class TimeDependent(ValueError):
    """The per-op pullbacks can't follow the model's time, finite differences do.

    A time-dependent model's op starts after its run's t = 0: they integrate
    a fresh IVP from the op's local t = 0, exact only for autonomous models
    (until the backends take a start time). Or the outputs of a run whose
    start moves have no compiled time derivative.
    """


def reads_time(model: DynamicModel) -> bool:
    """Whether a model's right-hand side (or a value) reads `time`.

    Conservative: a model whose parts can't be listed counts as reading it.
    """
    getters = [
        "get_raw_derived",
        "get_raw_reactions",
        "get_raw_diff_eqs",
        "get_raw_readouts",
        "get_raw_surrogates",
    ]
    found = False
    for name in getters:
        if (getter := getattr(model, name, None)) is None:
            continue
        found = True
        for part in getter(as_copy=False).values():
            if "time" in (getattr(part, "args", None) or ()):
                return True
    return not found


@dataclass
class AdjointRecorder:
    """Records every op's `OpRecord` for the adjoint transform (#288 Phase 2b).

    Integrating ops record a per-backend pullback started at the op's
    incoming state, a fresh IVP on the op's local clock: the discrete tape
    on compiled Native (Radau / LSODA), the continuous adjoint otherwise
    (`_core._first_pullback`'s fallback chain: `TapeTooLarge` beyond
    `max_tape_bytes` → continuous). The values handed on are the pullback's
    own, so the gradient is exact for what was recorded. Prefix tapes are
    kept until the backward pass of the tree is done, so one backward pass
    per prefix serves all its leaves.

    Pullbacks are w.r.t. the free parameters among `wrt` and `relevant` (the
    in-force values the tree's expressions read or set): their cotangents
    flow back by name. λ at an op's start is read from the adjoint backend;
    `forward` pullbacks (and steady states, whose λ0 is the gradient w.r.t.
    the conserved totals) are w.r.t. all states as well.

    Attributes
    ----------
    wrt
        Names gradients are w.r.t. (θ; states are added per op where the
        backend can't expose λ(t0))
    method
        Derivative method of the per-op pullbacks: `adjoint` (discrete where
        possible, else continuous), `continuous_adjoint` or `forward`
    records
        The records, in op order
    columns
        Values cotangents may weight besides the variables
    relevant
        Further parameters whose in-force cotangents are needed
    displacement
        Relative step of the finite differences of initial assignments
    tolerance
        Steady-state tolerance of `ToSteadyState` without its own
    rel_norm
        Whether steady states use the relative norm

    """

    wrt: list[str]
    method: str = "adjoint"
    records: list[OpRecord] = field(default_factory=list)
    mode: DerivativeMode = "adjoint"
    recording: bool = True
    columns: list[str] = field(default_factory=list)
    relevant: set[str] = field(default_factory=set)
    displacement: float = 1e-3
    tolerance: float = 1e-6
    rel_norm: bool = False
    _t: float = field(default=0.0, repr=False)
    # whether the output time of the run's start moves, d (the run's clock) /
    # d parameters, and the depth of `pre` runs (off the output clock)
    _moves: bool = field(default=False, repr=False)
    _clock: dict[str, float] = field(default_factory=dict, repr=False)
    _depth: int = field(default=0, repr=False)

    def branch_state(self) -> tuple[bool, dict[str, float], int]:
        """What a `from` continuation inherits (whether its output offset moves)."""
        return self._moves, dict(self._clock), self._depth

    def resume(self, state: tuple[bool, dict[str, float], int]) -> None:
        """Continue from a `branch_state` (a sibling's moves don't apply)."""
        self._moves, clock, self._depth = state
        self._clock = dict(clock)

    def _parameters(self, model: DynamicModel) -> list[str]:
        free = model.get_addressable_names()  # parameters and network weights
        wanted = [*self.wrt, *sorted(self.relevant - set(self.wrt))]
        return [k for k in wanted if k in free]

    def _columns(self, model: DynamicModel) -> list[str]:
        names = model.get_variable_names()
        known = set(model.ids)
        return [*names, *(c for c in self.columns if c not in names and c in known)]

    def set_values(
        self, model: DynamicModel, before: Checkpoint, after: Checkpoint, op: SetValues
    ) -> None:
        """Record the op with ∂(set value)/∂(parameters, variables) per set name.

        With `initialise`, also the initial values' chain factors at the new
        parameters (d x0 / d wrt, `_chain_factors`), and d x0 / d (the set
        parameters), through which the initial values read the set values;
        and, if the expressions read computed initial values, d x0 / d wrt at
        the parameters before the op.
        """
        from mxlpy.forward_sensitivities._core import _chain_factors  # noqa: PLC0415

        ids = Ids.of(model)
        jacobian = {
            ids.name(k): value_gradient(v, before.parameters, before.variables, ids)
            for k, v in [*op.parameters.items(), *op.variables.items()]
        }
        factors = set_factors = factors_before = None
        if op.initialise:
            set_names = _set_parameters(model, op)
            extra = [k for k in set_names if k not in self.wrt]
            _, _, s0 = _chain_factors(
                model,
                [*self.wrt, *extra],
                y0_from_model=True,
                displacement=self.displacement,
            )
            full = pd.DataFrame(
                s0, index=model.get_variable_names(), columns=[*self.wrt, *extra]
            )
            factors = full.loc[:, self.wrt]
            set_factors = full.loc[:, set_names]
            if set_names and self._reads_assigned(model, jacobian):
                # the expressions read x0 at the parameters before the op
                _sync(model, before.parameters, free=False)
                try:
                    _, _, s0 = _chain_factors(
                        model,
                        self.wrt,
                        y0_from_model=True,
                        displacement=self.displacement,
                    )
                finally:
                    _sync(model, after.parameters, free=False)
                factors_before = pd.DataFrame(
                    s0, index=model.get_variable_names(), columns=self.wrt
                )
        self.records.append(
            OpRecord(
                op,
                before,
                after,
                jacobian=jacobian,
                factors=factors,
                set_factors=set_factors,
                factors_before=factors_before,
            )
        )

    @staticmethod
    def _reads_assigned(
        model: DynamicModel,
        jacobian: Mapping[str, tuple[dict[str, float], dict[str, float]]],
    ) -> bool:
        """Whether a value set reads a variable with an initial assignment."""
        from mxlpy.forward_sensitivities._core import (  # noqa: PLC0415
            _raw_initial_values,
        )

        raw = _raw_initial_values(model)
        read = {k for _, dx in jacobian.values() for k in dx}
        return any(not isinstance(raw.get(k, 0.0), (int, float)) for k in read)

    def integrate(
        self,
        model: DynamicModel,
        cp: Checkpoint,
        op: IntegrateTo | ToSteadyState,
        integrator: IntegratorType,
    ) -> tuple[Checkpoint, pd.DataFrame]:
        """Simulate through the op's pullback and record it."""
        from mxlpy.adjoint_sensitivities import (  # noqa: PLC0415
            steady_state_pullback,
            time_course_pullback,
        )

        states = model.get_variable_names()
        parameters = self._parameters(model)
        columns = self._columns(model)
        t0 = self._t
        if isinstance(op, ToSteadyState):
            res = steady_state_pullback(
                model,
                [*parameters, *states],
                columns=columns,
                y0=dict(cp.variables),
                integrator=integrator,
                method="auto" if self.method != "forward" else "forward",
                displacement=self.displacement,
                tolerance=self.tolerance if op.tolerance is None else op.tolerance,
                rel_norm=self.rel_norm,
            )
            times: tuple[float, ...] = (self._t,)
        else:
            start = self._t
            if op.t_eval is not None:
                points = np.asarray(op.t_eval, dtype=float)
            elif op.steps is not None:
                points = np.linspace(start, op.t_end, op.steps + 1)
            else:
                points = np.array([op.t_end])
            # The start point too, as `Simulator` results (and so `Emit`'s
            # output clock) contain it: an output point there is the
            # incoming state, a step boundary's left limit stays the
            # previous op's (`_tree._leaf_cotangents` takes the first)
            if not len(points) or not np.isclose(points[0], start, rtol=0, atol=1e-12):
                points = np.concatenate([[start], points])
            if start != 0 and reads_time(model):
                msg = "per-op adjoints of a time-dependent model need each op to start at t = 0"
                raise TimeDependent(msg)
            wrt = parameters if self.method != "forward" else [*parameters, *states]
            res = time_course_pullback(
                model,
                points - start,
                wrt,
                columns=columns,
                y0=dict(cp.variables),
                integrator=integrator,
                method=self.method,  # type: ignore[arg-type]
                displacement=self.displacement,
            )
            times = tuple(float(t) for t in points)
            self._t = float(op.t_end)
        if isinstance(pullback := res.value, Exception):
            raise ScenarioFailed(str(pullback), cause=pullback)
        simulated = pullback.simulated
        frame = (
            simulated.to_frame().T
            if isinstance(simulated, pd.Series)
            else simulated.copy()
        )
        frame.index = pd.Index(times, dtype=float)
        after = replace(cp, variables={k: float(frame[k].iloc[-1]) for k in states})
        shift = rates = None
        if isinstance(op, IntegrateTo):
            shift = self._shift(model, op, (cp, after), states, (t0, self._t))
            if self.recording and self._depth == 0 and self._moves:
                rates = _rates(model, frame, states)
        if self.recording:
            self.records.append(
                OpRecord(op, cp, after, times, pullback, shift=shift, rates=rates)
            )
        return after, frame

    def _shift(
        self,
        model: DynamicModel,
        op: IntegrateTo,
        checkpoints: tuple[Checkpoint, Checkpoint],
        states: list[str],
        clock: tuple[float, float],
    ) -> tuple[dict[str, float], pd.Series, dict[str, float], pd.Series] | None:
        """The op's moving boundaries on the run's clock and f at its ends (`OpRecord.shift`)."""
        ids = Ids.of(model)
        before, after = checkpoints

        def moves(expr: Value | None) -> dict[str, float]:
            if expr is None:
                return {}
            dp, _ = value_gradient(expr, before.parameters, before.variables, ids)
            return dp

        start, end = moves(op.start), moves(op.end)
        self._clock = end
        if not start and not end:
            return None
        x0 = np.array([before.variables[k] for k in states], dtype=float)
        x1 = np.array([after.variables[k] for k in states], dtype=float)
        return (
            start,
            pd.Series(_rhs(model, x0, states, clock[0]), index=states),
            end,
            pd.Series(_rhs(model, x1, states, clock[1]), index=states),
        )

    def step(
        self,
        model: DynamicModel,  # noqa: ARG002
        before: Checkpoint,
        after: Checkpoint,
        op: Op,
    ) -> None:
        """Record a bookkeeping op (where cotangents go, which values apply)."""
        if isinstance(op, Restart):
            self._t = 0.0
            self._clock = {}
        elif isinstance(op, Push):
            self._depth += 1
        elif isinstance(op, Pop):
            self._depth -= 1
        self.records.append(OpRecord(op, before, after))

    def emit(self, cp: Checkpoint, op: Emit) -> None:
        """Record where the run's output rows (cotangents) go."""
        moved: dict[str, float] = {}
        if op.keep is None and self._depth == 0:
            # the output offset moves on by the run's end (`Executor.run`)
            moved = {k: v for k, v in self._clock.items() if v != 0}
            self._moves = self._moves or bool(moved)
        self.records.append(OpRecord(op, cp, cp, moved=moved))


###############################################################################
# Executor
###############################################################################


def _raw(m: DynamicModel) -> dict[str, Any]:
    """Parameter values or initial assignments, without evaluating the model."""
    return {k: p.value for k, p in m.get_raw_parameters().items()}


def _set_parameters(model: DynamicModel, op: SetValues) -> list[str]:
    """The free model parameters `op` sets, by name."""
    ids = Ids.of(model)
    free = model.get_parameter_values()
    return [n for k in op.parameters if (n := ids.name(k)) in free]


def _sync(m: DynamicModel, parameters: Mapping[str, float], *, free: bool) -> None:
    """Set `parameters` in `m` where they differ.

    With `free`, only against the free parameters' values
    (`get_parameter_values`). An initial assignment is never replaced: a
    checkpoint carries its value, which is stale once a parameter it reads
    is set, and the model recomputes it anyway.
    """
    raw = _raw(m)
    current = dict(m.get_parameter_values()) if free else raw
    if changed := {
        k: np.float64(v)
        for k, v in parameters.items()
        if (k in current or free)
        and isinstance(raw.get(k, 0.0), (int, float))
        and current.get(k) != v
    }:
        m.update_parameters(changed)


class ScenarioFailed(Exception):
    """A scenario's simulation failed.

    Attributes
    ----------
    cause
        The simulator's error, if there was one

    """

    def __init__(self, msg: str, cause: object = None) -> None:
        """Fail with `msg`, caused by the simulator's error `cause`."""
        super().__init__(msg)
        self.cause = cause

    def of(self, scenario: str) -> ScenarioFailed:
        """The same failure, named by its scenario."""
        return ScenarioFailed(f"{scenario}: {self}", cause=self.cause)


class NoEventSensitivities(ValueError):
    """The sensitivities of a model with events can't be carried: only C has them."""


class Executor:
    """Runs op trees on one base model with the Python integrators.

    The only op semantics (#288 Phase 2a): values, forward sensitivities
    (fit conditions) and adjoint records all run here, through the carrier.

    Parameters
    ----------
    model
        The base model; edits work on copies
    integrator
        Integrator of every scenario, or a function of the scenario giving it
    carrier
        What to carry besides values: None (values only, `NoDerivatives()`),
        forward sensitivities or adjoint records
    in_place
        Run the unedited structure on `model` itself, with only its free
        parameter values (a fit's working copy, which the caller restores),
        instead of on an IEEE copy; variables it doesn't have are ignored
    native
        Let `execute` run eligible value-only trees, and `run` nodes carrying
        forward sensitivities, of a `Native` integrator in mxl-solvers' C
        op-tree executor (`_native_tree`); False runs everything in Python
        (the reference)
    on_python
        Called with a scenario's name and the reason for every node carrying
        forward sensitivities that runs in Python although `native`

    """

    def __init__(
        self,
        model: DynamicModel,
        integrator: Callable[[Scenario], IntegratorType],
        *,
        carrier: DerivativeCarrier | None = None,
        in_place: bool = False,
        native: bool = True,
        on_python: Callable[[str, str], None] | None = None,
    ) -> None:
        """Run scenarios of `model`."""
        self.model = model
        self.integrator = integrator
        self.carrier: DerivativeCarrier = (
            NoDerivatives() if carrier is None else carrier
        )
        if isinstance(self.carrier, ForwardCarrier):
            self.carrier.at_defaults = self.at_defaults
        self.in_place = in_place
        self.native = native
        self.on_python = on_python
        self._models: dict[Structure, DynamicModel] = {}
        self._defaults: dict[Structure, Checkpoint] = {}
        self._data: Mapping[str, tuple[float, ...]] = {}

    # Models ###################################################################

    def model_for(self, structure: Structure) -> DynamicModel:
        """A working copy of the base model with `structure`'s edits (cached).

        The base model itself is never changed (except `in_place`, for the
        unedited structure); working copies take the values of each op, so
        their defaults are captured when they are created.
        """
        if (m := self._models.get(structure)) is None:
            if self.in_place and not structure:
                m = self.model
                parameters = dict(m.get_parameter_values())
            else:
                edits = [json.loads(e) for e in structure]
                m = ieee_copy(apply_edits(self.model, edits, self._data))
                parameters = parameter_values(m)
            self._models[structure] = m
            with np.errstate(all="ignore"):
                variables = dict(m.get_initial_conditions())
            self._defaults[structure] = Checkpoint(
                offset=0.0,
                variables=variables,
                parameters=parameters,
                structure=structure,
            )
        return m

    def initial(self, structure: Structure = ()) -> Checkpoint:
        """The checkpoint of the (edited) model's own values at t = 0."""
        self.model_for(structure)
        return self._defaults[structure]

    def prepare(self, ops: Iterable[Op]) -> None:
        """Create the structures `ops` switch to, at the base model's own values.

        An `in_place` base model takes the values `SetValues` sets, which
        must not become the defaults of a structure created after it.
        """
        for op in ops:
            if isinstance(op, Edit):
                self.model_for(op.structure)

    @contextmanager
    def at_defaults(self, m: DynamicModel) -> Iterator[None]:
        """The structure's model `m` at its default parameter values meanwhile."""
        [structure] = [k for k, v in self._models.items() if v is m]
        base = self.in_place and m is self.model
        current = dict(m.get_parameter_values()) if base else parameter_values(m)
        self._sync(m, self._defaults[structure].parameters)
        try:
            yield
        finally:
            self._sync(m, current)

    def _sync(self, m: DynamicModel, parameters: Mapping[str, float]) -> None:
        _sync(m, parameters, free=self.in_place and m is self.model)

    # Ops ######################################################################

    def run(
        self,
        node: TreeNode,
        checkpoint: Checkpoint,
        out: dict[str, list[pd.DataFrame]] | None,
        *,
        record: bool | None = None,
    ) -> Checkpoint:
        """Execute one node's ops from `checkpoint`; append output to `out`.

        `record` (default: whether there is an `out`) tells the carrier that
        the node's output is wanted; `out` only takes value frames of
        `NoDerivatives` runs.
        """
        s = node.scenario
        self._data = s.data
        c = self.carrier
        c.recording = out is not None if record is None else record
        if isinstance(c, ForwardCarrier) and self.native:
            # mxl-solvers' op-tree executor for what it can run (#296)
            from mxlpy.analysis import _native_tree  # noqa: PLC0415
            from mxlpy.integrators._native.compiled import (  # noqa: PLC0415
                NativeUnsupported,
            )

            try:
                return _native_tree.run_forward(self, node, checkpoint)
            except NativeUnsupported as e:
                self._refuse_events(node, checkpoint, str(e))
                _LOGGER.debug("Scenario %s runs in Python: %s", s.name, e)
                if self.on_python is not None:
                    self.on_python(s.name, str(e))
        elif isinstance(c, ForwardCarrier):
            self._refuse_events(node, checkpoint, "they run in Python")
        cp = checkpoint
        t = 0.0
        simulated = False
        for op in node.ops:
            before = cp
            match op:
                case Edit(structure=structure):
                    cp = self._edit(cp, structure)
                case SetValues():
                    cp = self._set(cp, op)
                    m = self.model_for(cp.structure)
                    self._sync(m, cp.parameters)
                    c.set_values(m, before, cp, op)
                    continue
                case Push():
                    cp = replace(cp, stack=(*cp.stack, dict(cp.parameters)))
                case Pop():
                    cp = replace(cp, parameters=cp.stack[-1], stack=cp.stack[:-1])
                    self._sync(self.model_for(cp.structure), cp.parameters)
                case Restart():
                    t, simulated = 0.0, False
                case IntegrateTo() | ToSteadyState():
                    cp = self._integrate(s, cp, op)
                    simulated = True
                    if isinstance(op, IntegrateTo):
                        t = float(op.t_end)
                    continue
                case Emit():
                    if not simulated:
                        msg = f"{s.name}: nothing was simulated"
                        raise ScenarioFailed(msg)
                    try:
                        c.emit(cp, op)
                    except ScenarioFailed as e:
                        raise e.of(s.name) from e
                    if out is not None and isinstance(c, NoDerivatives):
                        self._output(s, op, out)
                    end = op.keep[-1] if op.keep is not None else t
                    cp = replace(cp, offset=cp.offset + float(end))
                    continue
                case EmitState(scenario=name):
                    if out is not None:
                        out.setdefault(name, []).append(self._state_frame(cp))
                case Discard():
                    pass
            c.step(self.model_for(cp.structure), before, cp, op)
        return cp

    def _refuse_events(self, node: TreeNode, cp: Checkpoint, why: str) -> None:
        """Raise if `node` would carry sensitivities through events in Python."""
        structures = {cp.structure}
        structures |= {op.structure for op in node.ops if isinstance(op, Edit)}
        if any(model_events(self.model_for(k)) for k in structures):
            msg = f"the model has events and {why}"
            raise NoEventSensitivities(msg)

    def _edit(self, cp: Checkpoint, structure: Structure) -> Checkpoint:
        if structure == cp.structure:
            return cp
        self.model_for(structure)
        defaults = self._defaults[structure].variables
        parameters = self._defaults[structure].parameters
        return replace(
            cp,
            structure=structure,
            variables={k: cp.variables.get(k, v) for k, v in defaults.items()},
            parameters={k: cp.parameters.get(k, v) for k, v in parameters.items()},
        )

    def _set(self, cp: Checkpoint, op: SetValues) -> Checkpoint:
        m = self.model_for(cp.structure)
        ids = Ids.of(m)
        known = set(cp.parameters)
        in_force = cp.parameters
        if isinstance(self.carrier, NoDerivatives):
            # expressions read what the run's events assigned, as in C
            in_force = {**in_force, **self.carrier.event_values()}
        parameters = {
            ids.name(k): evaluate_value(v, in_force, cp.variables, ids)
            for k, v in op.parameters.items()
        }
        variables = {
            ids.name(k): evaluate_value(v, in_force, cp.variables, ids)
            for k, v in op.variables.items()
        }
        if unknown := sorted(set(parameters) - known):
            if not (self.in_place and m is self.model):
                msg = f"Unknown parameters {unknown}"
                raise KeyError(msg)
            # a fit's model: initial assignments aren't among the free values
            self._check_parameters(m, unknown)
        new_parameters = {**cp.parameters, **parameters}
        new_variables = dict(cp.variables)
        if op.initialise:
            self._sync(m, new_parameters)
            with np.errstate(all="ignore"):
                new_variables = dict(m.get_initial_conditions())
            self._sync(m, cp.parameters)
        if unknown := sorted(set(variables) - set(new_variables)):
            if not (self.in_place and m is self.model):
                msg = f"Unknown variables {unknown}"
                raise KeyError(msg)
            # a fit's model ignores them, e.g. hidden states of another model
            variables = {k: v for k, v in variables.items() if k in new_variables}
        new_variables |= variables
        return replace(cp, parameters=new_parameters, variables=new_variables)

    @staticmethod
    def _check_parameters(m: DynamicModel, names: list[str]) -> None:
        if unknown := [k for k in names if k not in m.get_parameter_names()]:
            msg = f"Unknown parameters {unknown}"
            raise KeyError(msg)

    def _integrate(
        self, s: Scenario, cp: Checkpoint, op: IntegrateTo | ToSteadyState
    ) -> Checkpoint:
        m = self.model_for(cp.structure)
        self._sync(m, cp.parameters)
        try:
            cp, _ = self.carrier.integrate(m, cp, op, self.integrator(s))
        except ScenarioFailed as e:
            raise e.of(s.name) from e
        return cp

    def _output(
        self, s: Scenario, op: Emit, out: dict[str, list[pd.DataFrame]]
    ) -> None:
        """The run's output frame (`NoDerivatives`), at `keep`, on the output clock."""
        assert isinstance(self.carrier, NoDerivatives)  # noqa: S101
        assert self.carrier.result is not None  # noqa: S101
        res, offset = self.carrier.result
        df = res.get_combined()
        if s.return_rhs:
            df = pd.concat(
                [df, res.get_right_hand_side().add_prefix("ddt.")],  # type: ignore[union-attr]
                axis=1,
            )
        if s.steady_state:
            df.index = pd.Index([0.0] * len(df), dtype=float)
        elif op.keep is not None:
            df = df.reindex(pd.Index(op.keep, dtype=float), method="nearest")
        df.index = df.index + offset
        frames = out.setdefault(op.scenario, [])
        frames.append(df if op.first or not frames else df.iloc[1:])

    def _state_frame(self, cp: Checkpoint) -> pd.DataFrame:
        m = self.model_for(cp.structure)
        self._sync(m, cp.parameters)
        names = m.get_variable_names()
        variables = pd.DataFrame(
            [[cp.variables[k] for k in names]], index=[cp.offset], columns=names
        )
        sim = Simulation(
            model=m,  # type: ignore[arg-type]
            raw_variables=[variables],
            raw_parameters=[m.get_addressable_values()],
        )
        return sim.get_combined()

    # Trees ####################################################################

    def execute(
        self,
        roots: list[TreeNode],
        report: set[str] | None = None,
    ) -> dict[str, pd.DataFrame | None]:
        """Execute op trees; a scenario's output by name (None if it failed).

        A failed scenario with `allowFailure` gives None, its continuations too;
        any other failure raises. Output frames are those of `NoDerivatives`;
        other carriers hold their own results. With `native`, value-only trees of
        a `Native` integrator run in mxl-solvers' C op-tree executor
        (`_native_tree.run`, #296); the rest here.
        """
        out: dict[str, list[pd.DataFrame]] = {}
        failed: set[str] = set()

        def walk(node: TreeNode, cp: Checkpoint | None) -> None:
            s = node.scenario
            end: Checkpoint | None = None
            if cp is not None:
                try:
                    end = self.run(node, cp, out)
                except ScenarioFailed:
                    if not s.allow_failure:
                        raise
                    _LOGGER.debug("Scenario %s failed", s.name, exc_info=True)
            if end is None:
                failed.add(s.name)
                out.pop(s.name, None)
            for child in node.children:
                walk(child, end)

        if isinstance(self.carrier, NoDerivatives) and self.native:
            # mxl-solvers' op-tree executor for what it can run (#296)
            from mxlpy.analysis import _native_tree  # noqa: PLC0415

            roots = _native_tree.run(self, roots, out, failed)
        for root in roots:
            walk(root, self.initial())
        names = report if report is not None else set(out) | failed
        return {
            name: None if name in failed else pd.concat(out[name], axis=0)
            for name in names
            if name in out or name in failed
        }
