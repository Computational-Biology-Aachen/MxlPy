# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Op trees in compiled code: mxl-solvers' op-tree executor (#296, #288 Phase 1).

`Executor.execute` hands value-only trees (`NoDerivatives`) of a `Native`
integrator to `run`: one `mxn_run_tree` call (mxlpy-native, or MxlPy's
solvers.wasm) per integrator runs every root with its `from`
continuations, each shared prefix once. The C executor mirrors the Python
one op by op (`_ops.Executor.run`); `Lowering` is the one lowering of
trees, forward-sensitivity nodes and fits (`fit._native_tree`). Every
structure of a tree is compiled to its own model handle before the call,
and an `Edit` below a root is a SWITCH op: a gather by name from the
current structure's model to the target's (`Executor._edit`: kept names
keep their values, added ones take the frozen defaults; variables only
from variables, parameters only from parameters, #299). The host expands
every `IntegrateTo` into the grid of output points the Python `Simulator`
would record and compiles every `SetValues` expression over the incoming
state (`init.` / `param.`) into a function the executor calls.

The one part of a tree that stays in Python: each root's leading `Edit`
and `initialise` `SetValues` (`_root_start`), as the initial values need
the model's initial assignments; the C call starts from its checkpoint.

`Executor.run` hands nodes carrying forward sensitivities (`ForwardCarrier`,
fit conditions) to `run_forward`: one call per node with S and dp/dθ, every
`SetValues` through compiled values and gradients, every SWITCH carrying
the S / dp/dθ rows of kept names and the default rows of added ones,
steady states by the implicit function theorem with the model's conserved
totals; the rows are replayed through the carrier, so its results are made
as in Python.

The Python executor stays the reference and the fallback. Every reason a
tree or node runs there (logged at debug level), each tested in
tests/analysis/test_op_tree_forward.py:

| where              | reason                                                       |
|--------------------|--------------------------------------------------------------|
| both               | not a `Native` integrator (or `NativeOrScipy`), a method     |
|                    | other than Radau / LSODA / CVODE BDF / Adams, no backend     |
| both               | analytic or reused Jacobians (C differences every step)      |
| both               | Native can't lower the model (arrays, data), its events or a |
|                    | scenario value                                               |
| `run_forward`      | the model's events can't be differentiated (then no Python   |
|                    | executor can: the caller falls back to finite differences)   |
| both               | `NativeOrScipy` and a node failed (Scipy repeats it)         |
| both               | C refuses the tree (OT_BAD_TREE): a SWITCH with rows pending |
|                    | (a run continuing across an `Edit`) or a `Push` open across  |
|                    | it; an added name without a default                          |
| `eligible`         | the scenario returns its right-hand side                     |
| `eligible`         | a steady state with delayed events (Python raises)           |
| `eligible`         | scenarios of one tree with different integrators             |
| `run`              | a zero-length `IntegrateTo` (`Simulator` refuses it);        |
|                    | `initialise` below a root; checkpoint names the compiled     |
|                    | model doesn't have (several roots of a refused call are      |
|                    | retried one call each)                                       |
| `run_forward`      | a moving step boundary whose row isn't a constant before the |
|                    | call (`duration_gradient`): a duration over the state, over  |
|                    | a parameter the node sets after its leading ops, or read     |
|                    | after an `Edit`                                              |
| `forward_eligible` | after the node's leading `Edit` / `SetValues`: `initialise`, |
|                    | a run continuing the parent's clock, unbalanced `Push` / `Pop`|
| `run_forward`      | a later `SetValues` of a parameter an initial assignment     |
|                    | reads, or of an unknown name; an `Emit` without a run;       |
|                    | `t_eval` out of order, before the step or ending before it   |
| `run_forward`      | C fails the node with a bad tree, an unsupported op, dp/dθ   |
|                    | of a parameter without a direction (OT_CHAIN, e.g. across a  |
|                    | SWITCH), or a singular steady-state system (no conserved     |
|                    | totals: ODE models)                                          |
|                    | (Native's other failures fail the scenario, as in Python)    |
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import sympy

from mxlpy._computed_names import _assigned_parameters, _computed_from
from mxlpy.analysis._model import Ids, value_gradient
from mxlpy.analysis._ops import (
    Checkpoint,
    Discard,
    Edit,
    Emit,
    EmitState,
    ForwardCarrier,
    IntegrateTo,
    NoDerivatives,
    Op,
    Pop,
    Push,
    Restart,
    ScenarioFailed,
    SetValues,
    ToSteadyState,
    TreeNode,
    _plus,
)
from mxlpy.integrators._events import event_parameters, model_events
from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    backend_module,
    cached,
    library,
    lower_checked,
)
from mxlpy.simulation import Simulation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.analysis._ops import Executor
    from mxlpy.analysis._spec import Value
    from mxlpy.integrators._native.events import CompiledEvents
    from mxlpy.integrators._native.lower import Lowered
    from mxlpy.integrators.abstract import IntegratorType
    from mxlpy.types import DynamicModel

__all__ = ["eligible", "forward_eligible", "run", "run_forward", "value_function"]

_LOGGER = logging.getLogger(__name__)

# op_tree.h
OT_SET, OT_RESTART, OT_INTEGRATE, OT_STEADY = 0, 1, 2, 3
OT_PUSH, OT_POP, OT_EMIT, OT_EMIT_STATE, OT_DISCARD, OT_SWITCH = 4, 5, 6, 7, 8, 9
OT_NODE_RECORD, OT_NODE_CHECKPOINT = 1, 2
OT_SS_WINDOWS, OT_SS_SENS_IFT = 0, 0
OT_OK, OT_SKIPPED = 0, 1
_STATUS = {
    -100: "the steady state wasn't reached",
    -101: "out of memory",
    -102: "a bad op tree",
    -103: "unsupported",
    -104: "a parameter without a sensitivity direction moved",
    -105: "a singular steady-state Jacobian",
    -106: "non-finite values",
    -107: "Pop without Push",
    -108: "the tape exceeds max_tape_bytes",
    -110: "the events trigger each other without end",
    -111: "too many events",
    -112: "an event with an invalid delay or value",
    -113: "an event's trigger only touches zero, so its time has no derivative",
    -114: "events at the same time that depend on each other move differently",
    -115: "an event on the way to the steady state, which has no adjoint",
}
# Native's methods as mxl-solvers' solver ids (also the compiled fit's)
SOLVERS = {"Radau": 0, "LSODA": 3, "CVODE_BDF": 4, "CVODE_Adams": 5}
# `Simulator.simulate(t_end)` without `steps`: Native's 100 points
_DEFAULT_POINTS = 100


###############################################################################
# SetValues expressions as compiled functions
###############################################################################

_SYMPY_UNARY: dict[str, Callable[[Any], Any]] = {
    "Abs": sympy.Abs,
    "Exp": sympy.exp,
    "Ln": sympy.log,
    "Sin": sympy.sin,
    "Cos": sympy.cos,
    "Tan": sympy.tan,
    "Asin": sympy.asin,
    "Acos": sympy.acos,
    "Atan": sympy.atan,
    "Sinh": sympy.sinh,
    "Cosh": sympy.cosh,
    "Tanh": sympy.tanh,
    "Floor": sympy.floor,
    "Ceiling": sympy.ceiling,
}


def _to_sympy(node: Mapping[str, Any], resolve: Callable[[str], Any]) -> Any:
    """A scalar scenario expression as sympy; `NativeUnsupported` for other nodes."""

    def ev(n: Mapping[str, Any]) -> Any:
        return _to_sympy(n, resolve)

    t = node["type"]
    children: list[Mapping[str, Any]] = node.get("children", [])
    match t:
        case "Num":
            return sympy.Float(float(node["value"]))
        case "Name":
            return resolve(str(node["value"]))
        case "Pi":
            return sympy.pi
        case "E":
            return sympy.E
        case "Pow":
            return ev(node["left"]) ** ev(node["right"])
        case "Log":
            return sympy.log(ev(node["child"])) / sympy.log(ev(node["base"]))
        case "Sqrt":
            return ev(node["child"]) ** (1 / ev(node["base"]))
        case "Add":
            return sympy.Add(*map(ev, children))
        case "Mul":
            return sympy.Mul(*map(ev, children))
        case "Minus":
            values = list(map(ev, children))
            if len(values) == 1:
                return -values[0]
            return values[0] - sympy.Add(*values[1:])
        case "Divide":
            out = ev(children[0])
            for c in children[1:]:
                out = out / ev(c)
            return out
        case "Max":
            return sympy.Max(*map(ev, children))
        case "Min":
            return sympy.Min(*map(ev, children))
        case _ if (f := _SYMPY_UNARY.get(t)) is not None:
            return f(ev(node["child"]))
    msg = f"a scenario value uses a {t} node"
    raise NativeUnsupported(msg)


@dataclass
class ValueFunction:
    """Compiled `(x, p) -> values` of expressions, and its gradient [d/dx, d/dp] per output."""

    value: Any
    gradient: Any | None


def value_function(
    low: Lowered,
    values: list[Value],
    ids: Ids,
    var_names: list[str],
    backend: str,
    *,
    gradient: bool = False,
) -> ValueFunction:
    """Compile scenario values over the incoming state (`init.`) and parameters (`param.`).

    The function has the model's signature (`n, t, y, out, p`); its gradient
    (with `gradient`) gives, per value, its derivatives to every state, then
    to every compiled parameter: the layout mxl-solvers' SET op chains S and
    dp/dθ through (op_tree.h `OtValueFn`).
    """

    def resolve(ref: str) -> Any:
        scope, _, rest = ref.partition(".")
        name = ids.name(rest)
        if scope == "init" and name in var_names:
            return sympy.Symbol(f"y{var_names.index(name)}")
        if scope == "param" and name in low.par_names:
            return sympy.Symbol(f"p{low.par_names.index(name)}")
        msg = f"Unknown reference {ref!r} in a scenario value"
        raise KeyError(msg)

    exprs = [
        sympy.Float(float(v)) if isinstance(v, (int, float)) else _to_sympy(v, resolve)  # type: ignore[arg-type]
        for v in values
    ]
    return compile_values(low, exprs, backend, gradient=gradient)


def compile_values(
    low: Lowered, exprs: list[Any], backend: str, *, gradient: bool = False
) -> ValueFunction:
    """Compile sympy expressions over `y{i}` / `p{k}` (see `value_function`)."""
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415
    from mxlpy.integrators._native.lower import Lowered  # noqa: PLC0415

    outputs = Lowered(n=low.n, par_names=low.par_names, assignments=[], dydt=exprs)
    module = backend_module(backend)
    try:
        value = module.compile_model(outputs)
        grad = (
            module.compile_model(
                differentiate.gradients(outputs, list(range(len(low.par_names))))
            )
            if gradient
            else None
        )
    except Exception as e:
        msg = f"a scenario value can't be compiled ({e})"
        raise NativeUnsupported(msg) from e
    return ValueFunction(value, grad)


###############################################################################
# The wire format
###############################################################################


@dataclass
class Wire:
    """One `mxn_run_tree` call's tree (op_tree.h `OtTree`), filled by `Lowering`.

    `node_model[k]`: the model (index into the call's models) node k starts
    in; a SWITCH op moves it to another.
    """

    parent: list[int] = field(default_factory=list)
    node_model: list[int] = field(default_factory=list)
    flags: list[int] = field(default_factory=list)
    op_start: list[int] = field(default_factory=list)
    op_count: list[int] = field(default_factory=list)
    op_code: list[int] = field(default_factory=list)
    op_iarg: list[int] = field(default_factory=list)
    op_darg: list[int] = field(default_factory=list)
    iargs: list[int] = field(default_factory=list)
    dargs: list[float] = field(default_factory=list)
    # -1, or an INTEGRATE's moving step boundary rows: offset into dargs
    op_tau: list[int] = field(default_factory=list)

    def op(self, code: int, iargs: list[int] = (), dargs: list[float] = ()) -> int:  # type: ignore[assignment]
        """Append an op; its index."""
        self.op_code.append(code)
        self.op_iarg.append(len(self.iargs))
        self.op_darg.append(len(self.dargs))
        self.op_tau.append(-1)
        self.iargs += list(iargs)
        self.dargs += [float(d) for d in dargs]
        return len(self.op_code) - 1

    def set_tau(
        self, o: int, start: np.ndarray, end: np.ndarray, offset: np.ndarray
    ) -> None:
        """Op o's dτ_start / dθ, dτ_end / dθ and dO / dθ (op_tree.h `op_tau`)."""
        self.op_tau[o] = len(self.dargs)
        self.dargs += [float(d) for d in (*start, *end, *offset)]

    def models_of(self) -> tuple[list[int], list[int]]:
        """The model at each op (a SWITCH: the one it leaves) and at each node's end.

        op_tree.h `ot_models_of`: rows have their op's model's sizes, a
        checkpoint its node's end model's.
        """
        op_model = [0] * len(self.op_code)
        end = list(self.node_model)
        for k, start in enumerate(self.node_model):
            current = start
            for o in range(self.op_start[k], self.op_start[k] + self.op_count[k]):
                op_model[o] = current
                if self.op_code[o] == OT_SWITCH:
                    current = self.iargs[self.op_iarg[o]]
            end[k] = current
        return op_model, end


def integrate_grid(op: IntegrateTo, t_start: float, *, first: bool) -> list[float]:
    """The run-clock times `Simulator` records for `op` from `t_start`.

    A run's first op records its start too; later ones skip it (`skipfirst`).
    """
    if op.t_eval is None:
        n = _DEFAULT_POINTS if op.steps is None else op.steps + 1
        grid = [float(t) for t in np.linspace(t_start, float(op.t_end), n)]
    else:
        grid = [float(t) for t in op.t_eval]
        if grid[0] != t_start:
            grid.insert(0, t_start)
    return grid if first else grid[1:]


def _forward_grid(op: IntegrateTo, t: float) -> list[float]:
    """The run-clock times `ForwardCarrier.integrate` records for `op` from `t`."""
    if op.t_eval is not None:
        times = [float(v) for v in op.t_eval]
    elif op.steps is not None:
        times = [float(v) for v in np.linspace(t, float(op.t_end), op.steps + 1)]
    else:
        times = [float(op.t_end)]
    if not times or times[0] != t:
        times.insert(0, t)
    if times[0] < t or any(b < a for a, b in itertools.pairwise(times)):
        msg = "time points before the step's start or out of order"
        raise NativeUnsupported(msg)
    if times[-1] != float(op.t_end):
        msg = "time points that end before the step"
        raise NativeUnsupported(msg)
    return times


@dataclass
class _Model:
    """One structure's compiled model and its call-local functions.

    `parameters`: the names a checkpoint of the structure carries (a SET
    may set them, a SWITCH keeps them); `defaults_x` / `defaults_p`: the
    values of the names a SWITCH to it adds (`Executor._edit`'s defaults).
    `events`: its compiled events, with gradients after `model_sens`.
    """

    m: Any
    structure: tuple[str, ...]
    low: Lowered
    var_names: list[str]
    ids: Ids
    rhs: Any
    fns: list[ValueFunction] = field(default_factory=list)
    parameters: set[str] = field(default_factory=set)
    defaults_x: dict[str, float] = field(default_factory=dict)
    defaults_p: dict[str, float] = field(default_factory=dict)
    entry: Any = None
    events: CompiledEvents | None = None


type Mode = Literal["values", "forward", "fit", "adjoint"]


@dataclass
class _NodeInfo:
    """A lowered tree node: where its output goes, what it ran."""

    tree: TreeNode
    k: int
    # its root's index among the call's roots
    root: int = 0
    # the model it ends in, and those whose rows it emits
    end: int = 0
    models: set[int] = field(default_factory=set)
    # op index -> the Emit it ends (scenario output), the EmitState it records
    emits: dict[int, Emit] = field(default_factory=dict)
    states: dict[int, EmitState] = field(default_factory=dict)
    shifts: dict[int, float] = field(default_factory=dict)
    # every lowered op (a SWITCH: its Edit) by op index, to replay
    ops: list[tuple[int, Op]] = field(default_factory=list)
    # rows it emits; parameters set outside `pre` runs
    rows: int = 0
    set_names: set[str] = field(default_factory=set)
    # why C refuses one of its SWITCHes (rows pending, a Push open), if it does
    bad_switch: str | None = None
    # parameters any of its `SetValues` sets (`pre` runs included)
    set_any: set[str] = field(default_factory=set)
    # moving step boundaries (`Lowering.fill_tau`): per IntegrateTo, and the
    # output-time offset's terms at the node's end (its children start there)
    taus: list[_Tau] = field(default_factory=list)
    origin_end: list[tuple[Value, int]] = field(default_factory=list)
    # op index -> d (the run's clock at its end) / dθ of a moving end (`_replay`)
    clock_rows: dict[int, np.ndarray | None] = field(default_factory=dict)


@dataclass
class _Tau:
    """The terms of one IntegrateTo's moving boundaries, before `fill_tau`.

    Each term is a duration expression (`IntegrateTo.start` / `end`) with the
    model it is read in; `start` / `end` are on the run's clock, `offset`
    the run's start on the output clock (the ends of the node's earlier
    runs; empty in a `pre` run, as `ForwardCarrier._offset`). `seeded`:
    outside `pre` runs, so the output offset the node starts with
    (`ForwardCarrier._origin`) adds to it.
    """

    o: int
    start: list[tuple[Value, int]]
    end: list[tuple[Value, int]]
    offset: list[tuple[Value, int]]
    seeded: bool


def _moves_assigned(m: DynamicModel, op: SetValues) -> bool:
    """Whether the op sets a parameter an initial assignment of a parameter reads.

    Not one only derived parameters read: C computes those from the values in force.
    """
    ids = Ids.of(m)
    names = {ids.name(k) for k in op.parameters}
    sources = _computed_from(m)
    return any(names & set(sources[k]) for k in _assigned_parameters(m))


class Lowering:
    """Lowers op lists onto a `Wire`: one op per op, an `Edit` to a SWITCH.

    The one lowering of analysis trees (`run`), nodes with forward
    sensitivities (`run_forward`) and fits (`fit._native_tree`), which
    differ by `mode` only in their grids: `Simulator`'s (values), the
    carrier's (forward), the data's (fit, `grids`).

    `models`: the call's models, extended by `resolve(current, structure)`
    (the index of `structure`'s model, reached from model `current`).
    `switch_rows(source, target, added variables, added parameters)`: with
    `gradient`, the rows d default / dθ of a SWITCH's added names.
    `defaults_of(i)`: the model whose defaults a SWITCH to model i takes
    (default: model i).
    """

    def __init__(
        self,
        models: list[_Model],
        backend: str,
        *,
        resolve: Callable[[int, tuple[str, ...]], int],
        tolerance: float,
        rel_norm: bool,
        gradient: bool = False,
        mode: Mode = "values",
        switch_rows: Callable[[_Model, _Model, list[str], list[str]], list[Any]]
        | None = None,
    ) -> None:
        """Lower ops onto a new wire; `gradient`: SETs carry S and dp/dθ."""
        self.models = models
        self.backend = backend
        self.resolve = resolve
        self.tolerance = tolerance
        self.rel_norm = rel_norm
        self.gradient = gradient
        self.mode = mode
        self.switch_rows = switch_rows
        self.defaults_of: Callable[[int], _Model] = lambda i: self.models[i]
        self.wire = Wire()
        self.nodes: list[_NodeInfo] = []

    def _set(self, op: SetValues, model: int) -> None:
        """A SET: constants as (index, value), expressions by a compiled pre function."""
        mo = self.models[model]
        par_idx = {k: i for i, k in enumerate(mo.low.par_names)}
        var_idx = {k: i for i, k in enumerate(mo.var_names)}
        const_p: dict[int, float] = {}
        const_x: dict[int, float] = {}
        expr_p: list[tuple[int, Value]] = []
        expr_x: list[tuple[int, Value]] = []
        for table, idx, const, expr, kind in (
            (op.parameters, par_idx, const_p, expr_p, "parameters"),
            (op.variables, var_idx, const_x, expr_x, "variables"),
        ):
            for key, v in table.items():
                name = mo.ids.name(key)
                if name not in idx or (
                    kind == "parameters" and name not in mo.parameters
                ):
                    msg = f"Unknown {kind} [{name!r}]"
                    raise KeyError(msg)
                if isinstance(v, (int, float)):
                    const[idx[name]] = float(v)
                else:
                    expr.append((idx[name], v))
        pre = -1
        if expr_p or expr_x:
            values = [v for _, v in (*expr_p, *expr_x)]
            mo.fns.append(
                cached(
                    mo.m,
                    (
                        "op_tree_values",
                        self.backend,
                        self.gradient,
                        json.dumps(values, sort_keys=True),
                    ),
                    partial(
                        value_function,
                        mo.low,
                        values,
                        mo.ids,
                        mo.var_names,
                        self.backend,
                        gradient=self.gradient,
                    ),
                )
            )
            pre = len(mo.fns) - 1
        iargs = [pre, -1]
        iargs += [len(expr_p), *(i for i, _ in expr_p)]
        iargs += [len(expr_x), *(i for i, _ in expr_x)]
        iargs += [len(const_p), *const_p]
        iargs += [len(const_x), *const_x]
        iargs += [0, 0]
        self.wire.op(OT_SET, iargs, [*const_p.values(), *const_x.values()])

    def _switch(self, source: int, target: int) -> None:
        """A SWITCH: the gather of `Executor._edit` by name.

        Variables only from variables, parameters only from the parameters
        the checkpoint carries; added names take the target's defaults.
        """
        a, b = self.models[source], self.models[target]
        values = self.defaults_of(target)
        sx = {k: i for i, k in enumerate(a.var_names)}
        sp = {k: i for i, k in enumerate(a.low.par_names) if k in a.parameters}
        src_x = [sx.get(k, -1) for k in b.var_names]
        src_p = [sp.get(k, -1) for k in b.low.par_names]
        added_x = [k for k, i in zip(b.var_names, src_x, strict=True) if i < 0]
        added_p = [k for k, i in zip(b.low.par_names, src_p, strict=True) if i < 0]
        try:
            defaults = [values.defaults_x[k] for k in added_x]
            defaults += [values.defaults_p[k] for k in added_p]
        except KeyError as e:
            msg = f"an edit adds {e} without a default value"
            raise NativeUnsupported(msg) from e
        rows: list[float] = []
        if self.gradient:
            if self.switch_rows is None:
                msg = "a SWITCH without the rows of its defaults"
                raise NativeUnsupported(msg)
            for row in self.switch_rows(a, b, added_x, added_p):
                rows += [float(v) for v in row]
        self.wire.op(OT_SWITCH, [target, *src_x, *src_p], [*defaults, *rows])

    def node(
        self,
        tree: TreeNode,
        ops: list[Op],
        parent: int,
        model: int,
        *,
        record: bool,
        grids: Mapping[int, list[float]] | None = None,
        origin: list[tuple[Value, int]] | None = None,
    ) -> _NodeInfo:
        """Append a node with `ops`, starting in `model` (its parent's end model).

        `grids` (fit): the times each `IntegrateTo` (by index in `ops`)
        records, else its end. A SWITCH needs no rows pending and no `Push`
        open (else C refuses the tree, `info.bad_switch`). `origin`: the
        output-offset terms the node starts with (its parent's
        `info.origin_end`). Forward and adjoint nodes collect their moving
        step boundaries' terms (`info.taus`); `fill_tau` makes them rows.
        """
        w = self.wire
        k = len(w.parent)
        info = _NodeInfo(tree, k)
        w.parent.append(parent)
        w.node_model.append(model)
        w.flags.append(OT_NODE_RECORD if record else 0)
        w.op_start.append(len(w.op_code))
        current = model
        t, first, simulated = 0.0, True, False
        # rows of the run not yet handed on, ops since the last hand-on, Push depth;
        # the models of those rows (`info.models` only takes rows handed on, as
        # C's fit init does: a discarded `pre` run's model doesn't count)
        run, pending, depth = 0, False, 0
        run_models: set[int] = set()
        # the output offset's and the run clock's terms (`ForwardCarrier`'s
        # `_origin` / `_clock`, as expressions)
        offset_terms = list(origin or [])
        clock_terms: list[tuple[Value, int]] = []
        for i, op in enumerate(ops):
            at = len(w.op_code)
            match op:
                case Edit(structure=structure):
                    target = self.resolve(current, structure)
                    if target == current:
                        continue
                    if pending or depth:
                        info.bad_switch = info.bad_switch or (
                            "a Push open across an Edit"
                            if depth
                            else "rows pending at an Edit"
                        )
                    self._switch(current, target)
                    current = target
                case SetValues(initialise=True) if self.mode != "fit":
                    msg = "initialise below a root"
                    raise NativeUnsupported(msg)
                case SetValues():
                    self._set(op, current)
                    info.set_any |= {
                        self.models[current].ids.name(k) for k in op.parameters
                    }
                    m = self.models[current].m
                    if (
                        self.mode in ("forward", "adjoint")
                        and op.parameters
                        and _moves_assigned(m, op)
                    ):
                        msg = "a parameter an initial assignment reads is set"
                        raise NativeUnsupported(msg)
                    if depth == 0:
                        ids = self.models[current].ids
                        info.set_names |= {ids.name(k) for k in op.parameters}
                case Restart():
                    w.op(OT_RESTART)
                    t, first, simulated = 0.0, True, False
                    run, pending = 0, False
                    run_models = set()
                    clock_terms = []
                case IntegrateTo(start=start, end=end) if self.mode == "fit" and (
                    start is not None or end is not None
                ):
                    # the C fit moves θ with every t_end fixed: a host experiment
                    msg = "a moving step boundary"
                    raise NativeUnsupported(msg)
                case IntegrateTo(start=start, end=end):
                    grid = self._grid(op, i, t, first=first, grids=grids)
                    o = w.op(OT_INTEGRATE, [len(grid)], [float(op.t_end), *grid])
                    if self.mode in ("forward", "adjoint"):
                        own_start = [] if start is None else [(start, current)]
                        own_end = [] if end is None else [(end, current)]
                        base = offset_terms if depth == 0 else []
                        info.taus.append(
                            _Tau(o, own_start, own_end, base, seeded=depth == 0)
                        )
                        clock_terms = own_end
                    t, first, simulated = float(op.t_end), False, True
                    run, pending = run + len(grid), True
                    run_models.add(current)
                case ToSteadyState(tolerance=tol):
                    tolerance = self.tolerance if tol is None else float(tol)
                    at_end = int(self.mode == "values")
                    w.op(
                        OT_STEADY,
                        [OT_SS_WINDOWS, int(self.rel_norm), OT_SS_SENS_IFT, 1, at_end],
                        [tolerance, 0.0],
                    )
                    first, simulated = False, True
                    run, pending = run + 1, True
                    run_models.add(current)
                case Push():
                    w.op(OT_PUSH)
                    depth += 1
                case Pop():
                    w.op(OT_POP)
                    depth -= 1
                case Emit(keep=keep):
                    if not simulated and self.mode != "values":
                        msg = "an Emit without a simulation"
                        raise NativeUnsupported(msg)
                    shift = float(keep[-1]) if keep is not None else t
                    if keep is None and depth == 0:
                        # the output offset moves on by the run's end
                        offset_terms = [*offset_terms, *clock_terms]
                    e = w.op(OT_EMIT, [], [shift])
                    info.emits[e] = op
                    info.shifts[e] = shift
                    info.rows += run
                    info.models |= run_models
                    run, pending = 0, False
                    run_models = set()
                case EmitState() if self.mode in ("values", "adjoint") or (
                    self.mode == "fit" and record
                ):
                    e = w.op(OT_EMIT_STATE)
                    info.states[e] = op
                    info.rows += 1
                    info.models.add(current)
                case EmitState():
                    pass
                case Discard():
                    w.op(OT_DISCARD)
                    run, pending = 0, False
                    run_models = set()
            if len(w.op_code) > at:
                info.ops.append((at, op))
        w.op_count.append(len(w.op_code) - w.op_start[-1])
        info.end = current
        info.origin_end = offset_terms
        self.nodes.append(info)
        return info

    def fill_tau(
        self,
        row_of: Callable[[Value, int, _NodeInfo], np.ndarray],
        n_wrt: int,
        seed: np.ndarray | None = None,
    ) -> None:
        """The moving step boundaries' rows d τ / dθ into the wire (`op_tau`).

        `row_of(expr, model, info)`: d (a duration expression read in
        `model`) / dθ, the n_wrt directions of the call; it raises
        `NativeUnsupported` for a row that isn't a constant known before the
        call. `seed`: the output offset's row the nodes start with (outside
        `pre` runs). Each IntegrateTo's S -= f dτ_start, S += f dτ_end and
        its rows' -f dO are `ForwardCarrier.integrate`'s (the block is written
        if any of the three is given); `info.clock_rows` its run-clock end.
        """

        def total(terms: list[tuple[Value, int]], info: _NodeInfo) -> np.ndarray | None:
            rows = [row_of(e, k, info) for e, k in terms]
            return np.sum(rows, axis=0) if rows else None

        for info in self.nodes:
            for tau in info.taus:
                end = total(tau.end, info)
                rows = [
                    total(tau.start, info),
                    end,
                    _plus(seed if tau.seeded else None, total(tau.offset, info)),
                ]
                info.clock_rows[tau.o] = end
                if any(r is not None for r in rows):
                    zero = np.zeros(n_wrt)
                    self.wire.set_tau(tau.o, *(zero if r is None else r for r in rows))

    def _grid(
        self,
        op: IntegrateTo,
        i: int,
        t: float,
        *,
        first: bool,
        grids: Mapping[int, list[float]] | None,
    ) -> list[float]:
        """The times an `IntegrateTo` records, by `mode`."""
        if self.mode == "fit":
            return list((grids or {}).get(i, [float(op.t_end)]))
        if self.mode in ("forward", "adjoint"):
            return _forward_grid(op, t)
        end = float(op.t_end if op.t_eval is None else op.t_eval[-1])
        if end <= t:
            # `Simulator` refuses it (a failed scenario in Python); the C
            # executor would record the carried state
            msg = "a zero-length IntegrateTo"
            raise NativeUnsupported(msg)
        return integrate_grid(op, t, first=first)


###############################################################################
# Eligibility
###############################################################################


def lowered(m: Any) -> Lowered:
    """The model lowered for Native (`lower_checked`), once per structure."""
    return cached(m, ("op_tree_lowered",), lambda: lower_checked(m, [])[0])


def _root_structure(root: TreeNode) -> tuple[str, ...]:
    match root.ops:
        case [Edit(structure=structure), *_]:
            return structure
    return ()


def _tree_structures(root: TreeNode) -> set[tuple[str, ...]]:
    """Every structure of `root`'s tree."""
    found = {_root_structure(root)}
    stack = [root]
    while stack:
        node = stack.pop()
        found |= {op.structure for op in node.ops if isinstance(op, Edit)}
        stack += node.children
    return found


@dataclass(frozen=True)
class Settings:
    """How a tree's scenarios integrate in the C executor.

    `fallback`: the integrator is `NativeOrScipy`, whose failed Native solves
    Scipy repeats; a root tree with a failed node then runs in Python.
    `analytic_jacobian` / `reuse_jacobian`: Native options the C executor
    doesn't run (`eligible` sends such trees to Python); the compiled fit
    ignores them, as before.
    """

    backend: str
    solver: int
    rtol: float
    atol: float
    nmax: int = 0
    fallback: bool = False
    analytic_jacobian: bool = False
    reuse_jacobian: bool = False


def solver_settings(integrator: IntegratorType) -> Settings:
    """The C executor's settings of a `Native`, `Auto` or `NativeOrScipy` integrator.

    Raises `NativeUnsupported` for other integrators and methods, and without
    a Native backend installed (its install hint).
    """
    from mxlpy.analysis._integrator import (  # noqa: PLC0415
        NativeOrScipy,
        radau5_tolerances,
    )
    from mxlpy.forward_sensitivities._core import _unwrap  # noqa: PLC0415
    from mxlpy.integrators import Auto  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import (  # noqa: PLC0415
        native_module,
        native_options,
    )

    native = native_module()
    Native, _pick_backend = native.Native, native._pick_backend  # noqa: SLF001
    base, keywords = _unwrap(integrator)
    kwargs = cast("dict[str, Any]", keywords)
    get: Callable[[str], Any]
    if base is NativeOrScipy or base is Auto:
        if base is Auto:
            method = "CVODE_BDF"
            rtol = float(kwargs.get("rtol", Auto.rtol))
            atol = float(kwargs.get("atol", Auto.atol))
        else:
            method = str(kwargs["method"])
            rtol, atol = float(kwargs["rtol"]), float(kwargs["atol"])
        if method == "Radau":
            rtol, atol = radau5_tolerances(rtol, atol)
        try:
            backend = _pick_backend()
        except ImportError as e:
            raise NativeUnsupported(str(e)) from e
        fallback = base is NativeOrScipy
        get = partial(getattr, Native)
    else:
        backend, get = native_options(integrator)
        method, rtol, atol = str(get("method")), float(get("rtol")), float(get("atol"))
        fallback = False
    if method not in SOLVERS:
        msg = f"the op-tree executor runs {list(SOLVERS)}, not {method!r}"
        raise NativeUnsupported(msg)
    return Settings(
        backend,
        SOLVERS[method],
        rtol,
        atol,
        nmax=int(get("nmax")),
        fallback=fallback,
        analytic_jacobian=get("jacobian_method") == "analytic",
        reuse_jacobian=bool(get("reuse_jacobian")),
    )


def eligible(executor: Executor, root: TreeNode) -> str | None:
    """Why `root`'s tree can't run in the C executor, None if it can.

    Values only (`NoDerivatives`), one `Native` integrator (Radau, LSODA,
    CVODE BDF / Adams) for every scenario, and models Native can compile
    without arrays or data, in every structure of the tree (an `Edit` below
    the root is a SWITCH between them).
    """
    if not isinstance(executor.carrier, NoDerivatives):
        return "the C executor carries values only here"
    settings = set()
    steady = False
    stack = [root]
    while stack:
        n = stack.pop()
        steady |= any(isinstance(op, ToSteadyState) for op in n.ops)
        try:
            settings.add(solver_settings(executor.integrator(n.scenario)))
        except NativeUnsupported as e:
            return str(e)
        if n.scenario.return_rhs:
            return "the scenario returns its right-hand side"
        stack += n.children
    if len(settings) != 1:
        return "the scenarios use different integrators"
    [only] = settings
    if only.analytic_jacobian or only.reuse_jacobian:
        return "the C executor runs finite-difference Jacobians, evaluated every step"
    for structure in sorted(_tree_structures(root)):
        m = executor.model_for(structure)
        if steady and any(ev.is_delayed for ev in model_events(m).values()):
            return "a steady state with delayed events"
        try:
            lowered(m)
        except NativeUnsupported as e:
            return str(e)
    return None


###############################################################################
# Calls
###############################################################################


def _tree_args(wire: Wire, handles: list[int]) -> list[Any]:
    return [
        ("i", len(handles)),
        ("ints", handles),
        ("i", len(wire.parent)),
        ("ints", wire.parent),
        ("ints", wire.node_model),
        ("ints", wire.flags),
        ("ints", wire.op_start),
        ("ints", wire.op_count),
        ("i", len(wire.op_code)),
        ("ints", wire.op_code),
        ("null", None),
        ("ints", wire.op_tau) if any(o >= 0 for o in wire.op_tau) else ("null", None),
        ("ints", wire.op_iarg),
        ("ints", wire.op_darg),
        ("i", len(wire.iargs)),
        ("ints", wire.iargs),
        ("i", len(wire.dargs)),
        ("doubles", np.asarray(wire.dargs, dtype=float)),
    ]


@dataclass
class Sens:
    """One model's forward sensitivities (op_tree.h `OtModel`).

    `n_wrt` directions; `dir_par` the compiled parameter directions (indices
    into the parameter vector); the augmented systems (`aug_direct` may be
    None); the conserved totals `link` (n_link x n_y).
    """

    n_wrt: int
    dir_par: list[int]
    aug_direct: Any | None
    aug_general: Any
    link: np.ndarray


@dataclass
class Rows:
    """`mxn_run_tree`'s result: every emitted row and every node's status.

    Each row has its op's model (`model`) and that model's sizes: `x` / `p`
    per row, with sensitivities `s` (n_wrt x n_y) and `dp` (n_wrt x n_pars)
    per row; a checkpoint's (x, p, offset) and (S, P, clock) its node's end
    model's.
    """

    node: np.ndarray
    op: np.ndarray
    model: np.ndarray
    t_local: np.ndarray
    x: list[np.ndarray]
    p: list[np.ndarray]
    status: np.ndarray
    checkpoints: dict[int, tuple[np.ndarray, np.ndarray, float]]
    s: list[np.ndarray] | None = None
    dp: list[np.ndarray] | None = None
    sens_checkpoints: dict[int, tuple[np.ndarray, np.ndarray, float]] = field(
        default_factory=dict
    )


def _register(
    call: Callable[[str, list[Any]], Any],
    model: _Model,
    sens: Sens | None,
    *,
    derived: list[Any] | None = None,
    n_derived: int = 0,
    derived_dt: Any | None = None,
    taped: tuple[Any, Any] | None = None,
) -> int:
    """`mxn_model_add` of `model` (holding Native's lock); its handle.

    `derived`: compiled derived targets and their gradients [d/dx, d/dp] (a
    fit's), with `n_derived` outputs. `derived_dt`: their compiled ∂/∂time
    (`mxn_model_set_derived_dt`). `taped`: the compiled Jacobian and
    adjoint function (`mxn_model_set_vjp`) of a taped run, whose SETs need
    their values' gradients.
    """
    from mxlpy.integrators._native.calls import pointers  # noqa: PLC0415

    n_y, n_p = len(model.var_names), len(model.low.par_names)
    fn_addrs = pointers([f.value for f in model.fns], len(model.fns))
    rhs = pointers([model.rhs], 1)[0]
    if (sens is not None or taped is not None) and any(
        f.gradient is None for f in model.fns
    ):
        msg = "a SET value without its gradient"
        raise NativeUnsupported(msg)
    grads: list[Any] = [
        ("ptrs", pointers([f.gradient for f in model.fns], len(model.fns)))
        if sens is not None or taped is not None
        else ("null", None)
    ]
    if sens is None:
        dirs: list[Any] = [("i", 0), ("ints", []), ("ptr", 0), ("ptr", 0)]
        links = _link_matrix(model.m, model.var_names) if taped is not None else None
        link: list[Any] = (
            [
                ("i", len(links)),
                ("doubles", np.ascontiguousarray(links, dtype=float).ravel()),
            ]
            if links is not None and len(links)
            else [("i", 0), ("doubles", np.zeros(1))]
        )
    else:
        direct = 0 if sens.aug_direct is None else pointers([sens.aug_direct], 1)[0]
        dirs = [
            ("i", len(sens.dir_par)),
            ("ints", sens.dir_par),
            ("ptr", direct),
            ("ptr", pointers([sens.aug_general], 1)[0]),
        ]
        link = [
            ("i", len(sens.link)),
            ("doubles", np.ascontiguousarray(sens.link, dtype=float).ravel()
             if len(sens.link) else np.zeros(1)),
        ]  # fmt: skip
    handle = int(
        call(
            "mxn_model_add",
            [
                ("i", n_y),
                ("i", n_p),
                ("ptr", rhs),
                ("ptr", pointers([taped[0]], 1)[0] if taped else 0),
                *dirs,
                *link,
                ("i", len(fn_addrs)),
                ("ptrs", fn_addrs),
                *grads,
                ("i", n_derived if derived else 0),
                ("ptr", pointers([derived[0]], 1)[0] if derived else 0),
                ("ptr", pointers([derived[1]], 1)[0] if derived else 0),
            ],
        )
    )
    if handle < 0:
        msg = f"the C executor couldn't register the model (code {handle})"
        raise NativeUnsupported(msg)
    if model.events is not None:
        from mxlpy.integrators._native import events  # noqa: PLC0415

        try:
            events.register(call, handle, model.events)
        except RuntimeError as e:
            call("mxn_model_remove", [("i", handle)])
            raise NativeUnsupported(str(e)) from e
    if taped is not None:
        rc = int(
            call(
                "mxn_model_set_vjp",
                [("i", handle), ("ptr", pointers([taped[1]], 1)[0])],
            )
        )
        if rc != 0:
            call("mxn_model_remove", [("i", handle)])
            msg = f"the C executor couldn't register the adjoint (code {rc})"
            raise NativeUnsupported(msg)
    if derived_dt is not None:
        call(
            "mxn_model_set_derived_dt",
            [("i", handle), ("ptr", pointers([derived_dt], 1)[0])],
        )
    return handle


def call_tree(
    backend: str,
    models: list[_Model],
    wire: Wire,
    roots: list[Checkpoint],
    *,
    solver: int,
    rtol: float,
    atol: float,
    nmax: int,
    sens: list[Sens] | None = None,
    root_p: list[np.ndarray] | None = None,
    root_sens: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> Rows:
    """Register the models, run the tree from `roots`, read the rows.

    Values only, or forward sensitivities with `sens` (one per model) and
    the roots' (S, dp/dθ) `root_sens` (n_wrt x n_y, n_wrt x n_pars; default
    0). `root_p`: the roots' parameter vectors (default: the checkpoints'
    values by name). Each root starts in its node's model.
    """
    from mxlpy.integrators._native.interrupt import interruptible  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    call = library(backend)
    starts = [
        models[m] for m, p in zip(wire.node_model, wire.parent, strict=True) if p < 0
    ]
    root_x = np.array(
        [
            r.variables[k]
            for r, mo in zip(roots, starts, strict=True)
            for k in mo.var_names
        ],
        dtype=float,
    )
    if root_p is None:
        root_p = [
            np.array([r.parameters[k] for k in mo.low.par_names], dtype=float)
            for r, mo in zip(roots, starts, strict=True)
        ]
    w = 0 if sens is None else sens[0].n_wrt
    if sens is not None and root_sens is None:
        root_sens = [
            (np.zeros((w, len(mo.var_names))), np.zeros((w, len(mo.low.par_names))))
            for mo in starts
        ]

    def flat(arrays: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [np.asarray(a, dtype=float).ravel() for a in arrays] or [np.zeros(0)]
        )

    with _LOCK:
        handles: list[int] = []
        try:
            for i, mo in enumerate(models):
                handles.append(_register(call, mo, None if sens is None else sens[i]))
            with interruptible(backend):
                rc = int(
                    call(
                        "mxn_run_tree",
                        [
                            *_tree_args(wire, handles),
                            ("doubles", root_x),
                            ("doubles", flat(root_p)),
                            ("null", None) if root_sens is None
                            else ("doubles", flat([s for s, _ in root_sens])),
                            ("null", None) if root_sens is None
                            else ("doubles", flat([p for _, p in root_sens])),
                            ("doubles", np.array([r.offset for r in roots], dtype=float)),
                            ("i", solver),
                            ("d", rtol),
                            ("d", atol),
                            ("i", nmax),
                            ("i", w),
                        ],
                    )
                )  # fmt: skip
            if rc != 0:
                msg = f"the C executor refused the tree ({_STATUS.get(rc, rc)})"
                raise NativeUnsupported(msg)
            rows = read_rows(call, models, wire, w)
        finally:
            call("mxn_tree_free", [])
            for h in handles:
                call("mxn_model_remove", [("i", h)])
    return rows


def read_rows(
    call: Callable[[str, list[Any]], Any], models: list[_Model], wire: Wire, w: int
) -> Rows:
    """The last run's rows, node status and checkpoints (holding Native's lock)."""
    op_model, end_model = wire.models_of()
    n_nodes = len(wire.parent)
    n_rows = int(call("mxn_tree_rows", []))
    x_len = int(call("mxn_tree_x_len", []))
    p_len = int(call("mxn_tree_p_len", []))
    node = np.zeros(max(n_rows, 1), dtype=np.int32)
    op = np.zeros(max(n_rows, 1), dtype=np.int32)
    t_local = np.zeros(max(n_rows, 1))
    x = np.zeros(max(x_len, 1))
    p = np.zeros(max(p_len, 1))
    s = np.zeros(max(w * x_len, 1))
    dp = np.zeros(max(w * p_len, 1))
    call(
        "mxn_tree_get_rows",
        [
            ("iout", node),
            ("iout", op),
            ("null", None),
            ("out", t_local),
            ("out", x),
            ("out", p),
            ("out", s) if w else ("null", None),
            ("out", dp) if w else ("null", None),
        ],
    )
    status = np.zeros(max(n_nodes, 1), dtype=np.int32)
    call("mxn_tree_status", [("iout", status)])
    checkpoints = {}
    sens_checkpoints = {}
    for k, flag in enumerate(wire.flags):
        if not flag & OT_NODE_CHECKPOINT:
            continue
        mo = models[end_model[k]]
        n_y, n_p = len(mo.var_names), len(mo.low.par_names)
        cx, cp, oc = np.zeros(max(n_y, 1)), np.zeros(max(n_p, 1)), np.zeros(2)
        cs, cdp = np.zeros(max(w * n_y, 1)), np.zeros(max(w * n_p, 1))
        got = call(
            "mxn_tree_checkpoint",
            [("i", k), ("out", cx), ("out", cp),
             ("out", cs) if w else ("null", None),
             ("out", cdp) if w else ("null", None),
             ("out", oc)],
        )  # fmt: skip
        if int(got) == 0:
            checkpoints[k] = (cx[:n_y].copy(), cp[:n_p].copy(), float(oc[0]))
            if w:
                sens_checkpoints[k] = (
                    cs[: w * n_y].reshape(w, n_y).copy(),
                    cdp[: w * n_p].reshape(w, n_p).copy(),
                    float(oc[1]),
                )
    model = np.array([op_model[int(o)] for o in op[:n_rows]], dtype=np.int32)
    xs: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    ss: list[np.ndarray] = []
    dps: list[np.ndarray] = []
    at_x = at_p = 0
    for m in model:
        n_y, n_p = len(models[m].var_names), len(models[m].low.par_names)
        xs.append(x[at_x : at_x + n_y].copy())
        ps.append(p[at_p : at_p + n_p].copy())
        if w:
            ss.append(s[w * at_x : w * (at_x + n_y)].reshape(w, n_y).copy())
            dps.append(dp[w * at_p : w * (at_p + n_p)].reshape(w, n_p).copy())
        at_x, at_p = at_x + n_y, at_p + n_p
    return Rows(
        node=node[:n_rows].copy(),
        op=op[:n_rows].copy(),
        model=model,
        t_local=t_local[:n_rows].copy(),
        x=xs,
        p=ps,
        status=status[:n_nodes].copy(),
        checkpoints=checkpoints,
        s=ss if w else None,
        dp=dps if w else None,
        sens_checkpoints=sens_checkpoints,
    )


###############################################################################
# execute
###############################################################################


def _compiled_model(
    executor: Executor,
    structure: tuple[str, ...],
    backend: str,
    *,
    with_events: bool = False,
) -> _Model:
    """`structure`'s model compiled by Native, with the executor's defaults.

    A model with events raises `NativeUnsupported` unless `with_events`.
    """
    from mxlpy.integrators._native.compiled import shared_plain  # noqa: PLC0415

    m = executor.model_for(structure)
    if model_events(m) and not with_events:
        msg = "the model has events"
        raise NativeUnsupported(msg)
    low = lowered(m)
    entry = shared_plain(m, backend=backend, par_names=low.par_names)
    start = executor.initial(structure)
    return _Model(
        m=m,
        structure=structure,
        low=low,
        var_names=list(m.get_variable_names()),
        ids=Ids.of(m),
        rhs=entry.compiled,
        parameters=set(start.parameters),
        defaults_x={k: float(v) for k, v in start.variables.items()},
        defaults_p={k: float(v) for k, v in start.parameters.items()},
        entry=entry,
        events=_compiled_events(m, backend, start) if model_events(m) else None,
    )


def _compiled_events(m: Any, backend: str, start: Checkpoint) -> CompiledEvents:
    from mxlpy.integrators._native.events import compile_events  # noqa: PLC0415
    from mxlpy.integrators._native.lower import NativeLoweringError  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    y0 = np.array([start.variables[k] for k in m.get_variable_names()], dtype=float)
    try:
        with _LOCK:
            return compile_events(m, backend, 0.0, y0)
    except NativeLoweringError as e:
        raise NativeUnsupported(str(e)) from e


class _Table:
    """A call's models, one per structure, in the order they are reached."""

    def __init__(
        self, executor: Executor, backend: str, *, with_events: bool = False
    ) -> None:
        self.executor = executor
        self.backend = backend
        self.with_events = with_events
        self.models: list[_Model] = []
        self.index: dict[tuple[str, ...], int] = {}

    def __call__(self, current: int, structure: tuple[str, ...]) -> int:
        """`Lowering.resolve`: the index of `structure`'s model."""
        del current
        return self.get(structure)

    def get(self, structure: tuple[str, ...]) -> int:
        """The index of `structure`'s model, compiled on first use."""
        if (i := self.index.get(structure)) is None:
            self.models.append(
                _compiled_model(
                    self.executor,
                    structure,
                    self.backend,
                    with_events=self.with_events,
                )
            )
            i = self.index[structure] = len(self.models) - 1
        return i


def _root_start(executor: Executor, root: TreeNode) -> tuple[Checkpoint, list[Op]]:
    """A root's leading `Edit` and `SetValues` run in Python: its start, and the other ops.

    The one part of a tree that never runs in C: the initial values need the
    model's initial assignments at the scenario's parameters.
    """
    cp = executor.initial()
    ops = list(root.ops)
    match ops:
        case [Edit(structure=structure), *_]:
            cp = executor._edit(cp, structure)  # noqa: SLF001
            ops.pop(0)
    match ops:
        case [SetValues() as first, *_]:
            cp = executor._set(cp, first)  # noqa: SLF001
            ops.pop(0)
    return cp, ops


def run(
    executor: Executor,
    roots: list[TreeNode],
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> list[TreeNode]:
    """Run the eligible roots in C; the roots left for the Python executor.

    Output frames go to `out` as `Executor.run` appends them, failed scenarios
    (with `allowFailure`, and their continuations) to `failed`; any other
    failure raises `ScenarioFailed`. The roots of one integrator run in one
    C call, every structure of their trees compiled before it.
    """
    rest: list[TreeNode] = []
    groups: dict[Settings, list[TreeNode]] = {}
    for root in roots:
        # setData edits read the analysis' data, as in Executor.run
        executor._data = root.scenario.data  # noqa: SLF001
        if (why := eligible(executor, root)) is not None:
            _LOGGER.debug("Scenario %s runs in Python: %s", root.scenario.name, why)
            rest.append(root)
            continue
        settings = solver_settings(executor.integrator(root.scenario))
        groups.setdefault(settings, []).append(root)
    for settings, members in groups.items():
        rest += _run_roots(executor, settings, members, out=out, failed=failed)
    return rest


def _run_roots(
    executor: Executor,
    settings: Settings,
    roots: list[TreeNode],
    *,
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> list[TreeNode]:
    """`roots` in one C call; the roots left for Python.

    A tree C refuses (`NativeUnsupported`: e.g. a bad tree, a SWITCH with
    rows pending or a `Push` open across it) runs in Python; of several
    roots, each is tried on its own first.
    """
    try:
        return _run_group(executor, settings, roots, out=out, failed=failed)
    except NativeUnsupported as e:
        if len(roots) == 1:
            _LOGGER.debug("Scenario %s runs in Python: %s", roots[0].scenario.name, e)
            return list(roots)
        _LOGGER.debug("Scenarios run one call each: %s", e)
    return [
        r
        for root in roots
        for r in _run_roots(executor, settings, [root], out=out, failed=failed)
    ]


def _run_group(
    executor: Executor,
    settings: Settings,
    roots: list[TreeNode],
    *,
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> list[TreeNode]:
    """One C call for `roots`; the roots to rerun in Python.

    Roots with a failed node rerun in Python if the integrator falls back
    (`NativeOrScipy`). Raises `NativeUnsupported` before any output.
    """
    from mxlpy.integrators.int_native import args_time_course  # noqa: PLC0415

    carrier = executor.carrier
    assert isinstance(carrier, NoDerivatives)  # noqa: S101
    table = _Table(executor, settings.backend, with_events=True)
    lowering = Lowering(
        table.models,
        settings.backend,
        resolve=table,
        tolerance=carrier.tolerance,
        rel_norm=carrier.rel_norm,
    )
    starts: list[Checkpoint] = []

    def add(node: TreeNode, ops: list[Op], parent: int, model: int) -> None:
        info = lowering.node(node, ops, parent, model, record=True)
        info.root = len(starts) - 1
        for child in node.children:
            add(child, list(child.ops), info.k, info.end)

    for root in roots:
        cp, ops = _root_start(executor, root)
        k = table.get(cp.structure)
        mo = table.models[k]
        if set(cp.variables) != set(mo.var_names) or not set(mo.low.par_names) <= set(
            cp.parameters
        ):
            msg = "the checkpoint and the compiled model have other names"
            raise NativeUnsupported(msg)
        starts.append(cp)
        add(root, ops, -1, k)
    rows = call_tree(
        settings.backend,
        table.models,
        lowering.wire,
        starts,
        solver=settings.solver,
        rtol=settings.rtol,
        atol=settings.atol,
        nmax=settings.nmax,
    )
    retry = (
        {info.root for info in lowering.nodes if int(rows.status[info.k]) < 0}
        if settings.fallback
        else set()
    )
    if retry:
        _LOGGER.debug(
            "Native failed a solve, %d scenario trees run in Python", len(retry)
        )
    _collect(
        executor,
        lowering,
        rows,
        starts=starts,
        out=out,
        failed=failed,
        skip=retry,
        args_fn=None
        if settings.fallback
        else partial(args_time_course, backend=settings.backend),
    )
    return [roots[i] for i in sorted(retry)]


def _collect(
    executor: Executor,
    lowering: Lowering,
    rows: Rows,
    *,
    starts: list[Checkpoint],
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
    skip: set[int],
    args_fn: Callable | None,
) -> None:
    """Rows into output frames as `Executor.run` / `_output` make them; failures.

    The trees of the roots in `skip` are left out (they run in Python).
    `args_fn`: the compiled outputs a `Native` simulation computes with (None:
    Python's, as `NativeOrScipy`'s).
    """
    by_node: dict[int, list[int]] = {}
    for r, k in enumerate(rows.node):
        by_node.setdefault(int(k), []).append(r)
    models = lowering.models
    carrier = executor.carrier
    assert isinstance(carrier, NoDerivatives)  # noqa: S101
    # Offsets as the Python executor hands them on: roots start at their own
    offsets: dict[int, float] = {}
    for info in lowering.nodes:
        if info.root in skip:
            continue
        k = info.k
        parent = lowering.wire.parent[k]
        if parent < 0:
            offsets[k] = starts[info.root].offset
        s = info.tree.scenario
        status = int(rows.status[k])
        if status != OT_OK:
            if status == OT_SKIPPED:
                failed.add(s.name)
                out.pop(s.name, None)
                continue
            err = ScenarioFailed(f"{s.name}: {_STATUS.get(status, status)}")
            if not s.allow_failure:
                raise err
            _LOGGER.debug("Scenario %s failed", s.name, exc_info=err)
            failed.add(s.name)
            out.pop(s.name, None)
            continue
        offset = offsets[parent] if parent >= 0 else offsets[k]
        node_rows = by_node.get(k, [])
        at = 0
        for e in sorted([*info.emits, *info.states]):
            if e in info.states:
                r = node_rows[at]
                at += 1
                mo = models[int(rows.model[r])]
                cp = Checkpoint(
                    offset=offset,
                    variables=dict(
                        zip(mo.var_names, map(float, rows.x[r]), strict=True)
                    ),
                    parameters=dict(
                        zip(mo.low.par_names, map(float, rows.p[r]), strict=True)
                    ),
                    structure=mo.structure,
                )
                executor._sync(mo.m, cp.parameters)  # noqa: SLF001
                out.setdefault(info.states[e].scenario, []).append(
                    _state_frame(mo.m, cp)
                )
                continue
            # one segment per integrating op and values of the parameters (events
            # assign them), as `Simulator` keeps them; a run's rows share one
            # model (a SWITCH needs none pending)
            runs: list[list[int]] = []
            while at < len(node_rows) and int(rows.op[node_rows[at]]) < e:
                r = node_rows[at]
                if (
                    not runs
                    or int(rows.op[runs[-1][-1]]) != int(rows.op[r])
                    or not np.array_equal(rows.p[runs[-1][-1]], rows.p[r])
                ):
                    runs.append([])
                runs[-1].append(r)
                at += 1
            mo = models[int(rows.model[runs[0][0]])] if runs else models[info.end]
            segments = [
                pd.DataFrame(
                    np.array([rows.x[r] for r in run]),
                    index=rows.t_local[run],
                    columns=mo.var_names,
                )
                for run in runs
            ]
            seg_params = [
                dict(zip(mo.low.par_names, map(float, rows.p[run[0]]), strict=True))
                for run in runs
            ]
            sim = Simulation(
                model=mo.m,
                raw_variables=segments,
                raw_parameters=seg_params,  # type: ignore[arg-type]
                args_fn=args_fn,
            )
            carrier.result = (sim, offset)
            executor._output(s, info.emits[e], out)  # noqa: SLF001
            offset += info.shifts[e]
        # a child continues from this node's end offset
        offsets[k] = offset


def _state_frame(m: Any, cp: Checkpoint) -> pd.DataFrame:
    variables = pd.DataFrame(
        [[cp.variables[k] for k in m.get_variable_names()]],
        index=[cp.offset],
        columns=m.get_variable_names(),
    )
    return Simulation(
        model=m, raw_variables=[variables], raw_parameters=[m.get_addressable_values()]
    ).get_combined()


###############################################################################
# Forward sensitivities (fit conditions)
###############################################################################


def _lead(node: TreeNode) -> int:
    """How many leading ops of `node` run in Python: its `Edit`, then a `SetValues`."""
    i = 0
    if i < len(node.ops) and isinstance(node.ops[i], Edit):
        i += 1
    if i < len(node.ops) and isinstance(node.ops[i], SetValues):
        i += 1
    return i


def forward_eligible(executor: Executor, node: TreeNode) -> str | None:
    """Why `node` can't carry forward sensitivities in the C executor, None if it can.

    A `Native` integrator (Radau, LSODA, CVODE BDF / Adams) without analytic
    or reused Jacobians, and after the node's leading `Edit` / `SetValues`
    (which run in Python, with the initial values' chain): no `initialise`,
    balanced `Push` / `Pop`, and every run starting with `Restart`. Later
    `Edit`s are SWITCHes in C. Moving step boundaries (`start` / `end`
    expressions, Phase 3b) are op_tau rows (`run_forward`).
    """
    carrier = executor.carrier
    if not isinstance(carrier, ForwardCarrier) or carrier.mode != "forward":
        return "the C executor carries values or forward sensitivities"
    try:
        settings = solver_settings(executor.integrator(node.scenario))
    except NativeUnsupported as e:
        return str(e)
    if settings.analytic_jacobian or settings.reuse_jacobian:
        return "the C executor runs finite-difference Jacobians, evaluated every step"
    depth, restarted = 0, False
    for op in node.ops[_lead(node) :]:
        match op:
            case SetValues(initialise=True):
                return "initialise after the node's first op"
            case IntegrateTo() | ToSteadyState() if not restarted:
                return "a run continuing the parent's clock"
            case Restart():
                restarted = True
            case Push():
                depth += 1
            case Pop():
                depth -= 1
                if depth < 0:
                    return "Pop of a parent's Push"
    if depth != 0:
        return "Push without Pop"
    return None


def _link_matrix(m: Any, var_names: list[str]) -> np.ndarray:
    """Conserved totals (rows L with L N = 0) of a kinetic model, else none.

    Steady states with conserved moieties need them (op_tree.h
    `OT_SS_SENS_IFT`); without them a singular Jacobian fails the node, which
    then runs in Python. Once per model structure.
    """
    return cached(
        m, ("op_tree_link", tuple(var_names)), partial(_conserved_totals, m, var_names)
    )


def _conserved_totals(m: Any, var_names: list[str]) -> np.ndarray:
    from mxlpy import KineticModelBuilder  # noqa: PLC0415
    from mxlpy.structural import conservation_laws  # noqa: PLC0415

    empty = np.zeros((0, len(var_names)))
    if not isinstance(m, KineticModelBuilder) or m._hidden_state_initial_values():  # noqa: SLF001
        return empty
    try:
        laws = conservation_laws(m)
    except (ValueError, KeyError):
        return empty
    if not set(laws.columns) <= set(var_names):
        return empty
    return laws.reindex(columns=var_names, fill_value=0).to_numpy(dtype=float)


def model_sens(mo: _Model, names: list[str], n_wrt: int, backend: str) -> Sens:
    """`mo`'s sensitivities with directions `names` (compiled parameters)."""
    from mxlpy.integrators._native.compiled import shared_augmented  # noqa: PLC0415

    par_names = mo.low.par_names
    if missing := [k for k in names if k not in par_names]:
        msg = f"compiled parameters {missing} aren't Native's"
        raise NativeUnsupported(msg)
    if mo.events is not None:
        from mxlpy.integrators._native.events import event_gradients  # noqa: PLC0415

        event_gradients(mo.m, backend, mo.events)
    return Sens(
        n_wrt=n_wrt,
        dir_par=[par_names.index(k) for k in names],
        aug_direct=shared_augmented(mo.m, names, 0, backend=backend, plain=mo.entry)
        if len(names) == n_wrt
        else None,
        aug_general=shared_augmented(
            mo.m, names, n_wrt, backend=backend, plain=mo.entry
        ),
        link=_link_matrix(mo.m, mo.var_names),
    )


def forward_switch_rows(
    carrier: ForwardCarrier,
    table: _Table,
    directions: dict[int, list[str]],
    carried: Mapping[int, set[str]],
) -> Callable[[_Model, _Model, list[str], list[str]], list[Any]]:
    """`Lowering.switch_rows` of a `ForwardCarrier`: the default rows of a SWITCH.

    Fills `directions` (model index -> compiled parameters) for every
    structure reached, as `ForwardCarrier._switch` compiles them
    (`switched_wrt`, from the parameters the source carries: `carried`, else
    its defaults'). The rows: of added variables d initial value / dθ, of
    added parameters their chain rows if compiled, else 0 (as
    `ForwardCarrier._default_rows`).
    """
    n_wrt = len(carrier.wrt)

    def switch_rows(
        a: _Model, b: _Model, added_x: list[str], added_p: list[str]
    ) -> list[Any]:
        ia, ib = table.index[a.structure], table.index[b.structure]
        names = carrier.switched_wrt(b.m, directions[ia], carried.get(ia, a.parameters))
        if directions.setdefault(ib, names) != names:
            msg = "a structure reached with other sensitivity directions"
            raise NativeUnsupported(msg)
        x_rows, p_rows = carrier._default_rows(b.m)  # noqa: SLF001
        zero = np.zeros(n_wrt)
        return [x_rows[k] for k in added_x] + [
            p_rows.get(k, zero) if k in names else zero for k in added_p
        ]

    return switch_rows


def run_forward(executor: Executor, node: TreeNode, cp: Checkpoint) -> Checkpoint:
    """Run `node` with forward sensitivities in one C call; its end checkpoint.

    The leading `Edit` / `SetValues` run in Python (the initial values'
    chain), the rest as one C node from the carrier's (x, S) and dp/dθ (its
    chain), each later `SetValues` through compiled values and gradients,
    each later `Edit` a SWITCH: every structure the node reaches is
    compiled with the directions `ForwardCarrier.switched_wrt` gives it, its
    added names' rows `ForwardCarrier._default_rows`. The rows are replayed
    through `ForwardCarrier` (`_record`, `emit`, `step`), so the recorded
    `ForwardSensitivities` are made as in Python. Raises `NativeUnsupported`
    (carrier and checkpoint untouched) for what runs in Python,
    `ScenarioFailed` for a failed simulation.
    """
    from mxlpy.integrators._native.compiled import parameters as values_of  # noqa: PLC0415

    carrier = executor.carrier
    assert isinstance(carrier, ForwardCarrier)  # noqa: S101
    if (why := forward_eligible(executor, node)) is not None:
        raise NativeUnsupported(why)
    s = node.scenario
    settings = solver_settings(executor.integrator(s))
    n_lead = _lead(node)

    # From here on the carrier moves: restored if the node runs in Python after all
    saved = _carrier_state(carrier)
    try:
        # the leading ops first: an `Edit` compiles the sensitivities for its structure
        start = cp
        for op in node.ops[:n_lead]:
            before = start
            match op:
                case Edit(structure=structure):
                    start = executor._edit(start, structure)  # noqa: SLF001
                    lead_model = executor.model_for(structure)
                    carrier.step(lead_model, before, start, op)
                case SetValues():
                    start = executor._set(start, op)  # noqa: SLF001
                    lead_model = executor.model_for(start.structure)
                    executor._sync(lead_model, start.parameters)  # noqa: SLF001
                    carrier.set_values(lead_model, before, start, op)
        table = _Table(executor, settings.backend, with_events=True)
        k0 = table.get(start.structure)
        start_model = table.models[k0]
        m = start_model.m
        setup = carrier.setup
        if setup.var_names != start_model.var_names:
            msg = "the sensitivities are compiled for other variables"
            raise NativeUnsupported(msg)  # noqa: TRY301
        n_wrt = len(carrier.wrt)
        # each model's directions, as `ForwardCarrier._switch` compiles them
        directions: dict[int, list[str]] = {k0: list(setup.compiled_wrt)}

        switch_rows = forward_switch_rows(
            carrier, table, directions, {k0: set(start.parameters)}
        )

        lowering = Lowering(
            table.models,
            settings.backend,
            resolve=table,
            tolerance=carrier.tolerance,
            rel_norm=carrier.rel_norm,
            gradient=True,
            mode="forward",
            switch_rows=switch_rows,
        )
        try:
            info = lowering.node(
                node, list(node.ops[n_lead:]), -1, k0, record=carrier.recording
            )
        except KeyError as e:
            raise NativeUnsupported(str(e)) from e
        lowering.wire.flags[0] |= OT_NODE_CHECKPOINT
        sens = [
            model_sens(mo, directions[i], n_wrt, settings.backend)
            for i, mo in enumerate(table.models)
        ]
        dirs = [x.dir_par for x in sens]
        executor._sync(m, start.parameters)  # noqa: SLF001
        # after the leading ops: their chain rows are the rows' constants
        lowering.fill_tau(
            _forward_tau_row(carrier, start, k0, m),
            n_wrt,
            carrier._origin,  # noqa: SLF001
        )
        par_names = start_model.low.par_names
        p0 = values_of(m, par_names)
        s0 = carrier.s if carrier.s is not None else setup.s0
        root_dp = np.zeros((n_wrt, len(par_names)))
        root_dp[:, dirs[k0]] = carrier.setup.chain.T
        rows = call_tree(
            settings.backend,
            table.models,
            lowering.wire,
            [start],
            solver=settings.solver,
            rtol=settings.rtol,
            atol=settings.atol,
            nmax=settings.nmax,
            sens=sens,
            root_p=[p0],
            root_sens=[(np.asarray(s0, dtype=float).T, root_dp)],
        )
        # (no other integrator carries sensitivities through events)
        events = any(mo.events is not None for mo in table.models)
        _check_status(
            int(rows.status[0]), s.name, fallback=settings.fallback and not events
        )
        end, end_model = _replay(
            executor, lowering, info, rows=rows, start=start, dirs=dirs
        )
    except NativeUnsupported:
        _restore(carrier, saved)
        executor._sync(executor.model_for(cp.structure), cp.parameters)  # noqa: SLF001
        raise
    # the chain rows of the parameters set at depth 0 (`ForwardCarrier.set_values`)
    _, dp_end, clock = rows.sens_checkpoints[0]
    names = end_model.low.par_names
    changed = info.set_names | set(event_parameters(end_model.m))
    for name in changed & set(carrier.setup.compiled_wrt):
        carrier._set_rows[name] = dp_end[:, names.index(name)].copy()  # noqa: SLF001
    carrier._t = clock  # noqa: SLF001
    return end


def duration_gradient(
    expr: Value,
    cp: Checkpoint,
    ids: Ids,
    *,
    model: int,
    expected: int,
    fixed: set[str],
    known: set[str] | None = None,
) -> dict[str, float]:
    """D (a duration) / d parameters, if its τ row is a constant before the call.

    The gate of `Lowering.fill_tau`'s rows (forward and adjoint): read in the
    `expected` structure (the node's or root's start), at `cp`'s values, of
    parameters none of `fixed` (set by the node or path) and all of `known`
    (the call's directions). Else `NativeUnsupported`: the node runs in
    Python, whose carriers evaluate the row at the op.
    """
    if model != expected:
        msg = "a moving step boundary read after an Edit"
        raise NativeUnsupported(msg)
    dp, dx = value_gradient(expr, cp.parameters, cp.variables, ids)
    if any(g != 0 for g in dx.values()):
        msg = "a moving step boundary that depends on the state"
        raise NativeUnsupported(msg)
    if set_ := sorted(set(dp) & fixed):
        msg = f"a moving step boundary over parameters the scenario sets {set_}"
        raise NativeUnsupported(msg)
    if known is not None and (unknown := sorted(set(dp) - known)):
        msg = f"a moving step boundary over parameters without a direction {unknown}"
        raise NativeUnsupported(msg)
    return dp


def _forward_tau_row(
    carrier: ForwardCarrier, start: Checkpoint, k0: int, model: Any
) -> Callable[[Value, int, _NodeInfo], np.ndarray]:
    """`Lowering.fill_tau`'s rows: `ForwardCarrier._row` at the node's start.

    Gated by `duration_gradient` (the node's sets after its leading ops): the
    row is then the carrier's at that op, its chain rows unchanged until it.
    """
    names = carrier.setup.var_names
    zero_s = np.zeros((len(names), len(carrier.wrt)))
    ids = Ids.of(model)

    def row_of(expr: Value, k: int, info: _NodeInfo) -> np.ndarray:
        duration_gradient(expr, start, ids, model=k, expected=k0, fixed=info.set_any)
        return carrier._row(expr, start, zero_s, ids)  # noqa: SLF001

    return row_of


def _carrier_state(carrier: ForwardCarrier) -> dict[str, Any]:
    state = dict(vars(carrier))
    for k, v in state.items():
        if isinstance(v, (list, dict)):
            state[k] = type(v)(v)
    return state


def _restore(carrier: ForwardCarrier, state: dict[str, Any]) -> None:
    vars(carrier).clear()
    vars(carrier).update(state)


def _check_status(status: int, name: str, *, fallback: bool) -> None:
    """Raise for a failed node: `NativeUnsupported` if Python can run it, else `ScenarioFailed`."""
    if status == OT_OK:
        return
    if fallback or status in (-102, -103, -104, -105):
        msg = f"the C executor failed the node ({_STATUS.get(status, status)})"
        raise NativeUnsupported(msg)
    msg = f"{name}: {_STATUS.get(status, status)}"
    raise ScenarioFailed(msg)


def _same_parameters(rows: Rows, got: list[int]) -> list[list[int]]:
    """An op's rows, split where an event changed a parameter (or its derivatives)."""
    assert rows.dp is not None  # noqa: S101
    runs: list[list[int]] = [[got[0]]]
    for r in got[1:]:
        last = runs[-1][-1]
        if np.array_equal(rows.p[last], rows.p[r]) and np.array_equal(
            rows.dp[last], rows.dp[r]
        ):
            runs[-1].append(r)
        else:
            runs.append([r])
    return runs


def _replay(
    executor: Executor,
    lowering: Lowering,
    info: _NodeInfo,
    *,
    rows: Rows,
    start: Checkpoint,
    dirs: list[list[int]],
) -> tuple[Checkpoint, _Model]:
    """Hand C's rows to the carrier op by op; the node's end checkpoint and model."""
    carrier = executor.carrier
    assert isinstance(carrier, ForwardCarrier)  # noqa: S101
    assert rows.s is not None  # noqa: S101
    assert rows.dp is not None  # noqa: S101
    models = lowering.models
    by_op: dict[int, list[int]] = {}
    for r, i in enumerate(rows.op):
        by_op.setdefault(int(i), []).append(r)

    def params(
        mo: _Model, p: np.ndarray, known: Mapping[str, float]
    ) -> dict[str, float]:
        return {
            k: float(v) for k, v in zip(mo.low.par_names, p, strict=True) if k in known
        }

    cp = start
    t = 0.0
    for at, op in info.ops:
        m = executor.model_for(cp.structure)
        match op:
            case Edit(structure=structure):
                before = cp
                cp = executor._edit(cp, structure)  # noqa: SLF001
                k = lowering.resolve(0, structure)
                target = models[k]
                carrier.step(target.m, before, cp, op)
                if carrier.setup.compiled_wrt != [
                    target.low.par_names[q] for q in dirs[k]
                ]:
                    msg = "the carrier compiled other directions than C's"
                    raise NativeUnsupported(msg)
            case IntegrateTo() | ToSteadyState():
                if isinstance(op, IntegrateTo):
                    t = float(op.t_end)
                    # a moving end on the run's clock, for `emit`'s output offset
                    carrier._clock = info.clock_rows.get(at)  # noqa: SLF001
                if (got := by_op.get(at)) is None or not carrier.recording:
                    continue
                k = int(rows.model[got[0]])
                mo = models[k]
                for run in _same_parameters(rows, got):
                    dp = rows.dp[run[0]]
                    chain = dp[:, dirs[k]].T.copy()
                    carrier.setup = replace(carrier.setup, chain=chain)
                    p = params(mo, rows.p[run[0]], cp.parameters)
                    executor._sync(mo.m, {**cp.parameters, **p})  # noqa: SLF001
                    carrier._record(  # noqa: SLF001
                        mo.m,
                        rows.t_local[run],
                        np.array([rows.x[r] for r in run]),
                        np.transpose(np.array([rows.s[r] for r in run]), (0, 2, 1)),
                        # C's rows have -f dO (op_tau)
                        offset=carrier._offset()  # noqa: SLF001
                        if isinstance(op, IntegrateTo)
                        else None,
                        shifted=True,
                    )
            case Emit(keep=keep):
                carrier.emit(cp, op)
                end = keep[-1] if keep is not None else t
                cp = replace(cp, offset=cp.offset + float(end))
            case Restart():
                t = 0.0
                carrier.step(m, cp, cp, op)
            case Push() | Pop() | Discard():
                carrier.step(m, cp, cp, op)
    k_end = info.end
    end_model = models[k_end]
    x_end, p_end, _ = rows.checkpoints[0]
    s_end, dp_end, _ = rows.sens_checkpoints[0]
    carrier.s = s_end.T.copy()
    carrier.setup = replace(carrier.setup, chain=dp_end[:, dirs[k_end]].T.copy())
    end = replace(
        cp,
        variables=dict(zip(end_model.var_names, map(float, x_end), strict=True)),
        parameters={**cp.parameters, **params(end_model, p_end, cp.parameters)},
    )
    executor._sync(end_model.m, end.parameters)  # noqa: SLF001
    return end, end_model
