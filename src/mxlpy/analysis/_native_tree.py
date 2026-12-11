# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Op trees in compiled code: mxl-solvers' op-tree executor (#296, #288 Phase 1).

`Executor.execute` hands value-only trees (`NoDerivatives`) of a `Native`
integrator to `run`: one `mxn_run_tree` call (mxlpy-native, or MxlPy's
solvers.wasm) per model structure runs every root of that structure with its
`from` continuations, each shared prefix once. The C executor mirrors the
Python one op by op (`_ops.Executor.run`): the host splits trees at every
`Edit` that changes the structure (each root's leading `Edit` + `initialise`
`SetValues` run in Python, on the root's start checkpoint; an edit below a
root ends a piece, which continues in the next call from its final state
mapped by `_edit`), expands every `IntegrateTo` into the grid of output
points the Python `Simulator` would record, and compiles every `SetValues`
expression over the incoming state (`init.` / `param.`) into a function the
executor calls.

`Executor.run` hands nodes carrying forward sensitivities (`ForwardCarrier`,
fit conditions) to `run_forward`: one call per node with S and dp/dθ, every
`SetValues` through compiled values and gradients, steady states by the
implicit function theorem with the model's conserved totals; the rows are
replayed through the carrier, so its results are made as in Python.

The Python executor stays the reference and the fallback. Every reason a
tree or node runs there (logged at debug level), each tested in
tests/analysis/test_op_tree_forward.py:

| where              | reason                                                       |
|--------------------|--------------------------------------------------------------|
| both               | not a `Native` integrator (or `NativeOrScipy`), a method     |
|                    | other than Radau / LSODA / CVODE BDF / Adams, no backend     |
| both               | analytic or reused Jacobians (C differences every step)      |
| both               | the model has events; Native can't lower the model (arrays,  |
|                    | data) or a scenario value                                    |
| both               | `NativeOrScipy` and a node failed (Scipy repeats it)         |
| `eligible`         | the scenario returns its right-hand side                     |
| `eligible`         | scenarios of one tree with different integrators             |
| `eligible`         | a run continues across an `Edit`; a `Push` open across one   |
| `run`              | a zero-length `IntegrateTo` (`Simulator` refuses it);        |
|                    | `initialise` below a root; checkpoint names the compiled     |
|                    | model doesn't have; the C side refuses the tree              |
| `forward_eligible` | a moving step boundary (expression durations, Phase 3b), or  |
|                    | one before the node                                          |
| `forward_eligible` | after the node's leading `Edit` / `SetValues`: a structure   |
|                    | change, `initialise`, a run continuing the parent's clock,   |
|                    | unbalanced `Push` / `Pop`                                    |
| `run_forward`      | a later `SetValues` of a parameter an initial assignment     |
|                    | reads, or of an unknown name; an `Emit` without a run;       |
|                    | `t_eval` out of order, before the step or ending before it   |
| `run_forward`      | C fails the node with a bad tree, an unsupported op, dp/dθ   |
|                    | of a parameter without a direction, or a singular            |
|                    | steady-state system (no conserved totals: ODE models)        |
|                    | (Native's other failures fail the scenario, as in Python)    |
"""

from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import sympy

from mxlpy.analysis._model import Ids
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
)
from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    backend_module,
    cached,
    lower_checked,
)
from mxlpy.simulation import Simulation

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.analysis._ops import Executor
    from mxlpy.analysis._spec import Value
    from mxlpy.integrators._native.lower import Lowered
    from mxlpy.integrators.abstract import IntegratorType

__all__ = ["eligible", "forward_eligible", "run", "run_forward", "value_function"]

_LOGGER = logging.getLogger(__name__)

# op_tree.h
OT_SET, OT_RESTART, OT_INTEGRATE, OT_STEADY = 0, 1, 2, 3
OT_PUSH, OT_POP, OT_EMIT, OT_EMIT_STATE, OT_DISCARD = 4, 5, 6, 7, 8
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
    """One `mxn_run_tree` call's tree (op_tree.h `OtTree`), filled by `Lowering`."""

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

    def op(self, code: int, iargs: list[int] = (), dargs: list[float] = ()) -> int:  # type: ignore[assignment]
        """Append an op; its index."""
        self.op_code.append(code)
        self.op_iarg.append(len(self.iargs))
        self.op_darg.append(len(self.dargs))
        self.iargs += list(iargs)
        self.dargs += [float(d) for d in dargs]
        return len(self.op_code) - 1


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


@dataclass
class _Model:
    """One structure's compiled model and its call-local functions."""

    m: Any
    structure: tuple[str, ...]
    low: Lowered
    var_names: list[str]
    ids: Ids
    rhs: Any
    fns: list[ValueFunction] = field(default_factory=list)


@dataclass
class _NodeInfo:
    """Where a tree node's output goes."""

    tree: TreeNode
    k: int
    # its root's index among the call's roots
    root: int = 0
    # op index -> the Emit it ends (scenario output), the EmitState it records
    emits: dict[int, Emit] = field(default_factory=dict)
    states: dict[int, EmitState] = field(default_factory=dict)
    shifts: dict[int, float] = field(default_factory=dict)


class Lowering:
    """Lowers single-structure op lists onto a `Wire` (one SET / INTEGRATE / ... per op)."""

    def __init__(
        self,
        model: _Model,
        backend: str,
        *,
        tolerance: float,
        rel_norm: bool,
        gradient: bool = False,
    ) -> None:
        """Lower ops of `model`'s structure; `gradient`: SETs carry S and dp/dθ."""
        self.model = model
        self.backend = backend
        self.tolerance = tolerance
        self.rel_norm = rel_norm
        self.gradient = gradient
        self.wire = Wire()
        self.nodes: list[_NodeInfo] = []

    def _set(self, op: SetValues, parameters: set[str]) -> None:
        """A SET: constants as (index, value), expressions by a compiled pre function."""
        mo = self.model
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
                if name not in idx or (kind == "parameters" and name not in parameters):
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

    def node(
        self,
        tree: TreeNode,
        ops: list[Op],
        parent: int,
        parameters: set[str],
        *,
        record: bool,
    ) -> _NodeInfo:
        """Append a node with `ops` (no `Edit` that changes the structure)."""
        w = self.wire
        k = len(w.parent)
        info = _NodeInfo(tree, k)
        w.parent.append(parent)
        w.node_model.append(0)
        w.flags.append(OT_NODE_RECORD if record else 0)
        w.op_start.append(len(w.op_code))
        t, first = 0.0, True
        for op in ops:
            match op:
                case Edit():
                    continue  # the structure doesn't change (checked by `eligible`)
                case SetValues(initialise=True):
                    msg = "initialise below a root"
                    raise NativeUnsupported(msg)
                case SetValues():
                    self._set(op, parameters)
                case Restart():
                    w.op(OT_RESTART)
                    t, first = 0.0, True
                case IntegrateTo():
                    end = float(op.t_end if op.t_eval is None else op.t_eval[-1])
                    if end <= t:
                        # `Simulator` refuses it (a failed scenario in Python); the C
                        # executor would record the carried state
                        msg = "a zero-length IntegrateTo"
                        raise NativeUnsupported(msg)
                    grid = integrate_grid(op, t, first=first)
                    w.op(OT_INTEGRATE, [len(grid)], [float(op.t_end), *grid])
                    t, first = float(op.t_end), False
                case ToSteadyState(tolerance=tol):
                    tolerance = self.tolerance if tol is None else float(tol)
                    w.op(
                        OT_STEADY,
                        [OT_SS_WINDOWS, int(self.rel_norm), OT_SS_SENS_IFT, 1, 1],
                        [tolerance, 0.0],
                    )
                    first = False
                case Push():
                    w.op(OT_PUSH)
                case Pop():
                    w.op(OT_POP)
                case Emit(keep=keep):
                    shift = float(keep[-1]) if keep is not None else t
                    i = w.op(OT_EMIT, [], [shift])
                    info.emits[i] = op
                    info.shifts[i] = shift
                case EmitState():
                    i = w.op(OT_EMIT_STATE)
                    info.states[i] = op
                case Discard():
                    w.op(OT_DISCARD)
        w.op_count.append(len(w.op_code) - w.op_start[-1])
        self.nodes.append(info)
        return info


###############################################################################
# Eligibility
###############################################################################


def _cut(ops: list[Op], structure: tuple[str, ...]) -> int:
    """Index of the first `Edit` in `ops` that changes `structure` (len(ops): none)."""
    for i, op in enumerate(ops):
        if isinstance(op, Edit) and op.structure != structure:
            return i
    return len(ops)


def _structures(root: TreeNode) -> tuple[set[tuple[str, ...]], str | None]:
    """Every structure of `root`'s tree, and why it can't be split at its edits.

    The host splits a tree at each `Edit` that changes the structure (one C
    call per single-structure segment, the checkpoint mapped by `_edit`), so
    a run must restart after such an edit and no `Push` may be open across it.
    """
    found: set[tuple[str, ...]] = set()
    why: str | None = None

    def walk(node: TreeNode, structure: tuple[str, ...], depth: int) -> None:
        nonlocal why
        after_edit = False
        for i, op in enumerate(node.ops):
            match op:
                case Edit(structure=new) if new != structure:
                    structure = new
                    after_edit = i > 0 or node.scenario.from_ is not None
                    if depth:
                        why = why or "a Push is open across an Edit"
                case IntegrateTo() | ToSteadyState() if after_edit:
                    why = why or "a run continues across an Edit"
                case Restart():
                    after_edit = False
                case Push():
                    depth += 1
                case Pop():
                    depth -= 1
        found.add(structure)
        for child in node.children:
            walk(child, structure, depth)

    walk(root, (), 0)
    return found, why


def lowered(m: Any) -> Lowered:
    """The model lowered for Native (`lower_checked`), once per structure."""
    return cached(m, ("op_tree_lowered",), lambda: lower_checked(m, [])[0])


def _root_structure(root: TreeNode) -> tuple[str, ...]:
    match root.ops:
        case [Edit(structure=structure), *_]:
            return structure
    return ()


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
    """The C executor's settings of a `Native` (or `NativeOrScipy`) integrator.

    Raises `NativeUnsupported` for other integrators and methods.
    """
    from mxlpy.analysis._integrator import (  # noqa: PLC0415
        NativeOrScipy,
        radau5_tolerances,
    )
    from mxlpy.forward_sensitivities._core import _unwrap  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import native_options  # noqa: PLC0415
    from mxlpy.integrators.int_native import Native, _pick_backend  # noqa: PLC0415

    base, keywords = _unwrap(integrator)
    kwargs = cast("dict[str, Any]", keywords)
    get: Callable[[str], Any]
    if base is NativeOrScipy:
        method = str(kwargs["method"])
        rtol, atol = float(kwargs["rtol"]), float(kwargs["atol"])
        if method == "Radau":
            rtol, atol = radau5_tolerances(rtol, atol)
        try:
            backend = _pick_backend()
        except ImportError as e:
            raise NativeUnsupported(str(e)) from e
        fallback = True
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
    CVODE BDF / Adams) for every scenario, no events, a model Native can
    compile without arrays or data, and structure changes only at roots
    (stage chains with edits run in Python).
    """
    if not isinstance(executor.carrier, NoDerivatives):
        return "the C executor carries values only here"
    settings = set()
    stack = [root]
    while stack:
        n = stack.pop()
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
    structures, why = _structures(root)
    if why is not None:
        return why
    for structure in sorted(structures):
        m = executor.model_for(structure)
        if getattr(m, "_events", None):
            return "the model has events"
        try:
            lowered(m)
        except NativeUnsupported as e:
            return str(e)
    return None


###############################################################################
# Calls
###############################################################################


def _library(backend: str) -> Callable[[str, list[Any]], Any]:
    """A caller of the solver library's exports: name, then (kind, value) arguments."""
    from mxlpy.integrators._native.calls import call_llvm, call_wasm  # noqa: PLC0415

    if backend == "wasm":
        from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

        return lambda name, args: call_wasm(_runtime(), name, args)
    import mxlpy_native  # noqa: PLC0415

    lib = mxlpy_native.load()
    return lambda name, args: call_llvm(getattr(lib, name), args)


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
        ("null", None),
        ("ints", wire.op_iarg),
        ("ints", wire.op_darg),
        ("i", len(wire.iargs)),
        ("ints", wire.iargs),
        ("i", len(wire.dargs)),
        ("doubles", np.asarray(wire.dargs, dtype=float)),
    ]


@dataclass
class Sens:
    """Forward sensitivities of one `mxn_run_tree` call (op_tree.h `OtModel`).

    `n_wrt` directions; `dir_par` the compiled parameter directions (indices
    into the parameter vector); the augmented systems (`aug_direct` may be
    None); the conserved totals `link` (n_link x n_y); the roots' S (n_wrt x
    n_y each) and dp/dθ `P` (n_wrt x n_pars each), concatenated in root order.
    """

    n_wrt: int
    dir_par: list[int]
    aug_direct: Any | None
    aug_general: Any
    link: np.ndarray
    root_s: np.ndarray
    root_p: np.ndarray


@dataclass
class Rows:
    """`mxn_run_tree`'s result: every emitted row and every node's status.

    With sensitivities, `s` (rows x n_wrt x n_y) and `dp` (rows x n_wrt x
    n_pars) per row and a checkpoint's (x, p, offset, S, P, clock).
    """

    node: np.ndarray
    op: np.ndarray
    t_local: np.ndarray
    x: np.ndarray
    p: np.ndarray
    status: np.ndarray
    checkpoints: dict[int, tuple[np.ndarray, np.ndarray, float]]
    s: np.ndarray | None = None
    dp: np.ndarray | None = None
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
) -> int:
    """`mxn_model_add` of `model` (holding Native's lock); its handle.

    `derived`: compiled derived targets and their gradients [d/dx, d/dp] (a
    fit's), with `n_derived` outputs.
    """
    from mxlpy.integrators._native.calls import pointers  # noqa: PLC0415

    n_y, n_p = len(model.var_names), len(model.low.par_names)
    fn_addrs = pointers([f.value for f in model.fns], len(model.fns))
    rhs = pointers([model.rhs], 1)[0]
    if sens is None:
        dirs: list[Any] = [("i", 0), ("ints", []), ("ptr", 0), ("ptr", 0)]
        link: list[Any] = [("i", 0), ("doubles", np.zeros(1))]
        grads: list[Any] = [("null", None)]
    else:
        if any(f.gradient is None for f in model.fns):
            msg = "a SET value without its gradient"
            raise NativeUnsupported(msg)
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
        grads = [("ptrs", pointers([f.gradient for f in model.fns], len(model.fns)))]
    handle = int(
        call(
            "mxn_model_add",
            [
                ("i", n_y),
                ("i", n_p),
                ("ptr", rhs),
                ("ptr", 0),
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
    return handle


def call_tree(
    backend: str,
    model: _Model,
    wire: Wire,
    roots: list[Checkpoint],
    *,
    solver: int,
    rtol: float,
    atol: float,
    nmax: int,
    sens: Sens | None = None,
    root_p: np.ndarray | None = None,
) -> Rows:
    """Register the model, run the tree from `roots`, read the rows.

    Values only, or forward sensitivities with `sens`. `root_p`: the roots'
    parameter vectors (default: the checkpoints' values by name).
    """
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    call = _library(backend)
    par_names, var_names = model.low.par_names, model.var_names
    root_x = np.array([r.variables[k] for r in roots for k in var_names], dtype=float)
    if root_p is None:
        root_p = np.array(
            [r.parameters[k] for r in roots for k in par_names], dtype=float
        )
    n_y, n_p, n_nodes = len(var_names), len(par_names), len(wire.parent)
    w = 0 if sens is None else sens.n_wrt
    with _LOCK:
        handle = _register(call, model, sens)
        try:
            rc = int(
                call(
                    "mxn_run_tree",
                    [
                        *_tree_args(wire, [handle]),
                        ("doubles", root_x),
                        ("doubles", np.asarray(root_p, dtype=float)),
                        ("null", None) if sens is None
                        else ("doubles", np.ascontiguousarray(sens.root_s).ravel()),
                        ("null", None) if sens is None
                        else ("doubles", np.ascontiguousarray(sens.root_p).ravel()),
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
            n_rows = int(call("mxn_tree_rows", []))
            node = np.zeros(max(n_rows, 1), dtype=np.int32)
            op = np.zeros(max(n_rows, 1), dtype=np.int32)
            t_local = np.zeros(max(n_rows, 1))
            x = np.zeros(max(n_rows * n_y, 1))
            p = np.zeros(max(n_rows * n_p, 1))
            s = np.zeros(max(n_rows * w * n_y, 1))
            dp = np.zeros(max(n_rows * w * n_p, 1))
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
        finally:
            call("mxn_tree_free", [])
            call("mxn_model_remove", [("i", handle)])
    return Rows(
        node=node[:n_rows].copy(),
        op=op[:n_rows].copy(),
        t_local=t_local[:n_rows].copy(),
        x=x[: n_rows * n_y].reshape(n_rows, n_y),
        p=p[: n_rows * n_p].reshape(n_rows, n_p),
        status=status[:n_nodes].copy(),
        checkpoints=checkpoints,
        s=s[: n_rows * w * n_y].reshape(n_rows, w, n_y) if w else None,
        dp=dp[: n_rows * w * n_p].reshape(n_rows, w, n_p) if w else None,
        sens_checkpoints=sens_checkpoints,
    )


###############################################################################
# execute
###############################################################################


def _compiled_model(
    executor: Executor, structure: tuple[str, ...], backend: str
) -> _Model:
    from mxlpy.integrators._native.compiled import shared_plain  # noqa: PLC0415

    m = executor.model_for(structure)
    low = lowered(m)
    entry = shared_plain(m, backend=backend, par_names=low.par_names)
    return _Model(
        m=m,
        structure=structure,
        low=low,
        var_names=list(m.get_variable_names()),
        ids=Ids.of(m),
        rhs=entry.compiled,
    )


def _root_start(executor: Executor, root: TreeNode) -> tuple[Checkpoint, list[Op]]:
    """A root's leading `Edit` and `SetValues` run in Python: its start, and the other ops."""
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


@dataclass
class _Item:
    """A single-structure piece of a root's tree for one C call.

    `ops`: what is left of `node`'s ops (up to its next structure-changing
    `Edit`, which ends the piece), started from `cp`.
    """

    root: int
    node: TreeNode
    ops: list[Op]
    cp: Checkpoint
    structure: tuple[str, ...]
    settings: Settings


def _names(node: TreeNode) -> set[str]:
    out = {node.scenario.name}
    for child in node.children:
        out |= _names(child)
    return out


def run(
    executor: Executor,
    roots: list[TreeNode],
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> list[TreeNode]:
    """Run the eligible roots in C; the roots left for the Python executor.

    Output frames go to `out` as `Executor.run` appends them, failed scenarios
    (with `allowFailure`, and their continuations) to `failed`; any other
    failure raises `ScenarioFailed`. A tree is split at every `Edit` that
    changes the structure: each round runs the pieces of every structure in
    one C call each, and a piece ending at an edit continues in the next
    round from its final state mapped to the new structure (`_edit`: kept
    by name, new names from the edited model's defaults).
    """
    rest: list[TreeNode] = []
    items: list[_Item] = []
    for i, root in enumerate(roots):
        # setData edits read the analysis' data, as in Executor.run
        executor._data = root.scenario.data  # noqa: SLF001
        if (why := eligible(executor, root)) is not None:
            _LOGGER.debug("Scenario %s runs in Python: %s", root.scenario.name, why)
            rest.append(root)
            continue
        settings = solver_settings(executor.integrator(root.scenario))
        cp, ops = _root_start(executor, root)
        items.append(_Item(i, root, ops, cp, _root_structure(root), settings))
    python: set[int] = set()
    while items:
        groups: dict[tuple[tuple[str, ...], Settings], list[_Item]] = {}
        for item in items:
            groups.setdefault((item.structure, item.settings), []).append(item)
        items = []
        for (structure, settings), members in groups.items():
            try:
                more, retry = _run_group(
                    executor, structure, settings, members, out=out, failed=failed
                )
            except NativeUnsupported as e:
                _LOGGER.debug("Scenarios run in Python: %s", e)
                more, retry = [], {m.root for m in members}
            items += more
            python |= retry
        items = [m for m in items if m.root not in python]
    for i in sorted(python):
        # earlier pieces of a tree that runs in Python after all
        for name in _names(roots[i]):
            out.pop(name, None)
            failed.discard(name)
        rest.append(roots[i])
    return rest


def _run_group(
    executor: Executor,
    structure: tuple[str, ...],
    settings: Settings,
    items: list[_Item],
    *,
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> tuple[list[_Item], set[int]]:
    """One C call for `items`: the pieces continuing after an edit, the roots to rerun.

    Roots with a failed node rerun in Python if the integrator falls back
    (`NativeOrScipy`).
    """
    from mxlpy.integrators.int_native import args_time_course  # noqa: PLC0415

    carrier = executor.carrier
    assert isinstance(carrier, NoDerivatives)  # noqa: S101
    model = _compiled_model(executor, structure, settings.backend)
    lowering = Lowering(
        model, settings.backend, tolerance=carrier.tolerance, rel_norm=carrier.rel_norm
    )
    starts: list[Checkpoint] = []
    parameters = set(executor.initial(structure).parameters)
    # node index -> (its item, the ops after its cut)
    cuts: dict[int, tuple[_Item, list[Op]]] = {}

    def add(item: _Item, node: TreeNode, ops: list[Op], parent: int) -> None:
        at = _cut(ops, structure)
        info = lowering.node(node, ops[:at], parent, parameters, record=True)
        info.root = len(starts) - 1
        if at < len(ops):
            lowering.wire.flags[info.k] |= OT_NODE_CHECKPOINT
            cuts[info.k] = (item, ops[at:])
            return
        for child in node.children:
            add(item, child, list(child.ops), info.k)

    for item in items:
        cp = item.cp
        if set(cp.variables) != set(model.var_names) or not set(
            model.low.par_names
        ) <= set(cp.parameters):
            msg = "the checkpoint and the compiled model have other names"
            raise NativeUnsupported(msg)
        starts.append(cp)
        add(item, item.node, item.ops, -1)
    rows = call_tree(
        settings.backend,
        model,
        lowering.wire,
        starts,
        solver=settings.solver,
        rtol=settings.rtol,
        atol=settings.atol,
        nmax=settings.nmax,
    )
    failed_items = (
        {info.root for info in lowering.nodes if int(rows.status[info.k]) < 0}
        if settings.fallback
        else set()
    )
    if failed_items:
        _LOGGER.debug(
            "Native failed a solve, %d scenario trees run in Python", len(failed_items)
        )
    _collect(
        executor,
        model,
        lowering,
        rows,
        starts=starts,
        out=out,
        failed=failed,
        skip=failed_items,
        args_fn=None
        if settings.fallback
        else partial(args_time_course, backend=settings.backend),
    )
    more: list[_Item] = []
    for k, (item, ops) in cuts.items():
        if lowering.nodes[k].root in failed_items:
            continue
        node = lowering.nodes[k].tree
        if int(rows.status[k]) != OT_OK:
            # `_collect` failed the node; its continuations never ran
            for child in node.children:
                for name in _names(child):
                    failed.add(name)
                    out.pop(name, None)
            continue
        x, p, offset = rows.checkpoints[k]
        start = starts[lowering.nodes[k].root]
        cp = replace(
            start,
            offset=offset,
            variables=dict(zip(model.var_names, map(float, x), strict=True)),
            parameters={
                **start.parameters,
                **dict(zip(model.low.par_names, map(float, p), strict=True)),
            },
            structure=structure,
        )
        edit = ops[0]
        assert isinstance(edit, Edit)  # noqa: S101
        cp = executor._edit(cp, edit.structure)  # noqa: SLF001
        more.append(_Item(item.root, node, ops[1:], cp, edit.structure, item.settings))
    return more, {items[i].root for i in failed_items}


def _collect(
    executor: Executor,
    model: _Model,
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
    infos = lowering.nodes
    names = model.var_names
    par_names = model.low.par_names
    carrier = executor.carrier
    assert isinstance(carrier, NoDerivatives)  # noqa: S101
    # Offsets as the Python executor hands them on: roots start at their own
    offsets: dict[int, float] = {}
    for info in infos:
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
                cp = Checkpoint(
                    offset=offset,
                    variables=dict(zip(names, map(float, rows.x[r]), strict=True)),
                    parameters=dict(zip(par_names, map(float, rows.p[r]), strict=True)),
                    structure=model.structure,
                )
                executor._sync(model.m, cp.parameters)  # noqa: SLF001
                out.setdefault(info.states[e].scenario, []).append(
                    _state_frame(model.m, cp)
                )
                continue
            # one segment per integrating op, as `Simulator` keeps them
            runs: list[list[int]] = []
            while at < len(node_rows) and int(rows.op[node_rows[at]]) < e:
                r = node_rows[at]
                if not runs or int(rows.op[runs[-1][-1]]) != int(rows.op[r]):
                    runs.append([])
                runs[-1].append(r)
                at += 1
            segments = [
                pd.DataFrame(rows.x[run], index=rows.t_local[run], columns=names)
                for run in runs
            ]
            seg_params = [
                dict(zip(par_names, map(float, rows.p[run[0]]), strict=True))
                for run in runs
            ]
            sim = Simulation(
                model=model.m,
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
    or reused Jacobians, no events, and after the node's leading `Edit` /
    `SetValues` (which run in Python, with the initial values' chain): no
    structure change, no `initialise`, no parameter an initial assignment
    reads, no moving step boundary (`start` / `end` expressions, Phase 3b),
    balanced `Push` / `Pop`, and every run starting with `Restart`.
    """
    carrier = executor.carrier
    if not isinstance(carrier, ForwardCarrier) or carrier.mode != "forward":
        return "the C executor carries values or forward sensitivities"
    if carrier._clock is not None:  # noqa: SLF001
        return "a moving step end before the node"
    try:
        settings = solver_settings(executor.integrator(node.scenario))
    except NativeUnsupported as e:
        return str(e)
    if settings.analytic_jacobian or settings.reuse_jacobian:
        return "the C executor runs finite-difference Jacobians, evaluated every step"
    ops = node.ops[_lead(node) :]
    lead_structure = next(
        (op.structure for op in node.ops[: _lead(node)] if isinstance(op, Edit)), None
    )
    depth, restarted = 0, False
    for op in ops:
        match op:
            case Edit(structure=structure) if structure != lead_structure:
                return "a structure changes inside the node"
            case SetValues(initialise=True):
                return "initialise after the node's first op"
            case IntegrateTo(start=start, end=end) if (
                start is not None or end is not None
            ):
                return "a moving step boundary (expression duration)"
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


def _forward_grid(op: IntegrateTo, t: float) -> list[float]:
    """The run-clock times `ForwardCarrier.integrate` records for `op` from `t`."""
    if op.t_eval is not None:
        times = [float(v) for v in op.t_eval]
    elif op.steps is not None:
        times = [float(v) for v in np.linspace(t, float(op.t_end), op.steps)]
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


def _link_matrix(m: Any, var_names: list[str]) -> np.ndarray:
    """Conserved totals (rows L with L N = 0) of a kinetic model, else none.

    Steady states with conserved moieties need them (op_tree.h
    `OT_SS_SENS_IFT`); without them a singular Jacobian fails the node, which
    then runs in Python.
    """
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


def run_forward(executor: Executor, node: TreeNode, cp: Checkpoint) -> Checkpoint:
    """Run `node` with forward sensitivities in one C call; its end checkpoint.

    The leading `Edit` / `SetValues` run in Python (the initial values'
    chain), the rest as one C node from the carrier's (x, S) and dp/dθ (its
    chain), each later `SetValues` through compiled values and gradients.
    The rows are replayed through `ForwardCarrier` (`_record`, `emit`,
    `step`), so the recorded `ForwardSensitivities` are made as in Python.
    Raises `NativeUnsupported` (carrier and checkpoint untouched) for what
    runs in Python, `ScenarioFailed` for a failed simulation.
    """
    from mxlpy.integrators._native.compiled import shared_augmented  # noqa: PLC0415

    carrier = executor.carrier
    assert isinstance(carrier, ForwardCarrier)  # noqa: S101
    if (why := forward_eligible(executor, node)) is not None:
        raise NativeUnsupported(why)
    s = node.scenario
    settings = solver_settings(executor.integrator(s))
    n_lead = _lead(node)

    # the leading ops' checkpoint (pure), to compile and lower against
    lead_cp = cp
    for op in node.ops[:n_lead]:
        match op:
            case Edit(structure=structure):
                lead_cp = executor._edit(lead_cp, structure)  # noqa: SLF001
            case SetValues():
                lead_cp = executor._set(lead_cp, op)  # noqa: SLF001
    m = executor.model_for(lead_cp.structure)
    if getattr(m, "_events", None):
        msg = "the model has events"
        raise NativeUnsupported(msg)
    model = _compiled_model(executor, lead_cp.structure, settings.backend)
    setup = carrier.setup
    if setup.var_names != model.var_names:
        msg = "the sensitivities are compiled for other variables"
        raise NativeUnsupported(msg)
    par_names = model.low.par_names
    if missing := [k for k in setup.compiled_wrt if k not in par_names]:
        msg = f"compiled parameters {missing} aren't Native's"
        raise NativeUnsupported(msg)
    dir_par = [par_names.index(k) for k in setup.compiled_wrt]
    n_wrt = len(carrier.wrt)
    lowering = Lowering(
        model,
        settings.backend,
        tolerance=carrier.tolerance,
        rel_norm=carrier.rel_norm,
        gradient=True,
    )
    w = lowering.wire
    record = carrier.recording
    w.parent.append(-1)
    w.node_model.append(0)
    w.flags.append(OT_NODE_CHECKPOINT | (OT_NODE_RECORD if record else 0))
    w.op_start.append(0)
    lowered: list[Op] = []
    set_names: set[str] = set()
    parameters = set(lead_cp.parameters)
    t, depth, simulated = 0.0, 0, False
    try:
        for op in node.ops[n_lead:]:
            match op:
                case Edit() | EmitState():
                    continue
                case SetValues():
                    lowering._set(op, parameters)  # noqa: SLF001
                    if depth == 0:
                        set_names |= {model.ids.name(k) for k in op.parameters}
                    if op.parameters and ForwardCarrier._moves_assignments(m, op):  # noqa: SLF001
                        msg = "a parameter an initial assignment reads is set"
                        raise NativeUnsupported(msg)
                case Restart():
                    w.op(OT_RESTART)
                    t, simulated = 0.0, False
                case IntegrateTo():
                    grid = _forward_grid(op, t)
                    w.op(OT_INTEGRATE, [len(grid)], [float(op.t_end), *grid])
                    t, simulated = float(op.t_end), True
                case ToSteadyState(tolerance=tol):
                    tolerance = carrier.tolerance if tol is None else float(tol)
                    w.op(
                        OT_STEADY,
                        [OT_SS_WINDOWS, int(carrier.rel_norm), OT_SS_SENS_IFT, 1, 0],
                        [tolerance, 0.0],
                    )
                    simulated = True
                case Push():
                    w.op(OT_PUSH)
                    depth += 1
                case Pop():
                    w.op(OT_POP)
                    depth -= 1
                case Emit(keep=keep):
                    if not simulated:
                        msg = "an Emit without a simulation"
                        raise NativeUnsupported(msg)
                    w.op(OT_EMIT, [], [float(keep[-1]) if keep is not None else t])
                case Discard():
                    w.op(OT_DISCARD)
            if not isinstance(op, (Edit, EmitState)):
                lowered.append(op)
    except KeyError as e:
        raise NativeUnsupported(str(e)) from e
    w.op_count.append(len(w.op_code))

    entry = _plain_entry(executor, lead_cp.structure, settings.backend)
    aug_general = shared_augmented(
        m, setup.compiled_wrt, n_wrt, backend=settings.backend, plain=entry
    )
    aug_direct = (
        shared_augmented(
            m, setup.compiled_wrt, 0, backend=settings.backend, plain=entry
        )
        if len(setup.compiled_wrt) == n_wrt
        else None
    )

    # From here on the carrier moves: restored if the node runs in Python after all
    saved = _carrier_state(carrier)
    try:
        start = cp
        for op in node.ops[:n_lead]:
            before = start
            match op:
                case Edit(structure=structure):
                    start = executor._edit(start, structure)  # noqa: SLF001
                    carrier.step(m, before, start, op)
                case SetValues():
                    start = executor._set(start, op)  # noqa: SLF001
                    executor._sync(m, start.parameters)  # noqa: SLF001
                    carrier.set_values(m, before, start, op)
        executor._sync(m, start.parameters)  # noqa: SLF001
        from mxlpy.integrators._native.compiled import parameters as values_of  # noqa: PLC0415

        p0 = values_of(m, par_names)
        s0 = carrier.s if carrier.s is not None else setup.s0
        chain = carrier.setup.chain
        root_dp = np.zeros((n_wrt, len(par_names)))
        root_dp[:, dir_par] = chain.T
        sens = Sens(
            n_wrt=n_wrt,
            dir_par=dir_par,
            aug_direct=aug_direct,
            aug_general=aug_general,
            link=_link_matrix(m, model.var_names),
            root_s=np.asarray(s0, dtype=float).T,
            root_p=root_dp,
        )
        rows = call_tree(
            settings.backend,
            model,
            w,
            [start],
            solver=settings.solver,
            rtol=settings.rtol,
            atol=settings.atol,
            nmax=settings.nmax,
            sens=sens,
            root_p=p0,
        )
        _check_status(int(rows.status[0]), s.name, fallback=settings.fallback)
        end = _replay(
            executor, m, model, lowered, rows=rows, start=start, dir_par=dir_par
        )
    except NativeUnsupported:
        _restore(carrier, saved)
        executor._sync(m, cp.parameters)  # noqa: SLF001
        raise
    # the chain rows of the parameters set at depth 0 (`ForwardCarrier.set_values`)
    _, dp_end, clock = rows.sens_checkpoints[0]
    for name in set_names & set(setup.compiled_wrt):
        carrier._set_rows[name] = dp_end[:, par_names.index(name)].copy()  # noqa: SLF001
    carrier._t = clock  # noqa: SLF001
    return end


def _plain_entry(executor: Executor, structure: tuple[str, ...], backend: str) -> Any:
    from mxlpy.integrators._native.compiled import shared_plain  # noqa: PLC0415

    m = executor.model_for(structure)
    return shared_plain(m, backend=backend, par_names=lowered(m).par_names)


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


def _replay(
    executor: Executor,
    m: Any,
    model: _Model,
    ops: list[Op],
    *,
    rows: Rows,
    start: Checkpoint,
    dir_par: list[int],
) -> Checkpoint:
    """Hand C's rows to the carrier op by op; the node's end checkpoint."""
    carrier = executor.carrier
    assert isinstance(carrier, ForwardCarrier)  # noqa: S101
    assert rows.s is not None  # noqa: S101
    assert rows.dp is not None  # noqa: S101
    par_names = model.low.par_names
    by_op: dict[int, list[int]] = {}
    for r, i in enumerate(rows.op):
        by_op.setdefault(int(i), []).append(r)
    known = set(start.parameters)

    def params(p: np.ndarray) -> dict[str, float]:
        return {k: float(v) for k, v in zip(par_names, p, strict=True) if k in known}

    cp = start
    t = 0.0
    for i, op in enumerate(ops):
        match op:
            case IntegrateTo() | ToSteadyState():
                if isinstance(op, IntegrateTo):
                    t = float(op.t_end)
                if (got := by_op.get(i)) is None or not carrier.recording:
                    continue
                dp = rows.dp[got[0]]
                carrier.setup = replace(carrier.setup, chain=dp[:, dir_par].T.copy())
                executor._sync(m, {**cp.parameters, **params(rows.p[got[0]])})  # noqa: SLF001
                carrier._record(  # noqa: SLF001
                    m,
                    rows.t_local[got],
                    rows.x[got],
                    np.transpose(rows.s[got], (0, 2, 1)),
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
    x_end, p_end, _ = rows.checkpoints[0]
    s_end, dp_end, _ = rows.sens_checkpoints[0]
    carrier.s = s_end.T.copy()
    carrier.setup = replace(carrier.setup, chain=dp_end[:, dir_par].T.copy())
    end = replace(
        cp,
        variables=dict(zip(model.var_names, map(float, x_end), strict=True)),
        parameters={**start.parameters, **params(p_end)},
    )
    executor._sync(m, end.parameters)  # noqa: SLF001
    return end
