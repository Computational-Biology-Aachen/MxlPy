# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""Op trees in compiled code: mxl-solvers' op-tree executor (#296, #288 Phase 1).

`Executor.execute` hands value-only trees (`NoDerivatives`) of a `Native`
integrator to `run`: one `mxn_run_tree` call (mxlpy-native, or MxlPy's
solvers.wasm) per model structure runs every root of that structure with its
`from` continuations, each shared prefix once. The C executor mirrors the
Python one op by op (`_ops.Executor.run`): the host only splits at `Edit`
(here: each root's `Edit` + `initialise` `SetValues` run in Python, on the
root's start checkpoint), expands every `IntegrateTo` into the grid of output
points the Python `Simulator` would record, and compiles every `SetValues`
expression over the incoming state (`init.` / `param.`) into a function the
executor calls. The Python executor stays the reference and the fallback:
`eligible` says why a tree can't run compiled (logged at debug level).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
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

__all__ = ["eligible", "run", "value_function"]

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
        self, model: _Model, backend: str, *, tolerance: float, rel_norm: bool
    ) -> None:
        """Lower ops of `model`'s structure."""
        self.model = model
        self.backend = backend
        self.tolerance = tolerance
        self.rel_norm = rel_norm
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
                        json.dumps(values, sort_keys=True),
                    ),
                    partial(
                        value_function,
                        mo.low,
                        values,
                        mo.ids,
                        mo.var_names,
                        self.backend,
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


def _structure_changes(node: TreeNode, structure: tuple[str, ...]) -> bool:
    """Whether a node's ops (after a root's leading `Edit`) change the structure."""
    for i, op in enumerate(node.ops):
        if isinstance(op, Edit) and op.structure != structure:
            if i == 0 and node.scenario.from_ is None:
                structure = op.structure
                continue
            return True
    return any(_structure_changes(c, structure) for c in node.children)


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
    if _structure_changes(root, ()):
        return "a structure changes below a root"
    m = executor.model_for(_root_structure(root))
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
class Rows:
    """`mxn_run_tree`'s result: every emitted row and every node's status."""

    node: np.ndarray
    op: np.ndarray
    t_local: np.ndarray
    x: np.ndarray
    p: np.ndarray
    status: np.ndarray
    checkpoints: dict[int, tuple[np.ndarray, np.ndarray, float]]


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
) -> Rows:
    """Register the model, run the tree from `roots`, read the rows; values only."""
    from mxlpy.integrators._native.calls import pointers  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    call = _library(backend)
    par_names, var_names = model.low.par_names, model.var_names
    root_x = np.array([r.variables[k] for r in roots for k in var_names], dtype=float)
    root_p = np.array([r.parameters[k] for r in roots for k in par_names], dtype=float)
    n_y, n_p, n_nodes = len(var_names), len(par_names), len(wire.parent)
    with _LOCK:
        fn_addrs = pointers([f.value for f in model.fns], len(model.fns))
        rhs = pointers([model.rhs], 1)[0]
        handle = int(
            call(
                "mxn_model_add",
                [
                    ("i", n_y),
                    ("i", n_p),
                    ("ptr", rhs),
                    ("ptr", 0),
                    ("i", 0),
                    ("ints", []),
                    ("ptr", 0),
                    ("ptr", 0),
                    ("i", 0),
                    ("doubles", np.zeros(1)),
                    ("i", len(fn_addrs)),
                    ("ptrs", fn_addrs),
                    ("null", None),
                    ("i", 0),
                    ("ptr", 0),
                    ("ptr", 0),
                ],
            )
        )
        if handle < 0:
            msg = f"the C executor couldn't register the model (code {handle})"
            raise NativeUnsupported(msg)
        try:
            rc = int(
                call(
                    "mxn_run_tree",
                    [
                        *_tree_args(wire, [handle]),
                        ("doubles", root_x),
                        ("doubles", root_p),
                        ("null", None),
                        ("null", None),
                        ("doubles", np.array([r.offset for r in roots], dtype=float)),
                        ("i", solver),
                        ("d", rtol),
                        ("d", atol),
                        ("i", nmax),
                        ("i", 0),
                    ],
                )
            )
            if rc != 0:
                msg = f"the C executor refused the tree ({_STATUS.get(rc, rc)})"
                raise NativeUnsupported(msg)
            n_rows = int(call("mxn_tree_rows", []))
            node = np.zeros(max(n_rows, 1), dtype=np.int32)
            op = np.zeros(max(n_rows, 1), dtype=np.int32)
            t_local = np.zeros(max(n_rows, 1))
            x = np.zeros(max(n_rows * n_y, 1))
            p = np.zeros(max(n_rows * n_p, 1))
            call(
                "mxn_tree_get_rows",
                [
                    ("iout", node),
                    ("iout", op),
                    ("null", None),
                    ("out", t_local),
                    ("out", x),
                    ("out", p),
                    ("null", None),
                    ("null", None),
                ],
            )
            status = np.zeros(max(n_nodes, 1), dtype=np.int32)
            call("mxn_tree_status", [("iout", status)])
            checkpoints = {}
            for k, flag in enumerate(wire.flags):
                if not flag & OT_NODE_CHECKPOINT:
                    continue
                cx, cp, oc = np.zeros(max(n_y, 1)), np.zeros(max(n_p, 1)), np.zeros(2)
                got = call(
                    "mxn_tree_checkpoint",
                    [("i", k), ("out", cx), ("out", cp), ("null", None), ("null", None),
                     ("out", oc)],
                )  # fmt: skip
                if int(got) == 0:
                    checkpoints[k] = (cx[:n_y].copy(), cp[:n_p].copy(), float(oc[0]))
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


def run(
    executor: Executor,
    roots: list[TreeNode],
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> list[TreeNode]:
    """Run the eligible roots in C; the roots left for the Python executor.

    Output frames go to `out` as `Executor.run` appends them, failed scenarios
    (with `allowFailure`, and their continuations) to `failed`; any other
    failure raises `ScenarioFailed`.
    """
    rest: list[TreeNode] = []
    groups: dict[tuple[tuple[str, ...], Settings], list[TreeNode]] = {}
    for root in roots:
        if (why := eligible(executor, root)) is not None:
            _LOGGER.debug("Scenario %s runs in Python: %s", root.scenario.name, why)
            rest.append(root)
            continue
        settings = solver_settings(executor.integrator(root.scenario))
        groups.setdefault((_root_structure(root), settings), []).append(root)
    for (structure, settings), members in groups.items():
        try:
            rest += _run_group(
                executor, structure, settings, members, out=out, failed=failed
            )
        except NativeUnsupported as e:
            _LOGGER.debug("Scenarios run in Python: %s", e)
            rest += members
    return rest


def _run_group(
    executor: Executor,
    structure: tuple[str, ...],
    settings: Settings,
    roots: list[TreeNode],
    *,
    out: dict[str, list[pd.DataFrame]],
    failed: set[str],
) -> list[TreeNode]:
    """One C call for `roots`; the roots to run in Python (failed with a fallback)."""
    from mxlpy.integrators.int_native import args_time_course  # noqa: PLC0415

    carrier = executor.carrier
    assert isinstance(carrier, NoDerivatives)  # noqa: S101
    model = _compiled_model(executor, structure, settings.backend)
    lowering = Lowering(
        model, settings.backend, tolerance=carrier.tolerance, rel_norm=carrier.rel_norm
    )
    starts: list[Checkpoint] = []
    parameters = set(executor.initial(structure).parameters)

    def add(node: TreeNode, ops: list[Op], parent: int, root: int) -> None:
        info = lowering.node(node, ops, parent, parameters, record=True)
        info.root = root
        for child in node.children:
            add(child, list(child.ops), info.k, root)

    for root in roots:
        cp, ops = _root_start(executor, root)
        if set(cp.variables) != set(model.var_names) or not set(
            model.low.par_names
        ) <= set(cp.parameters):
            msg = "the checkpoint and the compiled model have other names"
            raise NativeUnsupported(msg)
        starts.append(cp)
        add(root, ops, -1, len(starts) - 1)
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
        model,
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
