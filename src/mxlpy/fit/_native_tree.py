# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Scenario fit conditions in the compiled loop: op-tree experiments (#296).

Fits of analysis scenarios (`fit.Condition(scenario=...)`, one residual or a
joint fit of several) run in mxl-solvers' Levenberg-Marquardt loop over the
op-tree executor (`mxn_fit_init_tree`): every condition's `from` chain is a
path of the fit's tree, each shared prefix one node run once per evaluation,
each condition's own run a recorded node whose rows are its data points. A
model handle per structure (deduplicated by compiled content and fitted
names) is compiled before the first iteration, so compile failures surface
at the start.

A condition the executor can't run becomes a host experiment of the same C
session (`mxn_fit_tree_host`): its residuals and their Jacobian come from
the Python executor (`GradientResidual.residuals` / `jacobian`, forward
sensitivities with the same Native settings), through a ctypes callback
(llvm) or a host function in the wasm table. A failed host experiment is a
rejected step like a failed node; priors, bounds, the cancel hook and the
rejection cap stay in C. Each fit logs (INFO) which conditions run on the
host and why.

Host experiments (`_tree_reason`): a condition that isn't an analysis
scenario, a model without dynamics or with events, initial assignments
(their chain factors run in Python), fitted initial values, a
`postprocess_fn`, expression step durations (moving switch times, Phase
3b), noise or data the compiled residual can't express, data times that
don't map one to one onto the recorded run, and nodes `forward_eligible`
refuses.
"""

from __future__ import annotations

import ctypes as ct
import itertools
import logging
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from mxlpy._kinetic_builder import KineticModelBuilder
from mxlpy._ode_builder import OdeModelBuilder
from mxlpy.analysis import _native_tree as nt
from mxlpy.analysis._conditions import _ops, _retimed
from mxlpy.analysis._model import Ids
from mxlpy.analysis._ops import (
    Discard,
    Emit,
    EmitState,
    IntegrateTo,
    Pop,
    Push,
    Restart,
    SetValues,
    ToSteadyState,
)
from mxlpy.analysis._switch_times import bind_durations, moves
from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    initial_values,
    parameters,
    shared_augmented,
    shared_derived,
    shared_plain,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mxlpy.analysis._ops import Op
    from mxlpy.analysis._spec import Scenario
    from mxlpy.fit._gradient import GradientResidual
    from mxlpy.integrators._native.calls import Arg
    from mxlpy.types import Array

__all__ = ["HostPart", "TreeFit", "WasmSlot", "build"]

_LOGGER = logging.getLogger(__name__)
_TARGET_STATE, _TARGET_DERIVED = 0, 1


@dataclass
class HostPart:
    """A condition the host evaluates: residual rows of part `index` and why."""

    index: int
    rows: int
    reason: str


@dataclass
class _Handle:
    """One model structure of the fit, registered once (`mxn_model_add`)."""

    model: nt._Model
    sens: nt.Sens
    derived: list[str]
    derived_fns: list[Any]
    lowering: nt.Lowering


@dataclass
class TreeFit:
    """`mxn_fit_init_tree`'s problem: the tree, its observations, the host parts."""

    backend: str
    theta: list[str]
    handles: list[_Handle] = field(default_factory=list)
    wire: nt.Wire = field(default_factory=nt.Wire)
    root_x: list[float] = field(default_factory=list)
    root_p: list[float] = field(default_factory=list)
    theta_idx: list[list[int]] = field(default_factory=list)
    # targets: (part, name), with their part's handle and scale
    targets: list[tuple[int, str]] = field(default_factory=list)
    target_handle: list[int] = field(default_factory=list)
    target_scale: list[float] = field(default_factory=list)
    obs_n: list[int] = field(default_factory=list)
    # per node: (part, rows of its data, in time order) or None
    node_data: list[tuple[int, Array] | None] = field(default_factory=list)
    node_name: list[str] = field(default_factory=list)
    hosts: list[HostPart] = field(default_factory=list)
    host_names: list[str] = field(default_factory=list)

    def failed_name(self, k: int) -> str:
        """The condition behind a failed experiment (node, or host n_nodes + h)."""
        n = len(self.wire.parent)
        if 0 <= k < n:
            return self.node_name[k]
        if n <= k < n + len(self.hosts):
            return self.host_names[k - n]
        return str(k)


def _reason(residual: GradientResidual) -> str | None:
    """Why a condition can't be a node of the compiled tree (it's a host experiment)."""
    from mxlpy._computed_names import _assigned_parameters  # noqa: PLC0415
    from mxlpy.forward_sensitivities._core import _raw_initial_values  # noqa: PLC0415
    from mxlpy.types import InitialAssignment  # noqa: PLC0415

    s = residual.settings
    model = s.model
    if residual.kind != "scenario" or s.scenario is None:
        return "it isn't an analysis scenario"
    if not isinstance(model, (KineticModelBuilder, OdeModelBuilder)):
        return "the model has no dynamics"
    if getattr(model, "_events", None):
        return "the model has events"
    if s.v_names:
        return "initial values are fitted"
    if s.postprocess_fn is not None:
        return "a postprocess_fn can't be compiled"
    if _assigned_parameters(model) or any(
        isinstance(v, InitialAssignment) for v in _raw_initial_values(model).values()
    ):
        return "the model has initial assignments"
    if moves(s.scenario):
        return "a step duration is an expression (moving switch times)"
    return None


def _model_for(
    fit: TreeFit,
    residual: GradientResidual,
    source: dict[str, str],
    keys: dict[tuple[Any, ...], int],
) -> int:
    """The handle of the part's model structure and fitted names (registered once).

    `source`: model parameter -> the fitted name it takes its value from. The
    sensitivity directions follow θ's order, so `aug_direct` applies whenever
    the structure reads every fitted name.
    """
    m = residual.settings.model
    low = nt.lowered(m)
    entry = shared_plain(m, backend=fit.backend, par_names=low.par_names)
    key = (id(entry.compiled), tuple(sorted(source.items())))
    if (h := keys.get(key)) is not None:
        return h
    if missing := [k for k in source if k not in low.par_names]:
        msg = f"fitted parameters {missing} aren't Native's"
        raise NativeUnsupported(msg)
    by_theta = {v: k for k, v in source.items()}
    if len(by_theta) != len(source):
        msg = "two parameters take the value of one fitted name"
        raise NativeUnsupported(msg)
    names = [by_theta[t] for t in fit.theta if t in by_theta]
    model = nt._Model(  # noqa: SLF001
        m=m,
        structure=(),
        low=low,
        var_names=list(m.get_variable_names()),
        ids=Ids.of(m),
        rhs=entry.compiled,
    )
    n_theta = len(fit.theta)
    sens = nt.Sens(
        n_wrt=n_theta,
        dir_par=[low.par_names.index(k) for k in names],
        aug_direct=shared_augmented(m, names, 0, backend=fit.backend, plain=entry),
        aug_general=shared_augmented(
            m, names, n_theta, backend=fit.backend, plain=entry
        ),
        link=nt._link_matrix(m, model.var_names),  # noqa: SLF001
        root_s=np.zeros((0,)),
        root_p=np.zeros((0,)),
    )
    # (steady-state settings are per op here, `_lower_node`)
    lowering = nt.Lowering(
        model, fit.backend, tolerance=1e-6, rel_norm=False, gradient=True
    )
    lowering.wire = fit.wire
    keys[key] = len(fit.handles)
    fit.handles.append(_Handle(model, sens, [], [], lowering))
    fit.theta_idx.append(
        [low.par_names.index(by_theta[t]) if t in by_theta else -1 for t in fit.theta]
    )
    return keys[key]


def _step_grid(op: IntegrateTo, t: float) -> list[float]:
    """The times a step records from `t` (`t_eval`, `steps` or its end)."""
    end = float(op.t_end)
    if op.t_eval is not None:
        grid = [float(v) for v in op.t_eval]
    elif op.steps is not None:
        grid = [float(v) for v in np.linspace(t, end, op.steps)]
    else:
        grid = [end]
    if grid and (grid[0] < t or any(b < a for a, b in itertools.pairwise(grid))):
        msg = "time points before the step's start or out of order"
        raise NativeUnsupported(msg)
    return grid


def _recorded_grids(ops: list[Op]) -> dict[int, list[float]]:
    """Per IntegrateTo (op index) of a recorded node: the times it records.

    As the Python executor's run: the first step after a Restart also records
    its start, a time is recorded once, and an Emit keeps only its `keep`
    times of the run (Python filters the recorded frame, C records only them).
    """
    grids: dict[int, list[float]] = {}
    pending: list[int] = []
    t, first, last = 0.0, True, None
    for i, op in enumerate(ops):
        match op:
            case Restart():
                t, first, last, pending = 0.0, True, None, []
            case IntegrateTo():
                grid = ([t] if first else []) + _step_grid(op, t)
                grid = [
                    v for j, v in enumerate(grid) if v != (grid[j - 1] if j else last)
                ]
                grids[i] = grid
                pending.append(i)
                last = grid[-1] if grid else last
                t, first = float(op.t_end), False
            case ToSteadyState():
                first = False
            case Emit(keep=keep):
                if keep is not None:
                    kept = np.asarray(keep, dtype=float)
                    for j in pending:
                        grids[j] = [
                            v
                            for v in grids[j]
                            if np.isclose(kept, v, rtol=1e-12, atol=0).any()
                        ]
                pending = []
            case Discard():
                pending = []
    return grids


def _lower_node(
    fit: TreeFit,
    h: int,
    ops: list[Op],
    parent: int,
    *,
    tolerance: float,
    rel_norm: bool,
    recorded: bool,
) -> tuple[int, int]:
    """Append a node of handle `h` with `ops`: its index and the rows it emits.

    The row count follows op_tree.c: a run's rows (grid points, a steady
    state's row) are handed on by EMIT and dropped by RESTART and DISCARD;
    EMIT_STATE hands on one row itself.
    """
    handle = fit.handles[h]
    lowering = handle.lowering
    w = fit.wire
    k = len(w.parent)
    w.parent.append(parent)
    w.node_model.append(h)
    w.flags.append(0)
    w.op_start.append(len(w.op_code))
    params = set(handle.model.low.par_names) & set(handle.model.m.get_parameter_names())
    t, simulated = 0.0, False
    run, emitted = 0, 0
    grids = _recorded_grids(ops) if recorded else {}
    for i, op in enumerate(ops):
        match op:
            case SetValues():
                lowering._set(op, params)  # noqa: SLF001
            case Restart():
                w.op(nt.OT_RESTART)
                t, simulated, run = 0.0, False, 0
            case IntegrateTo(start=start, end=end) if (
                start is not None or end is not None
            ):
                msg = "a moving step boundary"
                raise NativeUnsupported(msg)
            case IntegrateTo():
                grid = grids.get(i, [float(op.t_end)])
                w.op(nt.OT_INTEGRATE, [len(grid)], [float(op.t_end), *grid])
                t, simulated, run = float(op.t_end), True, run + len(grid)
            case ToSteadyState(tolerance=tol):
                w.op(
                    nt.OT_STEADY,
                    [nt.OT_SS_WINDOWS, int(rel_norm), nt.OT_SS_SENS_IFT, 1, 0],
                    [tolerance if tol is None else float(tol), 0.0],
                )
                simulated, run = True, run + 1
            case Push():
                w.op(nt.OT_PUSH)
            case Pop():
                w.op(nt.OT_POP)
            case Emit(keep=keep):
                if not simulated:
                    msg = "an Emit without a simulation"
                    raise NativeUnsupported(msg)
                w.op(nt.OT_EMIT, [], [float(keep[-1]) if keep is not None else t])
                emitted, run = emitted + run, 0
            case Discard():
                w.op(nt.OT_DISCARD)
                run = 0
            case EmitState() if recorded:
                w.op(nt.OT_EMIT_STATE)
                emitted += 1
            case EmitState():
                pass
    w.op_count.append(len(w.op_code) - w.op_start[-1])
    return k, emitted


def _add_part(
    fit: TreeFit,
    i: int,
    residual: GradientResidual,
    source: dict[str, str],
    *,
    factor: float,
    keys: dict[tuple[Any, ...], int],
    prefixes: dict[tuple[Any, ...], int],
    label: str,
) -> None:
    """Lower part `i`'s chain onto the tree; raises `NativeUnsupported` (host).

    Prefix nodes are shared by content: the same structure and fitted names,
    the same root values and the same ops below the same parent.
    """
    from mxlpy.fit._native import _observations  # noqa: PLC0415

    s = residual.settings
    model = s.model
    raw, values_y, scale = _observations(residual)
    runner = s.runner
    tolerance = float(getattr(runner, "tolerance", 1e-6))
    rel_norm = bool(getattr(runner, "rel_norm", False))
    scenario = bind_durations({"": cast("Scenario", s.scenario)}, model)[""]
    chain = scenario.chain()
    steady = residual._steady  # noqa: SLF001
    try:
        target = _retimed(scenario, None if steady else residual._times())  # noqa: SLF001
    except ValueError as e:
        raise NativeUnsupported(str(e)) from e
    ops = _ops(target)
    n_obs = len(raw)
    h = _model_for(fit, residual, source, keys)
    # this part's values (the handle's model is the first part's of its structure)
    root = (
        tuple(float(v) for v in initial_values(model)),
        tuple(float(v) for v in parameters(model, fit.handles[h].model.low.par_names)),
    )
    parent = -1
    saved = _snapshot(fit, prefixes)
    try:
        for c in chain[:-1]:
            c_ops = _ops(c)
            key = (h, root if parent < 0 else parent, repr(c_ops))
            if (k := prefixes.get(key)) is None:
                k, _ = _lower_node(
                    fit, h, c_ops, parent, tolerance=tolerance, rel_norm=rel_norm,
                    recorded=False,
                )  # fmt: skip
                prefixes[key] = k
                fit.obs_n.append(0)
                fit.node_data.append(None)
                fit.node_name.append(c.name)
                if parent < 0:
                    _root(fit, root)
            parent = k
        _check_rows(
            *_lower_node(
                fit, h, ops, parent, tolerance=tolerance, rel_norm=rel_norm,
                recorded=True,
            ),
            n_obs,
        )  # fmt: skip
    except (NativeUnsupported, KeyError):
        # drop what this part appended: it's a host experiment
        _restore(fit, prefixes, saved)
        raise
    # targets of this part, (model - data) / (scale / sqrt(factor))
    for name, sc in zip(residual.names, scale, strict=True):
        fit.targets.append((i, name))
        fit.target_handle.append(h)
        fit.target_scale.append(float(sc) / float(np.sqrt(factor)))
    fit.obs_n.append(n_obs)
    order = np.argsort(np.asarray(raw.index, dtype=float), kind="stable")
    fit.node_data.append((i, values_y if steady else values_y[order]))
    fit.node_name.append(label)
    if parent < 0:
        _root(fit, root)


def _check_rows(k: int, emitted: int, n_obs: int) -> None:
    """Node `k` emits one row per data row."""
    del k
    if emitted != n_obs:
        msg = f"the data's {n_obs} rows don't map onto the run's {emitted} rows"
        raise NativeUnsupported(msg)


def _root(fit: TreeFit, root: tuple[tuple[float, ...], tuple[float, ...]]) -> None:
    """A root's start: its model's initial values and parameters."""
    fit.root_x += root[0]
    fit.root_p += root[1]


def _snapshot(fit: TreeFit, prefixes: dict[tuple[Any, ...], int]) -> dict[str, Any]:
    """The lengths of everything a part appends, and the prefix table."""
    out: dict[str, Any] = {
        f"wire.{k}": len(v) for k, v in vars(fit.wire).items() if isinstance(v, list)
    }
    out |= {k: len(v) for k, v in vars(fit).items() if isinstance(v, list)}
    out["prefixes"] = dict(prefixes)
    return out


def _restore(
    fit: TreeFit, prefixes: dict[tuple[Any, ...], int], saved: dict[str, Any]
) -> None:
    """Back to a `_snapshot` (new handles stay, unused)."""
    for k, n in saved.items():
        if k == "prefixes" or k in ("handles", "theta_idx"):
            continue
        obj, name = (fit.wire, k[5:]) if k.startswith("wire.") else (fit, k)
        del getattr(obj, name)[n:]
    prefixes.clear()
    prefixes.update(saved["prefixes"])


def build(
    parts: list[tuple[GradientResidual, dict[str, str], float]],
    theta: list[str],
    backend: str,
    *,
    labels: list[str] | None = None,
) -> TreeFit:
    """The tree of the parts' conditions; the others as host experiments.

    `parts`: each residual with its source (model parameter -> the fitted
    name in `theta` it reads) and its squares factor (its rows are scaled by
    its root). `labels`: the conditions' names, for the log and messages
    (default: their scenarios').
    Raises `NativeUnsupported` if no condition can be a node.
    """
    fit = TreeFit(backend=backend, theta=theta)
    keys: dict[tuple[Any, ...], int] = {}
    prefixes: dict[tuple[Any, ...], int] = {}
    for i, (residual, source, factor) in enumerate(parts):
        why = _reason(residual)
        if why is None:
            try:
                _add_part(
                    fit, i, residual, source, factor=factor, keys=keys,
                    prefixes=prefixes, label=_label(residual, i, labels),
                )  # fmt: skip
                continue
            except NativeUnsupported as e:
                why = str(e)
            except KeyError as e:
                why = f"unknown name {e}"
        # with non-constant noise, two blocks per data point
        rows = int(np.asarray(residual.mask).sum()) * residual.n_blocks
        fit.hosts.append(HostPart(i, rows, why))
        fit.host_names.append(_label(residual, i, labels))
    if not fit.wire.parent:
        reasons = sorted({p.reason for p in fit.hosts})
        msg = f"no condition runs in the compiled tree ({'; '.join(reasons)})"
        raise NativeUnsupported(msg)
    for p, name in zip(fit.hosts, fit.host_names, strict=True):
        _LOGGER.info("Fit condition %s is evaluated in Python: %s", name, p.reason)
    _derived(fit)
    return fit


def _label(residual: GradientResidual, i: int, labels: list[str] | None) -> str:
    """Condition `i`'s name: its label, else its scenario's."""
    if labels is not None:
        return labels[i]
    scenario = residual.settings.scenario
    return scenario.name if scenario is not None else f"condition {i}"


def _derived(fit: TreeFit) -> None:
    """Each handle's derived targets, compiled with gradients to all its parameters."""
    for h, handle in enumerate(fit.handles):
        m = handle.model
        handle.derived = sorted(
            {
                name
                for (_, name), th in zip(fit.targets, fit.target_handle, strict=True)
                if th == h and name not in m.var_names
            }
        )
        if handle.derived:
            entry = shared_plain(m.m, backend=fit.backend, par_names=m.low.par_names)
            handle.derived_fns = shared_derived(
                m.m, m.low.par_names, handle.derived, backend=fit.backend, plain=entry
            )


###############################################################################
# The call
###############################################################################


def init_args(fit: TreeFit, handles: list[int], theta0: list[float], log: list[int],
              *, solver: int, rtol: float, atol: float) -> list[Arg]:  # fmt: skip
    """`mxn_fit_init_tree`'s arguments, in its order."""
    w = fit.wire
    n_t = len(fit.targets)
    # each target lives in its part's handle (-1 elsewhere: no data there)
    kinds = [
        _TARGET_STATE if name in fit.handles[h].model.var_names else _TARGET_DERIVED
        for (_, name), h in zip(fit.targets, fit.target_handle, strict=True)
    ]
    index = [-1] * (len(fit.handles) * n_t)
    for t, ((_, name), h) in enumerate(
        zip(fit.targets, fit.target_handle, strict=True)
    ):
        handle = fit.handles[h]
        names = handle.model.var_names if kinds[t] == _TARGET_STATE else handle.derived
        index[h * n_t + t] = names.index(name)
    obs_off = list(np.cumsum([0, *fit.obs_n[:-1]]).astype(int))
    n_points = int(sum(fit.obs_n))
    data = np.full(n_t * n_points, np.nan)
    for k, nd in enumerate(fit.node_data):
        if nd is None:
            continue
        part, values = nd
        cols = [t for t in range(n_t) if fit.targets[t][0] == part]
        for j, t in enumerate(cols):
            for r in range(fit.obs_n[k]):
                data[n_t * obs_off[k] + t * fit.obs_n[k] + r] = values[r, j]
    theta_idx = [i for row in fit.theta_idx for i in row]
    return [
        ("i", len(handles)), ("ints", handles),
        ("i", len(w.parent)), ("ints", w.parent), ("ints", w.node_model),
        ("ints", w.op_start), ("ints", w.op_count),
        ("i", len(w.op_code)), ("ints", w.op_code), ("null", None), ("null", None),
        ("ints", w.op_iarg), ("ints", w.op_darg),
        ("i", len(w.iargs)), ("ints", w.iargs),
        ("i", len(w.dargs)), ("doubles", np.asarray(w.dargs, dtype=float)),
        ("doubles", np.asarray(fit.root_x, dtype=float)),
        ("doubles", np.asarray(fit.root_p, dtype=float)),
        ("i", len(fit.theta)), ("doubles", np.asarray(theta0, dtype=float)),
        ("ints", theta_idx), ("ints", log),
        ("i", n_t), ("ints", kinds), ("ints", index),
        ("doubles", np.asarray(fit.target_scale, dtype=float)),
        ("ints", obs_off), ("ints", list(fit.obs_n)),
        ("i", n_points), ("doubles", data),
        ("i", solver), ("d", rtol), ("d", atol),
    ]  # fmt: skip


def register(fit: TreeFit, call: Callable[[str, list[Any]], Any]) -> list[int]:
    """`mxn_model_add` every handle (holding Native's lock); their handles."""
    out: list[int] = []
    try:
        for handle in fit.handles:
            derived = handle.derived_fns if handle.derived else None
            h = nt._register(  # noqa: SLF001
                call, handle.model, handle.sens, derived=derived,
                n_derived=len(handle.derived),
            )  # fmt: skip
            out.append(h)
    except Exception:
        for h in out:
            call("mxn_model_remove", [("i", h)])
        raise
    return out


class HostEvaluator:
    """The host experiments' function: residuals and Jacobians of the host parts.

    Never raises (an exception in a C callback can't propagate): a failure,
    an exception included, is a failed experiment (nonzero), the exception
    kept in `errors` for the log.
    """

    def __init__(
        self,
        fit: TreeFit,
        evaluate: Callable[[int, dict[str, float], bool], tuple[Array, Array | None]],
    ) -> None:
        """`evaluate(part, updates, want_jac)` gives the part's (scaled) rows."""
        self.fit = fit
        self.evaluate = evaluate
        self.errors: list[BaseException] = []

    def __call__(
        self, exp: int, theta: Array, *, want_jac: bool
    ) -> tuple[int, Array | None, Array | None]:
        """(status, residuals, Jacobian (rows x n_theta)) of host experiment `exp`."""
        try:
            part = self.fit.hosts[exp]
            updates = dict(zip(self.fit.theta, map(float, theta), strict=True))
            res, jac = self.evaluate(part.index, updates, want_jac)
            res = np.asarray(res, dtype=float)
            if res.shape != (part.rows,) or not np.isfinite(res).all():
                return 1, None, None
            if want_jac:
                jac = np.asarray(jac, dtype=float)
                if jac.shape != (part.rows, len(self.fit.theta)):
                    return 1, None, None
        except Exception as e:  # noqa: BLE001
            self.errors.append(e)
            return 1, None, None
        return 0, res, jac


_HOST_FN = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.POINTER(ct.c_double),
    ct.c_int,
    ct.POINTER(ct.c_double),
    ct.POINTER(ct.c_double),
)


def llvm_host(host: HostEvaluator) -> Any:
    """A ctypes callback of `host` (keep it alive while the fit runs)."""

    def fn(  # noqa: PLR0917 (the C signature)
        exp: int, n_theta: int, theta: Any, want_jac: int, res: Any, jac: Any
    ) -> int:
        th = np.ctypeslib.as_array(theta, shape=(n_theta,)).copy()
        status, r, j = host(exp, th, want_jac=bool(want_jac))
        if status:
            return status
        assert r is not None  # noqa: S101
        np.ctypeslib.as_array(res, shape=(len(r),))[:] = r
        if want_jac:
            assert j is not None  # noqa: S101
            # column-major: rows x n_theta
            np.ctypeslib.as_array(jac, shape=(len(r) * n_theta,))[:] = j.ravel(
                order="F"
            )
        return 0

    return _HOST_FN(fn)


@dataclass
class WasmSlot:
    """A runtime's one table entry for host experiments, pointed at a fit's host.

    The entry is added once per runtime (the table never shrinks); each fit
    points it at its own `HostEvaluator` and releases it afterwards, so a
    finished fit's models and data aren't kept alive.
    """

    index: int
    store: Any
    host: HostEvaluator | None = None

    def release(self) -> None:
        """Drop the fit's host (a call now fails the experiment)."""
        self.host = None


_SLOTS: weakref.WeakKeyDictionary[Any, WasmSlot] = weakref.WeakKeyDictionary()


def wasm_host(host: HostEvaluator, rt: Any) -> WasmSlot:
    """The runtime's host-experiment table entry, pointed at `host`."""
    # a trap rebuilds the runtime's instance, with a new store and table
    if (slot := _SLOTS.get(rt)) is None or slot.store is not rt.store:
        slot = _new_slot(rt)
        _SLOTS[rt] = slot
    slot.host = host
    return slot


def _new_slot(rt: Any) -> WasmSlot:
    """Add the runtime's host-experiment function to its table."""
    import wasmtime as wt  # noqa: PLC0415

    def read(ptr: int, n: int) -> Array:
        base = ct.addressof(rt.memory.data_ptr(rt.store).contents)
        return np.ctypeslib.as_array(
            (ct.c_double * max(n, 1)).from_address(base + ptr)
        )[:n].copy()

    def write(ptr: int, values: Array) -> None:
        base = ct.addressof(rt.memory.data_ptr(rt.store).contents)
        out = (ct.c_double * max(len(values), 1)).from_address(base + ptr)
        np.ctypeslib.as_array(out)[: len(values)] = values

    def fn(  # noqa: PLR0917 (the C signature)
        exp: int, n_theta: int, theta: int, want_jac: int, res: int, jac: int
    ) -> int:
        host = slot.host
        if host is None:
            return 1
        try:
            status, r, j = host(exp, read(theta, n_theta), want_jac=bool(want_jac))
            if status:
                return status
            assert r is not None  # noqa: S101
            write(res, r)
            if want_jac:
                assert j is not None  # noqa: S101
                write(jac, j.ravel(order="F"))
        except Exception as e:  # noqa: BLE001
            host.errors.append(e)
            return 1
        return 0

    i32 = wt.ValType.i32()
    func = wt.Func(rt.store, wt.FuncType([i32] * 6, [i32]), fn)
    slot = WasmSlot(int(rt.table.grow(rt.store, 1, func)), rt.store)
    return slot
