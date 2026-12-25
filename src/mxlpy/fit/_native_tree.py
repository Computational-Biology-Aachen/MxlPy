# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Scenario fit conditions in the compiled loop: op-tree experiments (#296).

Fits of analysis scenarios (`fit.Condition(scenario=...)`, one residual or a
joint fit of several) run in mxl-solvers' Levenberg-Marquardt loop over the
op-tree executor (`mxn_fit_init_tree`): every condition's `from` chain is a
path of the fit's tree, each shared prefix one node run once per evaluation,
each condition's own run a recorded node whose rows are its data points.
The chains are lowered by `analysis._native_tree.Lowering`, as analysis
trees are: a stage's `Edit` in a prefix is a SWITCH to its structure's
model. A model handle per structure (deduplicated by compiled content and
the fitted names it reads, its sensitivity directions) is compiled before
the first iteration, so compile failures surface at the start. Targets are
looked up in the model of the op that recorded a row.

A condition the executor can't run becomes a host experiment of the same C
session (`mxn_fit_tree_host`): its residuals and their Jacobian come from
the Python executor (`GradientResidual.residuals` / `jacobian`, forward
sensitivities with the same Native settings), through a ctypes callback
(llvm) or a host function in the wasm table. A failed host experiment is a
rejected step like a failed node; priors, bounds, the cancel hook and the
rejection cap stay in C. Each fit logs (INFO) which conditions run on the
host and why.

Host experiments (`_reason`, `_add_part`): a condition that isn't an
analysis scenario, a model without dynamics, events Native can't
differentiate, expression step
durations (moving switch times, Phase 3b), initial assignments (their chain
factors run in Python), fitted initial values, a `postprocess_fn`, noise or data the compiled residual can't express, data times that
don't map one to one onto the recorded run, data of a target the run's
model lacks or a SWITCH C refuses. An edit may drop a fitted parameter and
a later one add it back: C writes θ into the structure's default, as into
the roots, wherever θ feeds the name (`TreeFit.theta_idx`).

A moving condition is a native host (`HostPart.native`): its step ends and
grid change with θ, so at every evaluation the host binds its durations
(and every fitted name) at θ, re-partitions the data times into steps and
runs it on the C executor's forward sensitivities (`run_forward`, exact
dτ/dθ rows) from inside the callback. Its Jacobian is never by finite
differences, and a trial θ whose run ends before an observation, or whose
duration is negative or non-finite, fails the evaluation (a rejected step;
at the start, the fit fails naming the condition). It takes initial
assignments, fitted initial values and a `postprocess_fn` too (the function
alone is differenced, along the exact sensitivities of what it takes). A
node of it that `run_forward` refuses runs on the Python carrier, with a
warning (or by finite differences, if its model has events). Conditions
without exact sensitivities (`_inexact`) stay Python hosts.

References
----------
- Levenberg-Marquardt: Levenberg (1944). A method for the solution of certain non-linear
  problems in least squares. Q. Appl. Math. 2(2). https://doi.org/10.1090/qam/10666
- Levenberg-Marquardt: Marquardt (1963). An algorithm for least-squares estimation of
  nonlinear parameters. J. Soc. Ind. Appl. Math. 11(2). https://doi.org/10.1137/0111030
- MINPACK `lmder`: Moré (1978). The Levenberg-Marquardt algorithm: implementation and
  theory. Lect. Notes Math. 630. https://doi.org/10.1007/BFb0067700
"""

from __future__ import annotations

import ctypes as ct
import itertools
import logging
import threading
import weakref
from dataclasses import dataclass, field, replace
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
    Executor,
    IntegrateTo,
    Restart,
    SetValues,
    ToSteadyState,
)
from mxlpy.analysis._switch_times import bind_durations, moves
from mxlpy.integrators._events import event_parameters
from mxlpy.integrators._native.compiled import (
    NativeUnsupported,
    initial_values,
    parameters,
    shared_derived,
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
    """A condition the host evaluates: residual rows of part `index` and why.

    `native`: a moving condition, re-lowered at every θ and run on the C
    executor's forward sensitivities (`_conditions.sensitivities` ->
    `run_forward`), its Jacobian never by finite differences.
    """

    index: int
    rows: int
    reason: str
    native: bool = False


@dataclass
class _Handle:
    """One model structure of the fit, registered once (`mxn_model_add`).

    `source`: its parameters that take a fitted name's value.
    """

    model: nt._Model
    sens: nt.Sens
    source: dict[str, str]
    derived: list[str] = field(default_factory=list)
    derived_fns: list[Any] = field(default_factory=list)


@dataclass
class TreeFit:
    """`mxn_fit_init_tree`'s problem: the tree, its observations, the host parts."""

    backend: str
    theta: list[str]
    handles: list[_Handle] = field(default_factory=list)
    # the handles' models, the one lowering of every part's chain
    models: list[nt._Model] = field(default_factory=list)
    lowering: nt.Lowering = field(init=False)
    root_x: list[float] = field(default_factory=list)
    root_p: list[float] = field(default_factory=list)
    theta_idx: list[list[int]] = field(default_factory=list)
    # targets: (part, name), the handles of their node's rows, their scale
    targets: list[tuple[int, str]] = field(default_factory=list)
    target_handles: list[set[int]] = field(default_factory=list)
    target_scale: list[float] = field(default_factory=list)
    obs_n: list[int] = field(default_factory=list)
    # per node: (part, rows of its data, in time order) or None
    node_data: list[tuple[int, Array] | None] = field(default_factory=list)
    node_name: list[str] = field(default_factory=list)
    hosts: list[HostPart] = field(default_factory=list)
    host_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """The lowering (steady-state settings, resolving per part: `_add_part`)."""
        self.lowering = nt.Lowering(
            self.models,
            self.backend,
            resolve=lambda current, _: current,
            tolerance=1e-6,
            rel_norm=False,
            gradient=True,
            mode="fit",
        )

    @property
    def wire(self) -> nt.Wire:
        """The tree, as lowered so far."""
        return self.lowering.wire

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
    if moves(s.scenario):
        return MOVING
    if s.v_names:
        return "initial values are fitted"
    if s.postprocess_fn is not None:
        return "a postprocess_fn can't be compiled"
    if _assigned_parameters(model) or any(
        isinstance(v, InitialAssignment) for v in _raw_initial_values(model).values()
    ):
        return "the model has initial assignments"
    return None


def _inexact(residual: GradientResidual) -> str | None:
    """Why a moving condition has no exact Jacobian (it's a Python host then).

    The runner gives no sensitivities (e.g. asked for finite differences), or
    the compared values have none: term contributions and derived parameters
    the data names, or term contributions a `postprocess_fn` takes
    (`fit.residuals.predicted`).
    """
    if (why := residual._sensitivity_problem()) is not None:  # noqa: SLF001
        return why
    model = cast("Any", residual.settings.model)
    terms = set(model.get_term_names())
    if residual.settings.postprocess_fn is not None and terms:
        return (
            "its postprocess_fn takes term contributions, which have no sensitivities"
        )
    without = terms | set(model.get_derived_parameter_names())
    if named := sorted(without & set(residual.names)):
        return f"its data has {named}, which have no sensitivities"
    return None


MOVING = "a step duration is an expression (moving switch times)"
"""`_reason` of a moving condition: a native host experiment (`HostPart.native`)."""


def _model_for(
    fit: TreeFit,
    mo: nt._Model,
    source: dict[str, str],
    keys: dict[tuple[Any, ...], int],
    also: frozenset[str] = frozenset(),
) -> int:
    """The handle of a structure's model and the fitted names it reads (registered once).

    `source`: model parameter -> the fitted name it takes its value from;
    the structure reads those it has (an edit may drop one). The sensitivity
    directions follow θ's order, so `aug_direct` applies whenever the
    structure reads every fitted name; the parameters its events assign and
    `also`, those the chain sets by expression, come after them.
    """
    low = mo.low
    reads = {k: v for k, v in source.items() if k in low.par_names}
    extra = [k for k in low.par_names if k in also and k not in reads]
    key = (id(mo.rhs), id(mo.events), tuple(sorted(reads.items())), tuple(extra))
    if (h := keys.get(key)) is not None:
        return h
    by_theta = {v: k for k, v in reads.items()}
    if len(by_theta) != len(reads):
        msg = "two parameters take the value of one fitted name"
        raise NativeUnsupported(msg)
    names = [by_theta[t] for t in fit.theta if t in by_theta]
    names += [k for k in event_parameters(mo.m) if k not in names]
    names += [k for k in extra if k not in names]
    model = replace(mo, fns=[])
    keys[key] = len(fit.handles)
    fit.handles.append(
        _Handle(model, nt.model_sens(model, names, len(fit.theta), fit.backend), reads)
    )
    fit.models.append(model)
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
        grid = [float(v) for v in np.linspace(t, end, op.steps + 1)]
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


def _add_part(
    fit: TreeFit,
    i: int,
    residual: GradientResidual,
    source: dict[str, str],
    *,
    factor: float,
    keys: dict[tuple[Any, ...], int],
    prefixes: dict[tuple[Any, ...], tuple[int, int]],
    label: str,
) -> None:
    """Lower part `i`'s chain onto the tree; raises `NativeUnsupported` (host).

    Prefix nodes are shared by content: the same structure and fitted names,
    the same root values and the same ops below the same parent. An `Edit` in
    the chain (a stage's) is a SWITCH to its structure's handle; the node
    after it starts there.
    """
    from mxlpy.fit._native import _observations  # noqa: PLC0415

    s = residual.settings
    model = s.model
    raw, values_y, scale = _observations(residual)
    runner = s.runner
    lowering = fit.lowering
    lowering.tolerance = float(getattr(runner, "tolerance", 1e-6))
    lowering.rel_norm = bool(getattr(runner, "rel_norm", False))
    scenario = bind_durations({"": cast("Scenario", s.scenario)}, model)[""]
    chain = scenario.chain()
    steady = residual._steady  # noqa: SLF001
    try:
        target = _retimed(scenario, None if steady else residual._times())  # noqa: SLF001
    except ValueError as e:
        raise NativeUnsupported(str(e)) from e
    ops = _ops(target)
    n_obs = len(raw)
    if missing := [k for k in source if k not in nt.lowered(model).par_names]:
        msg = f"fitted parameters {missing} aren't Native's"
        raise NativeUnsupported(msg)
    # every structure of the chain: its handle, and this part's values of it
    executor = Executor(model, cast("Any", None), in_place=True)
    own: dict[int, nt._Model] = {}
    ids = Ids.of(model)
    by_expression = frozenset(
        ids.name(k)
        for op in itertools.chain(ops, *map(_ops, chain[:-1]))
        if isinstance(op, SetValues)
        for k, v in op.parameters.items()
        if not isinstance(v, (int, float))
    )
    handle_of: dict[tuple[str, ...], int] = {}

    def resolve(current: int, structure: tuple[str, ...]) -> int:
        del current
        if (h := handle_of.get(structure)) is None:
            mo = nt._compiled_model(  # noqa: SLF001
                executor, structure, fit.backend, with_events=True
            )
            h = handle_of[structure] = _model_for(fit, mo, source, keys, by_expression)
            own[h] = mo
        return h

    def switch_rows(
        a: nt._Model, b: nt._Model, added_x: list[str], added_p: list[str]
    ) -> list[Any]:
        del a, b
        # a fitted name is back at θ: the unit row of what feeds it (C writes
        # θ into its default, as into the roots); other defaults are constants
        unit = np.eye(len(fit.theta))
        zero = np.zeros(len(fit.theta))
        return [zero] * len(added_x) + [
            unit[fit.theta.index(source[k])] if k in source else zero for k in added_p
        ]

    lowering.resolve = resolve
    lowering.switch_rows = switch_rows
    lowering.defaults_of = lambda h: own[h]
    h = resolve(-1, ())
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
            if (found := prefixes.get(key)) is None:
                info = _node(fit, c, c_ops, parent, h, recorded=False)
                prefixes[key] = found = (info.k, info.end)
                fit.obs_n.append(0)
                fit.node_data.append(None)
                fit.node_name.append(c.name)
                if parent < 0:
                    _root(fit, root)
            parent, h = found
        info = _node(fit, target, ops, parent, h, recorded=True)
        _check_rows(info.k, info.rows, n_obs)
        _check_targets(fit, info.models, residual.names, values_y)
    except (NativeUnsupported, KeyError):
        # drop what this part appended: it's a host experiment
        _restore(fit, prefixes, saved)
        raise
    # targets of this part, (model - data) / (scale / sqrt(factor))
    for name, sc in zip(residual.names, scale, strict=True):
        fit.targets.append((i, name))
        fit.target_handles.append(set(info.models))
        fit.target_scale.append(float(sc) / float(np.sqrt(factor)))
    fit.obs_n.append(n_obs)
    order = np.argsort(np.asarray(raw.index, dtype=float), kind="stable")
    fit.node_data.append((i, values_y if steady else values_y[order]))
    fit.node_name.append(label)
    if parent < 0:
        _root(fit, root)


def _node(
    fit: TreeFit,
    scenario: Scenario,
    ops: list[Op],
    parent: int,
    h: int,
    *,
    recorded: bool,
) -> nt._NodeInfo:
    """Lower a node starting in handle `h`; C refuses a SWITCH it can't run (a host part)."""
    from mxlpy.analysis._ops import TreeNode  # noqa: PLC0415

    info = fit.lowering.node(
        TreeNode(scenario, ops),
        ops,
        parent,
        h,
        record=recorded,
        grids=_recorded_grids(ops) if recorded else None,
    )
    if info.bad_switch is not None:
        raise NativeUnsupported(info.bad_switch)
    return info


def _check_targets(
    fit: TreeFit, handles: set[int], names: list[str], values: Array
) -> None:
    """Data only of targets the run's models have (else Python decides).

    C skips a target in the rows of a model without it, and refuses data
    of one no row's model has (mxl-solvers fit_tree.c).
    """
    columns = np.asarray(values, dtype=float).reshape(-1, len(names)).T
    for name, col in zip(names, columns, strict=True):
        if not _has(fit, handles, name) and np.isfinite(col).any():
            msg = f"the run's model has no {name!r}"
            raise NativeUnsupported(msg)


def _has(fit: TreeFit, handles: set[int], name: str) -> bool:
    """Whether one of `handles` has the target `name` (a variable, or derived)."""
    return any(
        name in fit.handles[h].model.var_names or _derivable(fit.handles[h].model, name)
        for h in handles
    )


def _derivable(mo: nt._Model, name: str) -> bool:
    """A non-variable `name` a model computes: neither a variable nor a parameter."""
    m = mo.m
    return (
        name in m.ids
        and name not in mo.var_names
        and name not in m.get_parameter_names()
    )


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


def _snapshot(fit: TreeFit, prefixes: dict[tuple[Any, ...], Any]) -> dict[str, Any]:
    """The lengths of everything a part appends, and the prefix table."""
    out: dict[str, Any] = {
        f"wire.{k}": len(v) for k, v in vars(fit.wire).items() if isinstance(v, list)
    }
    out |= {k: len(v) for k, v in vars(fit).items() if isinstance(v, list)}
    out["nodes"] = len(fit.lowering.nodes)
    out["prefixes"] = dict(prefixes)
    return out


def _restore(
    fit: TreeFit, prefixes: dict[tuple[Any, ...], Any], saved: dict[str, Any]
) -> None:
    """Back to a `_snapshot` (new handles stay, unused)."""
    for k, n in saved.items():
        if k in ("prefixes", "handles", "theta_idx", "models"):
            continue
        if k == "nodes":
            del fit.lowering.nodes[n:]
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
    prefixes: dict[tuple[Any, ...], tuple[int, int]] = {}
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
        native = False
        if why == MOVING:
            inexact = _inexact(residual)
            native = inexact is None
            why = why if native else f"{why}; {inexact}"
        fit.hosts.append(HostPart(i, rows, why, native=native))
        fit.host_names.append(_label(residual, i, labels))
    if not fit.wire.parent:
        if not fit.hosts or not all(p.native for p in fit.hosts):
            reasons = sorted({p.reason for p in fit.hosts})
            msg = f"no condition runs in the compiled tree ({'; '.join(reasons)})"
            raise NativeUnsupported(msg)
        # moving conditions alone: a tree without nodes (C needs one model)
        residual, source, _ = parts[fit.hosts[0].index]
        executor = Executor(residual.settings.model, cast("Any", None), in_place=True)
        mo = nt._compiled_model(executor, (), fit.backend, with_events=True)  # noqa: SLF001
        _model_for(fit, mo, source, keys)
    for p, name in zip(fit.hosts, fit.host_names, strict=True):
        where = "re-lowered at every θ (native host)" if p.native else "in Python"
        _LOGGER.info("Fit condition %s is evaluated %s: %s", name, where, p.reason)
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
                for (_, name), hs in zip(fit.targets, fit.target_handles, strict=True)
                if h in hs and name not in m.var_names and _derivable(m, name)
            }
        )
        if handle.derived:
            handle.derived_fns = shared_derived(
                m.m, m.low.par_names, handle.derived, backend=fit.backend, plain=m.entry
            )


###############################################################################
# The call
###############################################################################


def init_args(fit: TreeFit, handles: list[int], theta0: list[float], log: list[int],
              *, solver: int, rtol: float, atol: float) -> list[Arg]:  # fmt: skip
    """`mxn_fit_init_tree`'s arguments, in its order."""
    w = fit.wire
    n_t = len(fit.targets)
    # a target is a state where its rows' models have it as one
    kinds = [
        _TARGET_STATE
        if any(name in fit.handles[h].model.var_names for h in hs)
        else _TARGET_DERIVED
        for (_, name), hs in zip(fit.targets, fit.target_handles, strict=True)
    ]
    # its index in every handle that has it, -1 elsewhere (skipped in those rows)
    index = [-1] * (len(fit.handles) * n_t)
    for t, (_, name) in enumerate(fit.targets):
        for h, handle in enumerate(fit.handles):
            names = (
                handle.model.var_names if kinds[t] == _TARGET_STATE else handle.derived
            )
            if name in names:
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


# The host of the compiled fit running in this thread (`interrupted`)
_ACTIVE = threading.local()


def interrupted() -> bool:
    """Whether the running fit's host caught a KeyboardInterrupt / SystemExit."""
    host = getattr(_ACTIVE, "host", None)
    return host is not None and host.interrupt is not None


class HostEvaluator:
    """The host experiments' function: residuals and Jacobians of the host parts.

    Never raises (an exception in a C callback can't propagate): a failure,
    an exception included, is a failed experiment (nonzero), the exception
    kept in `errors` for the log. A BaseException that isn't an `Exception`
    (KeyboardInterrupt, SystemExit) is also kept in `interrupt`: the fit's
    cancel hook (`interrupted`) then stops C, and the fit re-raises it.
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
        self.interrupt: BaseException | None = None

    def record(self, e: BaseException) -> None:
        """Keep a callback's exception (the first interrupt in `interrupt`)."""
        self.errors.append(e)
        if not isinstance(e, Exception) and self.interrupt is None:
            self.interrupt = e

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
        except BaseException as e:  # noqa: BLE001
            self.record(e)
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
        try:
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
        except BaseException as e:  # noqa: BLE001
            host.record(e)
            return 1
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
        except BaseException as e:  # noqa: BLE001
            host.record(e)
            return 1
        return 0

    i32 = wt.ValType.i32()
    func = wt.Func(rt.store, wt.FuncType([i32] * 6, [i32]), fn)
    slot = WasmSlot(int(rt.table.grow(rt.store, 1, func)), rt.store)
    return slot
