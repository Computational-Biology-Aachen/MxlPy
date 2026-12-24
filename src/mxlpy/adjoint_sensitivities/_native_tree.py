# Copyright 2026 Marvin van Aalst, Anna Matuszyńska

"""Op-tree adjoints in mxl-solvers' C executor (#301, #288 Phase 2).

`scenario_pullback` hands op trees of a `Native` integrator here: one taped
call (`mxn_run_tree_taped`) runs every root with its `from` continuations,
each op a fresh IVP recorded on the discrete-adjoint tape, and
`mxn_tree_backward` pulls cotangents back through the whole tree, each shared
prefix once. The ops below a root's leading `Edit` / `SetValues` lower as in
`analysis._native_tree` (mode `adjoint`: the grid of `AdjointRecorder`, so
`simulated` has the per-op Python path's rows); the leading ops run in
Python, and so does their VJP (`_tree._op_vjp` on their records).

θ of the C call: per root, one direction per compiled parameter name of the
call's structures (root P seeds of the root's own parameters, SWITCH default
rows of the names an `Edit` adds), so the backward pass returns each root's
in-force parameter cotangents by name, as `_tree._tree_pullback` carries them.

The per-op Python path (`_tree`) stays the reference and the fallback, for
trees this module raises `NativeUnsupported` on: no `Native` integrator,
`return_rhs`, models Native can't lower, moving step boundaries
whose τ rows aren't constants before the call (`_tau_row`), `initialise`
below a root, a SET of a parameter an initial assignment of a parameter reads, an
edit below the root of a model with such assignments, and any node failing in
the taped forward (including a single op's tape over `max_tape_bytes`). It has no
events: a model with events runs here or not at all (`_tree._native_pullback`).

Each `NativeTree` keeps its own C tape (an id of op_tree_host.c's tape table)
and model handles until it is dropped or `release`d, so the pullbacks of a
fit's conditions each pull back without re-running their forward. One lock
per library still serialises them: several tapes save forwards, they don't
run concurrently. `max_tape_bytes` is the budget of all live tapes of a
library together. A `vjp` after `release` (or after a wasm trap rebuilt the
runtime) re-runs the forward, counted in `NativeTree.reforwards`.
"""

from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from mxlpy._computed_names import _assigned_parameters
from mxlpy.integrators._events import model_events
from mxlpy.integrators._native.compiled import NativeUnsupported, cached, library
from mxlpy.integrators._native.interrupt import interruptible

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mxlpy.analysis._native_tree import Lowering, Rows, _Model, _NodeInfo
    from mxlpy.analysis._ops import Checkpoint, Executor, OpRecord, TreeNode
    from mxlpy.integrators import IntegratorType
    from mxlpy.types import DynamicModel

    from ._tree import OpVjp

__all__ = ["NativeTree", "adjoint_eligible", "native_tree"]

_LOGGER = logging.getLogger(__name__)

# op_tree.h
_OT_OK = 0
_OT_FLAG_TAPE = 1
_OT_UNSUPPORTED = -103


class TapedRunFailed(NativeUnsupported):
    """The tree ran, but a scenario's simulation (or its tape) failed."""


def adjoint_eligible(executor: Executor, roots: list[TreeNode]) -> str | None:
    """Why `roots` can't run their adjoint in the C executor, None if they can.

    One `Native` integrator (Radau, LSODA, CVODE BDF / Adams) for every
    scenario, no `return_rhs`, no steady state with delayed events, models Native lowers without arrays
    or data in every structure. Moving step boundaries are op_tau rows
    (`_tau_row`).
    """
    from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415
    from mxlpy.analysis._ops import ToSteadyState  # noqa: PLC0415

    settings = set()
    steady = False
    stack = list(roots)
    while stack:
        n = stack.pop()
        steady |= any(isinstance(op, ToSteadyState) for op in n.ops)
        try:
            settings.add(nt.solver_settings(executor.integrator(n.scenario)))
        except NativeUnsupported as e:
            return str(e)
        if n.scenario.return_rhs:
            return "the scenario returns its right-hand side"
        stack += n.children
    if len(settings) != 1:
        return "the scenarios use different integrators"
    for root in roots:
        for structure in sorted(nt._tree_structures(root)):  # noqa: SLF001
            m = executor.model_for(structure)
            if steady and any(ev.is_delayed for ev in model_events(m).values()):
                return "a steady state with delayed events"
            try:
                nt.lowered(m)
            except NativeUnsupported as e:
                return str(e)
    return None


###############################################################################
# The tape
###############################################################################


def _generation(backend: str) -> int:
    """The solver instance's generation: a rebuilt wasm runtime lost every tape."""
    if backend != "wasm":
        return 0
    from mxlpy.integrators._native.wasm_backend import _runtime  # noqa: PLC0415

    return _runtime().generation


@dataclass
class _Tape:
    """A tree's live C tape (its id) and the model handles it was run with.

    Shared with the tree's finalizer, so it must not reference the tree.
    """

    backend: str
    id: int = -1
    handles: list[int] = field(default_factory=list)
    generation: int = 0

    @property
    def live(self) -> bool:
        return self.id >= 0 and self.generation == _generation(self.backend)

    def release(self, call: Callable[[str, list[Any]], Any]) -> None:
        """Free the tape and its handles (holding Native's lock); then a no-op."""
        if self.generation == _generation(self.backend):
            if self.id >= 0:
                call("mxn_tape_free", [("i", self.id)])
            for h in self.handles:
                call("mxn_model_remove", [("i", h)])
        self.id, self.handles = -1, []


def _finalize(tape: _Tape) -> None:
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

    try:
        with _LOCK:
            tape.release(library(tape.backend))
    except Exception:  # noqa: BLE001  wasmtime is gone once the interpreter shuts down
        pass


###############################################################################
# The taped tree
###############################################################################


@dataclass
class _Root:
    """A root's start after its leading ops, and their records (Python VJPs)."""

    start: Checkpoint
    lead: list[OpRecord]
    model: int
    # the parameters with P seeds. With events only those whose cotangents reach
    # wrt: events whose times depend on others would be tied for nothing
    needed: set[str]
    # d (parameters set by initial assignments) / d (the needed ones they read)
    assigned: pd.DataFrame


@dataclass(eq=False)
class NativeTree:
    """A taped C run of an op tree: its rows and its backward pass.

    `simulated` are the reported nodes' values, as `_tree._node_values` makes
    them; calling `vjp(cotangents)` returns the summed adjoint at the roots'
    start (`OpVjp`) or raises `_VjpFailed`.
    """

    backend: str
    settings: Any
    lowering: Lowering
    roots: list[_Root]
    names: list[str]
    columns: list[str]
    derived: list[list[str]]
    adjoint_fns: list[Any]
    reported: dict[int, str]
    max_tape_bytes: float
    # per model ∂ (its derived values) / ∂ time, None where C needs none
    derived_dt: list[Any | None]
    rows: Rows | None = None
    simulated: dict[str, pd.DataFrame | pd.Series] = field(default_factory=dict)
    _points: dict[int, list[tuple[float, list[int]]]] = field(default_factory=dict)
    _tape: _Tape | None = field(default=None, repr=False)

    # vjps that had to re-run their forward (tape released or lost)
    reforwards: ClassVar[int] = 0

    @property
    def models(self) -> list[_Model]:
        return self.lowering.models

    # Forward ##################################################################

    def _root_p(self) -> list[np.ndarray]:
        return [
            np.array(
                [r.start.parameters[k] for k in self.models[r.model].low.par_names],
                dtype=float,
            )
            for r in self.roots
        ]

    def _root_seeds(self) -> np.ndarray:
        """Root P seeds: d p / d θ, θ = (root, name) blocks."""
        n_wrt = len(self.roots) * len(self.names)
        index = {k: i for i, k in enumerate(self.names)}
        out = []
        for b, r in enumerate(self.roots):
            par_names = self.models[r.model].low.par_names
            seed = np.zeros((n_wrt, len(par_names)))
            for j, k in enumerate(par_names):
                if k in r.needed:
                    seed[b * len(self.names) + index[k], j] = 1.0
            out.append(seed.ravel())
        return np.concatenate(out) if out else np.zeros(1)

    def forward(self) -> Rows:
        """Run the taped forward into a new tape of this tree (holding Native's lock)."""
        from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415

        call = library(self.backend)
        if self._tape is None:
            self._tape = _Tape(self.backend)
            weakref.finalize(self, _finalize, self._tape).atexit = False
        tape = self._tape
        tape.release(call)
        # Stamped before registering: a wasm trap from here on rebuilds the
        # runtime, and then nothing of this run may be freed into the new one
        tape.generation = _generation(self.backend)
        wire = self.lowering.wire
        handles: list[int] = []
        out_tape = np.full(1, -1, dtype=np.int32)
        try:
            for mo, derived, fns, derived_dt in zip(
                self.models,
                self.derived,
                self.adjoint_fns,
                self.derived_dt,
                strict=True,
            ):
                handles.append(
                    nt._register(  # noqa: SLF001
                        call,
                        mo,
                        None,
                        derived=fns.adjoint.functions[2:4] if derived else None,
                        n_derived=len(derived),
                        derived_dt=derived_dt,
                        taped=(fns.jacobian, fns.adjoint.functions[1]),
                    )
                )
            args = nt._tree_args(wire, handles)  # noqa: SLF001
            args[10] = (
                "ints",
                [
                    _OT_FLAG_TAPE if c in (nt.OT_INTEGRATE, nt.OT_STEADY) else 0
                    for c in wire.op_code
                ],
            )
            root_x = np.array(
                [
                    r.start.variables[k]
                    for r in self.roots
                    for k in self.models[r.model].var_names
                ],
                dtype=float,
            )
            with interruptible(self.backend):
                rc = int(
                    call(
                        "mxn_run_tree_taped",
                        [
                            *args,
                            ("doubles", root_x),
                            (
                                "doubles",
                                np.concatenate(self._root_p() or [np.zeros(1)]),
                            ),
                            ("doubles", self._root_seeds()),
                            ("doubles", np.array([r.start.offset for r in self.roots])),
                            ("i", self.settings.solver),
                            ("d", self.settings.rtol),
                            ("d", self.settings.atol),
                            ("i", self.settings.nmax),
                            ("i", len(self.roots) * len(self.names)),
                            ("d", self.max_tape_bytes),
                            ("iout", out_tape),
                        ],
                    )
                )
                tape.id, tape.handles = int(out_tape[0]), handles
            if rc != 0:
                msg = (
                    f"the C executor refused the taped tree ({nt._STATUS.get(rc, rc)})"  # noqa: SLF001
                )
                raise NativeUnsupported(msg)  # noqa: TRY301
            rows = nt.read_rows(call, self.models, wire, 0)
        except BaseException:
            call("mxn_tree_free", [])
            tape.handles = handles
            tape.release(call)
            raise
        call("mxn_tree_free", [])
        if bad := [
            info.tree.scenario.name
            for info in self.lowering.nodes
            if int(rows.status[info.k]) != _OT_OK
        ]:
            tape.release(call)
            codes = {int(rows.status[i.k]) for i in self.lowering.nodes} - {_OT_OK}
            why = ", ".join(str(nt._STATUS.get(c, c)) for c in sorted(codes))  # noqa: SLF001
            msg = f"the taped forward failed in {bad} ({why})"
            raise TapedRunFailed(msg)
        return rows

    # Rows -> values, cotangents ##############################################

    def _outputs(self, info: _NodeInfo, offset: float) -> tuple[list[Any], float]:
        """The node's outputs in op order: (op index, Emit/EmitState, run rows, offset)."""
        assert self.rows is not None  # noqa: S101
        node_rows = [r for r, k in enumerate(self.rows.node) if int(k) == info.k]
        out: list[Any] = []
        at = 0
        for e in sorted([*info.emits, *info.states]):
            if e in info.states:
                out.append((e, info.states[e], [[node_rows[at]]], offset))
                at += 1
                continue
            runs: list[list[int]] = []
            while at < len(node_rows) and int(self.rows.op[node_rows[at]]) < e:
                r = node_rows[at]
                if not runs or int(self.rows.op[runs[-1][-1]]) != int(self.rows.op[r]):
                    runs.append([])
                runs[-1].append(r)
                at += 1
            out.append((e, info.emits[e], runs, offset))
            offset += info.shifts[e]
        return out, offset

    def _frame(self, run: list[int]) -> pd.DataFrame:
        """One op's rows with the requested columns (derived ones evaluated)."""
        from mxlpy.simulation import Simulation  # noqa: PLC0415

        assert self.rows is not None  # noqa: S101
        mo = self.models[int(self.rows.model[run[0]])]
        # an event may change a parameter between two rows: one run per values
        runs: list[list[int]] = [[run[0]]]
        for r in run[1:]:
            if np.array_equal(self.rows.p[runs[-1][-1]], self.rows.p[r]):
                runs[-1].append(r)
            else:
                runs.append([r])
        if len(runs) > 1:
            return pd.concat([self._frame(part) for part in runs])
        x = pd.DataFrame(
            np.array([self.rows.x[r] for r in run]),
            index=pd.Index(self.rows.t_local[run], dtype=float),
            columns=mo.var_names,
        )
        if all(c in mo.var_names for c in self.columns):
            return x.reindex(columns=self.columns)
        params = dict(
            zip(mo.low.par_names, map(float, self.rows.p[run[0]]), strict=True)
        )
        sim = Simulation(model=mo.m, raw_variables=[x], raw_parameters=[params])  # type: ignore[arg-type]
        df = sim.get_combined()
        return df.reindex(columns=[c for c in self.columns if c in df.columns])

    def _emitted(self, runs: list[list[int]]) -> pd.DataFrame:
        """An Emit's runs on the run clock, a time's first row kept (`_node_values`)."""
        assert self.rows is not None  # noqa: S101
        rows = [r for run in runs for r in run]
        models = {int(self.rows.model[r]) for r in rows}
        names = self.models[next(iter(models))].var_names if len(models) == 1 else []
        if names and all(c in names for c in self.columns):
            # variables only: no frames per op
            idx = [names.index(c) for c in self.columns]
            t = self.rows.t_local[rows]
            _, first = np.unique(t, return_index=True)
            keep = np.sort(first)
            values = np.array([self.rows.x[rows[i]][idx] for i in keep])
            return pd.DataFrame(
                values.reshape(len(keep), len(idx)),
                index=pd.Index(t[keep], dtype=float),
                columns=self.columns,
            )
        df = pd.concat([self._frame(run) for run in runs])
        return df.loc[~df.index.duplicated(keep="first")]

    def collect(self) -> None:
        """`simulated` of the reported nodes, and where each one's rows sit."""
        from mxlpy.analysis._ops import Emit  # noqa: PLC0415

        assert self.rows is not None  # noqa: S101
        ends: dict[int, float] = {}
        for info in self.lowering.nodes:
            parent = self.lowering.wire.parent[info.k]
            offset = self.roots[info.root].start.offset if parent < 0 else ends[parent]
            outputs, ends[info.k] = self._outputs(info, offset)
            points: list[tuple[float, list[int]]] = []
            frames: list[pd.DataFrame] = []
            for _, op, runs, at in outputs:
                points.extend((at, run) for run in runs)
                if (name := self.reported.get(info.k)) is None:
                    continue
                if not isinstance(op, Emit):
                    r = runs[0][0]
                    mo = self.models[int(self.rows.model[r])]
                    row = pd.DataFrame(
                        [
                            dict(
                                zip(
                                    mo.var_names,
                                    map(float, self.rows.x[r]),
                                    strict=True,
                                )
                            )
                        ],
                        index=[at],
                    )
                    frames.append(
                        row.reindex(columns=[c for c in self.columns if c in row])
                    )
                    continue
                df = self._emitted(runs)
                if op.keep is not None:
                    times = df.index.to_numpy(dtype=float)
                    df = df.iloc[[int(np.argmin(np.abs(times - k))) for k in op.keep]]
                    df.index = pd.Index(op.keep, dtype=float)
                df.index = df.index + at
                frames.append(df if op.first or not frames else df.iloc[1:])
            self._points[info.k] = points
            if (name := self.reported.get(info.k)) is not None:
                out = pd.concat(frames)
                self.simulated[name] = (
                    out.iloc[-1].rename(None)
                    if info.tree.scenario.steady_state
                    else out
                )

    def _cotangents(
        self, cotangents: Mapping[str, pd.DataFrame | pd.Series]
    ) -> np.ndarray:
        """The rows' cotangents in the C layout (`_tree._leaf_cotangents`'s matching)."""
        from ._tree import _close  # noqa: PLC0415

        assert self.rows is not None  # noqa: S101
        sizes = [
            len(self.models[int(m)].var_names) + len(self.derived[int(m)])
            for m in self.rows.model
        ]
        starts = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        cot = np.zeros(max(int(starts[-1]), 1))
        slots_of = [
            {k: i for i, k in enumerate([*mo.var_names, *d])}
            for mo, d in zip(self.models, self.derived, strict=True)
        ]
        for info in self.lowering.nodes:
            name = self.reported.get(info.k)
            if name is None or name not in cotangents:
                continue
            given = cotangents[name]
            if isinstance(given, pd.Series):
                given = given.to_frame().T
                given.index = pd.Index([np.nan])
            frame = given.astype(float).fillna(0.0)
            values = frame.to_numpy(dtype=float)
            times = frame.index.to_numpy(dtype=float)
            left = np.ones(len(times), dtype=bool)
            for offset, run in self._points[info.k]:
                for r in run:
                    t = float(self.rows.t_local[r]) + offset
                    hit = left & (np.isnan(times) | _close(times, t))
                    if not hit.any():
                        continue
                    left &= ~hit
                    slots = slots_of[int(self.rows.model[r])]
                    row = values[hit].sum(axis=0)
                    for c, v in zip(frame.columns, row, strict=True):
                        if v and (i := slots.get(c)) is not None:
                            cot[starts[r] + i] += v
            if left.any():
                msg = f"Cotangent time points {list(times[left])} of {name!r} weren't simulated"
                raise ValueError(msg)
        return cot

    def release(self) -> None:
        """Free this tree's C tape and model handles now, not when it is dropped."""
        from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

        if self._tape is not None:
            with _LOCK:
                self._tape.release(library(self.backend))

    # Backward #################################################################

    def vjp(self, cotangents: Mapping[str, pd.DataFrame | pd.Series]) -> OpVjp:
        """The adjoint at the roots' start: C's backward pass, then the leading ops'."""
        from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415
        from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415

        from ._tree import OpVjp, _op_vjp, _VjpFailed  # noqa: PLC0415

        cot = self._cotangents(cotangents)
        n_names = len(self.names)
        grad = np.zeros(max(len(self.roots) * n_names, 1))
        n_lam = sum(len(self.models[r.model].var_names) for r in self.roots)
        lam = np.zeros(max(n_lam, 1))
        with _LOCK:
            call = library(self.backend)
            if self._tape is None or not self._tape.live:
                NativeTree.reforwards += 1
                _LOGGER.debug("re-running the taped forward: its tape was freed")
                try:
                    self.forward()
                except NativeUnsupported as e:
                    raise _VjpFailed(RuntimeError(str(e))) from e
            assert self._tape is not None  # noqa: S101
            tape = self._tape.id
            with interruptible(self.backend):
                rc = int(
                    call(
                        "mxn_tree_backward",
                        [("i", tape), ("doubles", cot), ("out", grad), ("out", lam)],
                    )
                )
            node = int(call("mxn_tape_failed_node", [("i", tape)])) if rc != 0 else -1
        if rc == _OT_UNSUPPORTED:
            msg = "Cotangents of a pure prefix only weight variables"
            raise _VjpFailed(ValueError(msg))
        if rc != 0:
            msg = f"the taped backward pass failed ({nt._STATUS.get(rc, rc)}, node {node})"  # noqa: SLF001
            raise _VjpFailed(RuntimeError(msg))
        total: OpVjp | None = None
        at = 0
        for b, r in enumerate(self.roots):
            var_names = self.models[r.model].var_names
            theta = pd.Series(grad[b * n_names : (b + 1) * n_names], index=self.names)
            # a variable an edit further down clamps: not its initial value
            theta = theta.drop([k for k in var_names if k in theta.index])
            if len(r.assigned):
                through = r.assigned.T @ theta[r.assigned.index]
                theta = theta.drop(r.assigned.index).add(through, fill_value=0.0)
            carry = OpVjp(
                pd.Series(lam[at : at + len(var_names)], index=var_names, dtype=float),
                theta,
            )
            at += len(var_names)
            stack: list[pd.Series] = []
            for record in reversed(r.lead):
                carry = _op_vjp(record, None, carry, stack)
            total = carry if total is None else total + carry
        assert total is not None  # noqa: S101
        return total


def _derived_names(m: Any, var_names: list[str], columns: list[str]) -> list[str]:
    known = set(m.ids)
    return [c for c in columns if c not in var_names and c in known]


def _adjoint_functions(mo: _Model, derived: list[str], backend: str) -> Any:
    """The structure's Jacobian, adjoint over all its parameters and derived targets."""
    from . import _discrete  # noqa: PLC0415

    return cached(
        mo.m,
        ("op_tree_adjoint", backend, tuple(derived)),
        lambda: _discrete._compile(  # noqa: SLF001
            mo.m, list(mo.low.par_names), derived, backend, with_events=True
        ),
    )


def _derived_dt(mo: _Model, derived: list[str], backend: str) -> Any | None:
    """Compiled ∂ (derived values) / ∂ time of the structure, None if none reads it."""
    from mxlpy.integrators._native import differentiate  # noqa: PLC0415
    from mxlpy.integrators._native.compiled import backend_module  # noqa: PLC0415
    from mxlpy.integrators._native.lower import lower_outputs  # noqa: PLC0415

    def build() -> Any | None:
        try:
            low = differentiate.time_derivatives(lower_outputs(mo.m, derived))
            return None if low is None else backend_module(backend).compile_model(low)
        except Exception as e:
            msg = f"the derived values' time derivatives can't be compiled ({e})"
            raise NativeUnsupported(msg) from e

    if not derived:
        return None
    return cached(mo.m, ("op_tree_derived_dt", backend, tuple(derived)), build)


def _needed(
    m: DynamicModel, wrt: list[str], lead: list[OpRecord], displacement: float
) -> tuple[set[str], pd.DataFrame]:
    """The parameters reaching wrt and `_Root.assigned`, `m` being synced to a root's start.

    A parameter reaches wrt directly, through the expression a leading op
    sets it to (a constant cuts it off), or through an initial assignment.
    """
    from mxlpy.analysis._ops import SetValues  # noqa: PLC0415
    from mxlpy.forward_sensitivities._core import _chain_factors  # noqa: PLC0415

    free = set(m.get_addressable_names())  # parameters and network weights
    needed = set(wrt) & free
    for record in lead:
        if not isinstance(record.op, SetValues):
            continue
        for name, (dp, dx) in record.jacobian.items():
            if dp or dx:
                needed.add(name)
            else:
                needed.discard(name)
    assigned = _assigned_parameters(m)
    sources = sorted(needed & free)
    if not assigned or not sources:
        return needed, pd.DataFrame(index=pd.Index([]), dtype=float)
    names, chain, _ = _chain_factors(
        m, sources, y0_from_model=False, displacement=displacement
    )
    rows = pd.DataFrame(chain, index=names, columns=sources).loc[assigned]
    rows = rows[(rows != 0).any(axis=1)]
    return needed | set(rows.index), rows


def native_tree(
    model: DynamicModel,
    roots: list[TreeNode],
    reported: Mapping[int, str],
    wrt: list[str],
    columns: list[str],
    *,
    integrator: IntegratorType,
    displacement: float,
    tolerance: float,
    rel_norm: bool,
    y0: dict[str, float] | None = None,
) -> NativeTree:
    """Run `roots` taped in the C executor; raises `NativeUnsupported` for the Python path.

    `reported`: the requested name by id of the scenario; `y0`: initial
    values in place of the model's (roots without `initialise`).
    """
    from mxlpy.analysis import _native_tree as nt  # noqa: PLC0415
    from mxlpy.analysis._ops import (  # noqa: PLC0415
        AdjointRecorder,
        Edit,
        Executor,
        NoDerivatives,
        SetValues,
    )
    from mxlpy.integrators._native.events import event_gradients  # noqa: PLC0415
    from mxlpy.integrators.int_native import _LOCK  # noqa: PLC0415
    from mxlpy.symbolic.jacobian import all_parameter_values  # noqa: PLC0415

    from . import _discrete  # noqa: PLC0415

    executor = Executor(
        model,
        lambda _: integrator,
        carrier=NoDerivatives(tolerance=tolerance, rel_norm=rel_norm),
        # `model`'s parameter values are restored below
        in_place=True,
    )
    if (why := adjoint_eligible(executor, roots)) is not None:
        raise NativeUnsupported(why)
    settings = nt.solver_settings(integrator)
    table = nt._Table(executor, settings.backend, with_events=True)  # noqa: SLF001
    for root in roots:
        for structure in sorted(nt._tree_structures(root)):  # noqa: SLF001
            table.get(structure)
    for mo in table.models:
        if mo.events is not None:
            event_gradients(mo.m, settings.backend, mo.events)
    has_events = any(mo.events is not None for mo in table.models)
    names = sorted({k for mo in table.models for k in mo.low.par_names})
    index = {k: i for i, k in enumerate(names)}
    recorder = AdjointRecorder(
        wrt=list(wrt),
        columns=columns,
        displacement=displacement,
        tolerance=tolerance,
        rel_norm=rel_norm,
    )
    block = [0]
    n_wrt = len(roots) * len(names)

    def switch_rows(
        a: _Model,  # noqa: ARG001
        b: _Model,  # noqa: ARG001
        added_x: list[str],
        added_p: list[str],
    ) -> list[Any]:
        rows = [np.zeros(n_wrt) for _ in added_x]
        for k in added_p:
            row = np.zeros(n_wrt)
            if k in needed[-1]:
                row[block[0] * len(names) + index[k]] = 1.0
            rows.append(row)
        return rows

    lowering = nt.Lowering(
        table.models,
        settings.backend,
        resolve=table,
        tolerance=tolerance,
        rel_norm=rel_norm,
        gradient=True,
        mode="adjoint",
        switch_rows=switch_rows,
    )
    starts: list[_Root] = []
    needed: list[set[str]] = []
    reported_k: dict[int, str] = {}
    # parameters set on the path to each node (its own ops included)
    set_on_path: dict[int, set[str]] = {}

    def add(
        node: TreeNode,
        ops: list[Any],
        parent: int,
        model_k: int,
        origin: list[Any] | None = None,
    ) -> None:
        info = lowering.node(node, ops, parent, model_k, record=True, origin=origin)
        info.root = len(starts) - 1
        set_on_path[info.k] = set_on_path.get(parent, set()) | info.set_any
        if (name := reported.get(id(node.scenario))) is not None:
            reported_k[info.k] = name
        for child in node.children:
            add(child, list(child.ops), info.k, info.end, info.origin_end)

    def tau_row(expr: Any, model_k: int, info: Any) -> np.ndarray:
        """D (a duration) / dθ in the root's block (`AdjointRecorder._shift`).

        By the root's (post-lead) parameter values, gated by
        `duration_gradient` (the sets on the node's path).
        """
        root = starts[info.root]
        dp = nt.duration_gradient(
            expr,
            root.start,
            table.models[model_k].ids,
            model=model_k,
            expected=root.model,
            fixed=set_on_path[info.k],
            known=set(index),
        )
        row = np.zeros(n_wrt)
        for k, g in dp.items():
            if k in root.needed:
                row[info.root * len(names) + index[k]] += g
        return row

    restore = dict(model.get_parameter_values())
    try:
        for b, root in enumerate(roots):
            block[0] = b
            cp = executor.initial()
            if y0 is not None:
                cp = replace(cp, variables={**cp.variables, **y0})
            ops = list(root.ops)
            lead: list[OpRecord] = []
            for _ in range(2):
                match ops:
                    case [Edit(structure=structure) as op, *_] if not lead:
                        after = executor._edit(cp, structure)  # noqa: SLF001
                        recorder.step(executor.model_for(structure), cp, after, op)
                    case [SetValues() as op, *_]:
                        after = executor._set(cp, op)  # noqa: SLF001
                        m = executor.model_for(after.structure)
                        executor._sync(m, after.parameters)  # noqa: SLF001
                        recorder.set_values(m, cp, after, op)
                    case _:
                        break
                lead.append(recorder.records[-1])
                cp = after
                ops.pop(0)
            k = table.get(cp.structure)
            mo = table.models[k]
            m = executor.model_for(cp.structure)
            if _assigned_parameters(m):
                if len(nt._tree_structures(replace(root, ops=ops))) > 1:  # noqa: SLF001
                    msg = "an edit below the root of a model with parameters set by initial assignments"
                    raise NativeUnsupported(msg)
                # their values follow the parameters in force; a checkpoint has
                # none, or stale ones
                executor._sync(m, cp.parameters)  # noqa: SLF001
                values = all_parameter_values(m)
                cp = replace(
                    cp,
                    parameters={
                        **cp.parameters,
                        **{p: float(values[p]) for p in _assigned_parameters(m)},
                    },
                )
            if set(cp.variables) != set(mo.var_names) or not set(
                mo.low.par_names
            ) <= set(cp.parameters):
                msg = "the checkpoint and the compiled model have other names"
                raise NativeUnsupported(msg)
            reach, assigned = _needed(m, list(wrt), lead, displacement)
            if not has_events:
                reach = set(names)
            needed.append(reach)
            starts.append(_Root(cp, lead, k, reach, assigned))
            add(root, ops, -1, k)
        lowering.fill_tau(tau_row, n_wrt)
    except KeyError as e:
        raise NativeUnsupported(str(e)) from e
    finally:
        current = model.get_parameter_values()
        model.update_parameters({k: v for k, v in restore.items() if current[k] != v})
    derived = [_derived_names(mo.m, mo.var_names, columns) for mo in table.models]
    fns = [
        _adjoint_functions(mo, d, settings.backend)
        for mo, d in zip(table.models, derived, strict=True)
    ]
    moves = any(tau.offset for info in lowering.nodes for tau in info.taus)
    tree = NativeTree(
        backend=settings.backend,
        settings=settings,
        lowering=lowering,
        roots=starts,
        names=names,
        columns=columns,
        derived=derived,
        adjoint_fns=fns,
        reported=reported_k,
        max_tape_bytes=_discrete._settings(integrator).max_tape_bytes,  # noqa: SLF001
        # only the rows of a moving output offset need them
        derived_dt=[
            _derived_dt(mo, d, settings.backend) if moves else None
            for mo, d in zip(table.models, derived, strict=True)
        ],
    )
    with _LOCK:
        tree.rows = tree.forward()
    tree.collect()
    return tree
